"""Synthetic forward-response checks, without orbit integration or optimisation."""
import ast
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'py'))
from losvd_velocity_errors import VelocityResponse, basis, kernels_for, transfers


def test_kernel_weights():
    part = dict(members=[[0, 2, 1]], aperture_weights=[4.])
    err = np.array([0., 1., 1.])
    k, fingerprint = kernels_for(part, err, np.array([1., 1., 2.]))
    assert np.array_equal(k[0][0], [0., 1.])
    assert np.array_equal(k[0][1], [.25, .75])
    assert fingerprint != kernels_for(part, err+1, np.array([1., 1., 2.]))[1]
    with pytest.raises(ValueError):
        kernels_for(part, -err, np.ones(3))


def test_repeated_and_zero_widths():
    p = dict(members=[[0, 1]], aperture_weights=[3.])
    for width in (0., .75):
        k, _ = kernels_for(p, np.full(2, width), np.array([1., 2.]))
        np.testing.assert_array_equal(k[0], [[width], [1.]])


@pytest.mark.parametrize('ups', [.1, 1., 1.6])
def test_moments_and_no_wrap(ups):
    g = np.linspace(-20., 20., 81)
    b = basis(g, 2)
    x = np.linspace(-20, 20, 4001)
    dx = x[1] - x[0]
    vals = b(x)
    c = np.zeros(vals.shape[1])
    c[len(c)//2-1:len(c)//2+1] = 1.
    k = [(np.array([0., 1.7]), np.array([.7, .3]))]
    t = transfers(g, 2, ups, k)[0]
    src, obs = vals @ c, vals @ (c @ t)
    np.testing.assert_allclose(obs.sum()*dx, 1., atol=1e-6)
    var = (src @ x**2)*dx * ups
    e2 = .3*1.7**2
    assert abs(obs @ x**2*dx - (var+e2)) < 2e-4
    m4 = (src @ x**4)*dx * ups**2 + 6*var*e2 + 3*.3*1.7**4
    assert abs(obs @ x**4*dx - m4) < .03
    assert abs(obs @ x**4*dx - (m4 - 3*(.3*1.7**4-e2**2))) > 1.
    if ups == 1:
        for edge in [0, -1]:
            opposite = -1 if edge == 0 else 0
            assert abs(t[edge, opposite]) < 1e-10
            assert 0 < b.integrate(-20, 20) @ t[edge] < b.integrate(-20, 20)[edge]


@pytest.mark.parametrize('ups', [.1, 1., 1.6])
def test_gh_against_analytic_gaussian_convolution(ups):
    ag = pytest.importorskip('agama')
    g = np.arange(-15., 16.)
    b = basis(g, 2)
    centers = (b.t[1:-2] + b.t[2:-1]) * .5
    c = np.exp(-((centers+1)/3)**2) + .6*np.exp(-((centers-3)/1.4)**2)
    widths, weights = np.array([.25, 1.3]), np.array([.35, .65])
    k = [(widths, weights)]
    # Independent analytic convolution of the whole spline, then quadrature on the observation window.
    spl = ag.Spline(g*np.sqrt(ups), ampl=c/np.sqrt(ups))
    z, w = np.polynomial.legendre.leggauss(20)
    x = (g[:-1,None]+(1+z)*.5).ravel()
    d = b(x)
    wd = d.T * np.tile(.5*w, len(g)-1)
    ref = np.linalg.solve(wd@d, wd@sum(p*spl(x, conv=e) for p,e in zip(weights, widths)))
    gh = lambda a: ag.ghMoments(gridv=g, degree=2, matrix=a, ghorder=6)
    for res, tail in [(64, 10), (128, 20)]:
        got = c @ transfers(g, 2, ups, k, resolution=res, tail=tail)[0]
        np.testing.assert_allclose(gh(got)[6:], gh(ref)[6:], rtol=0, atol=1e-4)

    # Use the actual harness subclass without importing its top-level run.
    tree = ast.parse((ROOT/'py/Fornax_P21_PCA_w3Sersic_orblib_exp.py').read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'FoldedKinemDatasetGH')
    ns = dict(agama=SimpleNamespace(schwarzlib=SimpleNamespace(KinemDatasetGH=object)), numpy=np)
    exec(compile(ast.Module([cls], []), '<dataset>', 'exec'), ns)
    ds = object.__new__(ns[cls.name])
    ds.mod_degree, ds.mod_gridv, ds.num_aper, ds.num_bsplines, ds.num_cons = 2, g, 1, len(c), 6
    ds.aperture_mass = np.array([2.])
    ds.aperture_mass_err = np.array([.02])
    ds.ghbasis = np.array([[2., .4, 2.5]])
    ds.ghm_val, ds.ghm_err = np.zeros((1,6)), np.ones((1,6))
    ds.response = VelocityResponse(ag, ds, k)
    raw = np.stack([c, c[::-1]])
    coeff = np.array([.3, .7])
    for shift in (.4, -.9):
        ds.ghbasis[0,1] = shift
        mat = ds.getOrbitMatrix(raw, ups)
        single = ds.getOrbitMatrix((coeff@raw)[None,:], ups)
        np.testing.assert_allclose(coeff@mat, single[0], atol=1e-7)
        fixed = ag.ghMoments(gridv=g, degree=2, matrix=ref, ghorder=6, ghbasis=ds.ghbasis)
        np.testing.assert_allclose(mat[0,1:], fixed.ravel()[1:], atol=1e-4)
    expected = gh(ref)[[1, 2, 6, 7, 8, 9]]
    np.testing.assert_allclose(ds.getPenalty(c, ups)[1:], expected**2, atol=4e-4)
    np.testing.assert_allclose(ds.getPenalty(c, ups)[0], ((c@ds.response.integrals-2)/.02)**2)
