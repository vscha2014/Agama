"""Geometry, data isolation, paired integration paths and delta binding; no AGAMA orbits."""
import contextlib
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'py'))
import run_stepped26_benchmark as b


def test_chord_membership_and_radial_step():
    def arc(a, c):
        t = np.array([a, c])
        return np.column_stack((np.cos(t), np.sin(t)))
    a, c = arc(0, np.pi/4), arc(np.pi/4, np.pi/2)
    base = [np.vstack((a[:1], a[1:], c[1:], [0, 0]))*.3]
    for edge, radius in ((a, 1.), (c, 1.3)):
        base.append(np.vstack((edge*radius, edge[::-1]*.3)))
    ring = b.stepped_polygon(base, [1, 2], 2.*np.vstack((a, c[1:])), 1.)
    # At angle pi/8 the old chord is at cos(pi/8), not at the analytic radius 1.
    xy = np.column_stack((np.cos([np.pi/8, np.pi/8, 3*np.pi/8]),
                          np.sin([np.pi/8, np.pi/8, 3*np.pi/8]))) * np.array([[.9], [.99], [1.1]])
    np.testing.assert_array_equal(b.classify([*base, ring], xy), [1, 3, 2])
    assert np.array_equal(ring[-3:-1], [c[0]*1.3, a[1]])
    with pytest.raises(ValueError, match='gap or overlapping'):
        b.classify(base, xy)


def test_constraints_preserve_unaffected_rows(monkeypatch):
    n, width = 3, 7
    stars = np.zeros(6, dtype=[('vl', float), ('src', int)])
    stars['src'] = np.arange(6)
    prob = np.ones(6)
    groups = [np.array([0]), np.array([1]), np.array([2, 3])]
    kernels, _ = b.kernels_for(dict(members=groups, aperture_weights=[1, 1, 2]), 1.+stars['src'], prob)
    old = NS(num_aper=n, num_cons=6, ghbasis=np.full((n, 3), .7), cons_val=np.ones(n*width),
             cons_err=np.full(n*width, .01), ghm_val=np.ones((n, 6)), ghm_err=np.ones((n, 6)),
             response=NS(kernels=kernels), aperture_mass=np.full(n, .2), aperture_mass_err=np.full(n, .002))
    mod = NS(kinemParams2={}, datasets=[None, old], xy_a2vleP_P21=stars[:4],
             densityStars=NS(totalMass=lambda: 1), agama=NS(Target=lambda **kw: lambda x: np.array([.1])),
             target=object(), sectAPP=[0, 1, 2], FOLD_V_SIGNS=[])
    full = NS(prob_P21=prob, err_P21=1.+stars['src'])
    g = NS(images=None, gx=None, gy=None, ring=None, signs=[], outer=np.array([5]), hit=np.array([4]),
           members=[groups[0], groups[1], np.array([2, 3, 4]), np.array([5])])
    def observed(mod, full, indices, target, polygons, signs):
        assert list(indices) == (list(range(5)) if len(polygons) == 3 else [5])
        return tuple(np.full((len(polygons), 6), len(indices)*s) for s in (1., .1))
    monkeypatch.setattr(b, 'observe', observed)
    monkeypatch.setattr(b, 'VelocityResponse', lambda _, ds, kernels: NS(kernels=kernels))
    ds, _ = b.updated_dataset(mod, full, g)
    assert ds.num_aper == 4 and old.num_aper == 3
    for key in ('ghm_val', 'ghm_err', 'ghbasis', 'cons_val', 'cons_err'):
        before = getattr(old, key)
        keep = 2 if before.ndim == 2 else 2*width
        np.testing.assert_array_equal(getattr(ds, key)[:keep], before[:keep])
    np.testing.assert_array_equal(ds.ghm_val[:, 0], [1, 1, 5, 1])
    np.testing.assert_array_equal(ds.response.kernels[-2][0], [3, 4, 5])
    assert ds.aperture_mass[-1] == .1


def test_ring_score_is_part_of_single_kinematic_objective():
    ds = NS(num_aper=4, ghm_val=np.zeros((4, 6)), ghm_err=np.ones((4, 6)),
            aperture_mass=np.ones(4), aperture_mass_err=np.ones(4), response=NS(integrals=np.ones(1)))
    gh = np.zeros((4, 6))
    gh[-1, 2] = 3.
    ds.getGHMoments = lambda raw, ups: gh
    ds.getPenalty = lambda raw, ups: np.array([9.+(raw[-1]-1)**2])
    got = b.observables(ds, np.array([[1., 1., 1., 3.]]), np.ones(1), 1.)
    assert got['ring_velocity_score'] == 9.
    assert got['by_group'] == [0., 0., 13.]


def test_atomic_delta_and_binding(tmp_path):
    ring = np.arange(12, dtype='<f4').reshape(3, 4)
    ctx = dict(parent_sha256='parent1', ic_time_digest='ic1', geometry_digest='grid1',
               shape=[3, 4], dtype='<f4')
    path = tmp_path/'delta.npz'
    b.save_delta(path, ring, ctx)
    for key in ('parent_sha256', 'ic_time_digest', 'geometry_digest'):
        with pytest.raises(ValueError, match='not bound'):
            b.read_delta(path, {**ctx, key:'another'})
    with pytest.raises(FileExistsError):
        b.save_delta(path, ring*2, ctx)
    np.testing.assert_array_equal(b.read_delta(path, ctx), ring)
    with pytest.raises(ValueError, match='invalid delta'):
        b.save_delta(tmp_path/'wrong.npz', ring.astype('d'), ctx)
    assert list(tmp_path.iterdir()) == [path]


def test_compare_reports_max_difference():
    a = np.zeros((1030, 2), dtype='f')
    bmat = a.copy()
    bmat[-1, 1] = 3.
    with pytest.raises(ValueError, match='ring: A and B differ .*3.0'):
        b.compare_arrays(a, bmat, 'ring')


@pytest.mark.parametrize('order', ['AB', 'BA'])
def test_two_paths_same_objective_and_only_one_delta(monkeypatch, tmp_path, order):
    ic = np.ones((3, 6))
    t = np.arange(1., 4.)
    old = np.ones((3, 2), dtype='<f4')
    den, ring = old[:, :1].copy(), (old*2).copy()
    path = tmp_path/'parent.npz'
    np.savez(path, ic=ic, inttime=t)
    calls = []
    def orbit(**kw):
        calls.append(kw['targets'])
        np.testing.assert_array_equal(kw['ic'], ic)
        np.testing.assert_array_equal(kw['time'], t)
        return (den, old, ring) if len(kw['targets']) > 1 else ring
    ds = NS(num_bsplines=2, response=NS(cached=None))
    mod = NS(agama=NS(orbit=orbit, setRandomSeed=lambda k: None, setNumThreads=lambda _: contextlib.nullcontext()),
             numOrbits=3, GEOM_HASH='old', gridv=t, incl=90., SER_ID=1, POT_TAG='_l24n184',
             densityStars=NS(sample=lambda n, potential: (ic.copy(), None)),
             datasets=[NS(target='den'), NS(target='old', fold_matrix=lambda a:a, num_bsplines=2)],
             fold_losvd=lambda m,n,s: m)
    monkeypatch.setattr(b, 'potential', lambda *args: NS(Tcirc=lambda ic: t/b.TCIRC))
    monkeypatch.setattr(b.mc, 'load_matrices', lambda path: [den.copy(), old.copy()])
    def fit(mod, mats, datasets, clocks):
        assert len(datasets) == 2 and datasets[1] is ds
        np.testing.assert_array_equal(mats[1], np.column_stack((old, ring)))
        return dict(penalty=6., weights=np.ones(3)/3, upsilon=1., probes=1)
    monkeypatch.setattr(b, 'checked_fit', fit)
    monkeypatch.setattr(b, 'observables', lambda ds, kin, w, ups: dict(kinematic=float((w@kin).sum())))
    result = b.pair('point', order, dict(path=path, params={}), (mod, ds, 'ring', NS(digest='new', signs=[])),
                    dict(weights=np.ones(3)/3, upsilon=1.), tmp_path)
    assert calls == [['ring'] if k == 'A' else ['den', 'old', 'ring'] for k in order]
    assert result['rows']['A']['weights_digest'] == result['rows']['B']['weights_digest']
    assert result['timing']['orbit_s']['speedup'] > 0
    assert len(list(tmp_path.glob('ringdelta_*.npz'))) == 1
