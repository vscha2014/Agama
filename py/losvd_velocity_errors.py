"""Forward model for catalogue velocity errors. Never applied to a stored orbit library."""
import hashlib

import numpy as np
from scipy.fft import next_fast_len, rfft, irfft
from scipy.interpolate import BSpline
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse import csr_matrix
from scipy.special import ndtr


def kernels_for(part, errors, probabilities):
    kernels = []
    digest = hashlib.sha256()
    for indices, total in zip(part['members'], part['aperture_weights'], strict=True):
        e, p = errors[indices], probabilities[indices]
        if not (np.isfinite(e).all() and np.isfinite(p).all() and
                (e >= 0).all() and (p >= 0).all() and p.sum() > 0 and
                np.isclose(p.sum(), total, rtol=1e-13, atol=1e-12)):
            raise ValueError('invalid aperture velocity errors or membership weights')
        widths, i = np.unique(e[p > 0], return_inverse=True)
        weights = np.bincount(i, weights=p[p > 0]) / p.sum()
        kernels.append((widths, weights))
        digest.update(np.asarray([len(widths)], dtype='<i8').tobytes())
        digest.update(np.asarray([widths, weights], dtype='<f8').tobytes())
    return kernels, digest.hexdigest()


def basis(grid, degree):
    knots = np.pad(grid, degree, mode='edge')
    return BSpline(knots, np.eye(len(grid) + degree - 1), degree)


def transfers(grid, degree, upsilon, kernels, resolution=64, tail=10):
    """Return row-vector maps: intrinsic coefficients -> broadened observed-grid coefficients.

    Transfer *mass* between fine cells, then L2-project on the actual observational
    spline window. The clipped antiderivative zero-extends the input, including edge
    splines. Linear FFT convolution (explicit zero padding); tails are not renormalised.
    """
    scale = np.sqrt(upsilon)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Upsilon must be positive')
    g = np.asarray(grid)
    b = basis(g, degree)
    integ = b.antiderivative()
    # Endpoints of the observation window coincide with fine-cell boundaries.
    n = int(np.ceil(np.ptp(g) / (min(1., scale) * np.diff(g).min()) * resolution))
    h = np.ptp(g) / n
    left = max(0, int(np.ceil((g[0] - scale*g[0]) / h)))
    right = max(0, int(np.ceil((scale*g[-1] - g[-1]) / h)))
    edges = g[0] + np.arange(-left, n + right + 1) * h
    src = np.diff(integ(np.clip(edges/scale, g[0], g[-1])), axis=0)
    obs = np.linspace(g[0], g[-1], n+1)
    mean_basis = csr_matrix(np.diff(integ(obs), axis=0).T / h)
    # Exact mass matrix via Gauss quadrature on each observed knot interval.
    x, w = np.polynomial.legendre.leggauss(degree+1)
    half = np.diff(g)[:, None] / 2
    design = b((g[:-1, None] + half*(1+x)).ravel())
    chol = cho_factor(design.T @ (design * (half*w).ravel()[:, None]))
    radius = int(np.ceil(tail * max(e.max() for e, _ in kernels) / h))
    nf = next_fast_len(len(src) + 2*radius)
    spectrum = rfft(src, n=nf, axis=0)
    bounds = (np.arange(-radius, radius+2) - 0.5) * h
    maps = []
    for widths, weights in kernels:
        kernel = np.zeros(2*radius+1)
        for width, weight in zip(widths, weights):
            if width == 0:
                kernel[radius] += weight
            else:
                kernel += weight * np.diff(ndtr(bounds / width))
        start = radius + left
        mass = irfft(spectrum * rfft(kernel, n=nf)[:, None], n=nf, axis=0)[start:start+n]
        maps.append(cho_solve(chol, mean_basis @ mass).T)
    return np.array(maps)


class VelocityResponse:
    """One cached Upsilon, no orbit-sized temporary cube or cached observational GH basis."""
    def __init__(self, agama, ds, kernels):
        self.ag = agama
        self.kernels = kernels
        self.grid = ds.mod_gridv
        self.degree = ds.mod_degree
        self.integrals = agama.bsplineIntegrals(self.degree, self.grid)
        self.cached = (None, None)

    def maps(self, ups):
        if self.cached[0] != ups:
            self.cached = ups, transfers(self.grid, self.degree, ups, self.kernels)
        return self.cached[1]

    def orbit_matrix(self, ds, matrix, ups):
        n, na, nb = len(matrix), ds.num_aper, ds.num_bsplines
        raw = matrix.reshape(n, na, nb)
        result = np.empty((n, na, ds.num_cons+1))
        for a, transfer in enumerate(self.maps(ups)):
            fixed = self.ag.ghMoments(degree=self.degree, gridv=self.grid, matrix=transfer,
                                      ghorder=ds.num_cons, ghbasis=ds.ghbasis[a:a+1])
            projection = np.column_stack((self.integrals / ds.aperture_mass[a], fixed[:, 1:]))
            result[:, a, :] = raw[:, a, :] @ projection
        return result.reshape(n, -1)

    def moments(self, ds, losvd, ups):
        raw = losvd.reshape(ds.num_aper, -1)
        broadened = np.einsum('ai,aij->aj', raw, self.maps(ups))
        gh = self.ag.ghMoments(degree=self.degree, gridv=self.grid,
                               matrix=broadened.ravel(), ghorder=ds.num_cons)
        return gh.reshape(ds.num_aper, -1)[:, (1, 2, 6, 7, 8, 9)]

    def diagnostics(self, raw, ups):
        raw = raw.reshape(len(self.kernels), -1)
        total = raw @ self.integrals
        inside = np.einsum('ai,aij,j->a', raw, self.maps(ups), self.integrals)
        # Mass in the two outermost source knot intervals (not an estimate of unseen tails).
        b = basis(self.grid, self.degree).antiderivative()
        edge = raw @ (b(self.grid[1])-b(self.grid[0])+b(self.grid[-1])-b(self.grid[-2]))
        return dict(window_loss_fraction=1-inside/total, source_edge_fraction=edge/total)
