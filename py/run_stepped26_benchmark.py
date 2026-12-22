"""Paired benchmark: extend two existing folded libraries vs rebuild the same stepped-26 targets."""
import argparse
import copy
import hashlib
import json
import os
import resource
import shutil
import signal
import socket
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from matplotlib.path import Path as PolygonPath
from threadpoolctl import threadpool_limits

import ghid_check as gc
import orblib_storage as storage
import run_mock_calibration as mc
from losvd_velocity_errors import VelocityResponse, kernels_for


VARIANT = 'Ba-A25-q'
POINTS = ('compact', 'intermq')
SEED, SUBSEED, THREADS, TCIRC = 42, 20261001, 8, 200


def require(ok, why):
    if not ok:
        raise ValueError(why)


def array_digest(*arrays):
    h = hashlib.sha256()
    for a in map(np.ascontiguousarray, arrays):
        h.update(repr((a.dtype.str, a.shape)).encode() + b'\0')
        h.update(memoryview(a).cast('B'))
    return h.hexdigest()


def file_digest(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write_json(path, obj):
    with path.open('x') as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write('\n')


@contextmanager
def timed(times, key):
    start = time.perf_counter()
    try:
        yield
    finally:
        times[key] = time.perf_counter() - start


def area(poly):
    x, y = np.asarray(poly).T
    return (x @ np.roll(y, -1) - y @ np.roll(x, -1)) * 0.5


def stepped_polygon(polygons, terminal_ids, outer_arc, q):
    # Each terminal sector consists of its outer edge followed by its reversed inner edge.
    arcs = [p[:len(p)//2] for p in (polygons[i] for i in terminal_ids)]
    angles = [np.arctan2(a[:, 1]/q, a[:, 0]) for a in arcs]
    require(all(np.all(np.diff(t) > 0) for t in angles) and
            np.allclose([a[-1] for a in angles[:-1]], [a[0] for a in angles[1:]], rtol=0, atol=1e-14)
            and np.allclose([angles[0][0], angles[-1][-1]], [0, np.pi/2]), 'noncontiguous sector edges')
    inner = np.vstack(arcs)
    outer_angles = np.arctan2(outer_arc[:, 1]/q, outer_arc[:, 0])
    require(np.all(np.diff(outer_angles) > 0) and
            np.allclose(outer_angles[[0, -1]], [0, np.pi/2]) and
            np.min(np.hypot(outer_arc[:, 0], outer_arc[:, 1]/q)) *
            np.cos(max(np.diff(outer_angles))/2) > np.max(np.hypot(inner[:, 0], inner[:, 1]/q)),
            'outer chords must enclose every inner vertex')
    # Monotone polar angles, radial steps, and separated radii give a simple polygon.
    inner = inner[np.r_[True, np.any(np.diff(inner, axis=0) != 0, axis=1)]]
    ring = np.vstack((outer_arc, inner[::-1]))
    require(all(area(p) > 0 for p in [*polygons, ring]) and
            np.isclose(sum(map(area, polygons))+area(ring), area(np.vstack((outer_arc, [0., 0.]))),
                       rtol=1e-12, atol=1e-12), 'winding or area closure failed')
    return ring


def classify(polygons, positions):
    cover = np.array([PolygonPath(p).contains_points(positions) for p in polygons])
    require(np.all(cover.sum(axis=0) == 1), 'new star in a gap or overlapping polygons')
    return np.argmax(cover, axis=0)


def load_mod(all_stars=False):
    ns = SimpleNamespace(incl=90., suffix='stepped26', n_threads=THREADS, orblib_dir='unused')
    extra = ['--offline', '--data-sym', 'bi', '--model-sym', 'a', '--target-gamma', 'zero',
             '--n-apertures', '25', '--rings', 'quantile', '--velocity-errors', 'mixture']
    # Do not inherit the harness's optimizer checkpoint signal handlers in this diagnostic.
    handlers = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)}
    try:
        return gc.load_harness(ns, 0, False, extra=extra + (['--r-max', 'none'] if all_stars else []),
                               name=f'stepped26_all{int(all_stars)}')
    finally:
        for s, handler in handlers.items():
            signal.signal(s, handler)


def geometry(mod, full):
    stars = full.xy_a2vleP_P21
    old = mod.xy_a2vleP_P21
    n = len(old)
    require(np.array_equal(stars[:n], old) and len(stars) == len(np.unique(stars['src'])) == len(mod.P21),
            'catalogue or original source order changed')
    require(len(mod.sectAPP) == 25 and len(stars)-n == 133 and mod.PAIRED_BOOT, 'not the cut-sample control')
    terminal_ids = np.cumsum([len(e)-1 for e in mod.fold_partition['bounds']])
    upper = float(np.sqrt(stars['a2'].max())+0.01)
    ring = stepped_polygon(mod.sectAPP, terminal_ids, mod._arc(0, np.pi/2, mod.q_ap)*upper, mod.q_ap)
    positions = np.abs(np.column_stack((stars['x'][n:], stars['y_'][n:])))
    assigned = classify([*mod.sectAPP, ring], positions)
    hit = n + np.flatnonzero(assigned != 25)
    outer = n + np.flatnonzero(assigned == 25)
    require(len(hit) == 1 and assigned[hit[0]-n] == terminal_ids[-1] and len(outer) == 132,
            'unexpected boundary-star assignment')
    members = [idx.copy() for idx in mod.fold_partition['members']]
    members[-1] = np.r_[members[-1], hit]
    members.append(outer)
    require(np.array_equal(np.sort(np.concatenate(members)), np.arange(len(stars))), 'members not a partition')
    images, signs = mod.mirror_polygons([ring], 'bi')
    gx = np.linspace(-1, 1, 103)*(upper+0.10)
    gy = gx*mod.q_ap
    digest = array_digest(mod.gridx, mod.gridy, *mod.APERTURE_POLYGONS, gx, gy, *images, signs, mod.gridv,
                          [mod.degree, mod.incl, mod.psf2, mod.velpsf, mod.DSYM_CODE])
    return SimpleNamespace(members=members, hit=hit, outer=outer, images=images, signs=signs, gx=gx, gy=gy,
                           digest=digest, upper=upper, ring=ring)


def observe(mod, full, indices, target, polygons, signs):
    stars = full.xy_a2vleP_P21[indices]
    view = SimpleNamespace(**{**vars(mod), 'target': target, 'sectAPP': polygons, 'FOLD_V_SIGNS': signs,
                             'xv_P21': full.xv_P21[indices], 'prob_P21': stars['prob'],
                             'err_P21': stars['err_v'], 'xy_a2vleP_P21': stars})
    v, e = mc.observe(view, stars['vl'])
    return v[:, mod.ind], e[:, mod.ind]


def updated_dataset(mod, full, g):
    old = mod.datasets[1]
    kw = dict(mod.kinemParams2, apertures=g.images, gridx=g.gx, gridy=g.gy)
    target = mod.agama.Target(**kw)
    data_target = mod.agama.Target(**dict(kw, symmetry='n'))
    n = len(mod.xy_a2vleP_P21)
    v, e = observe(mod, full, np.r_[np.arange(n), g.hit], mod.target, mod.sectAPP, mod.FOLD_V_SIGNS)
    rv, re = observe(mod, full, g.outer, data_target, [g.ring], g.signs)
    ds = copy.copy(old)
    ds.num_aper += 1
    mass = target(mod.densityStars).sum()/mod.densityStars.totalMass()
    ds.aperture_mass = np.r_[old.aperture_mass, mass]
    tol = old.cons_err.reshape(old.num_aper, -1)[-1, 0]
    ds.aperture_mass_err = np.r_[old.aperture_mass_err, mass*tol]
    width = ds.num_cons+1
    ds.cons_err = np.r_[old.cons_err, old.cons_err[-width:]]
    ds = mc.with_constraints(ds, np.vstack((old.ghm_val[:-1], v[-1:], rv)),
                             np.vstack((old.ghm_err[:-1], e[-1:], re)))
    # Keep the original basis normalization (including its rounding) for the unaffected rows.
    for key in ('ghbasis', 'cons_val', 'cons_err'):
        a, b = getattr(ds, key), getattr(old, key)
        keep = old.num_aper-1 if a.ndim == 2 else (old.num_aper-1)*width
        a[:keep] = b[:keep]
    prob = full.prob_P21
    part = dict(members=g.members, aperture_weights=[prob[m].sum() for m in g.members])
    kernels, ds.kernel_hash = kernels_for(part, full.err_P21, prob)
    require(all(all(np.array_equal(a, b) for a, b in zip(k, prev))
                for k, prev in zip(kernels[:-2], old.response.kernels[:-1])), 'unchanged kernel differs')
    require(np.all(ds.ghm_err > 0) and np.isfinite(ds.ghm_err).all() and np.isfinite(ds.ghm_val).all()
            and mass > 0, 'invalid updated observations')
    ds.response = VelocityResponse(mod.agama, ds, kernels)
    # This is a scoring dataset only: integration uses two distinct spatial grids.
    ds.target = None
    return ds, target


def observables(ds, matrix, weights, ups):
    raw = weights @ matrix
    gh = ds.getGHMoments(raw, ups)
    z = (gh-ds.ghm_val)/ds.ghm_err
    mass = raw.reshape(ds.num_aper, -1) @ ds.response.integrals
    mass_term = ((mass-ds.aperture_mass)/ds.aperture_mass_err)**2
    parts = (z*z).sum(axis=1) + mass_term
    ref = float(ds.getPenalty(raw, ups).sum())
    require(np.isclose(ref, parts.sum(), rtol=2e-6, atol=1e-8), 'kinematic score decomposition failed')
    return dict(kinematic=ref, by_group=[float(parts[:-2].sum()), float(parts[-2]), float(parts[-1])],
                terminal_z=z[-2].tolist(), ring_z=z[-1].tolist(), ring_prediction=gh[-1].tolist(),
                ring_velocity_score=float(z[-1] @ z[-1]))


def checked_fit(mod, mats, datasets, clocks):
    # The mock-calibration wrapper substitutes a sentinel on a failed probe. Reject such runs.
    bad = []
    def solve(*args, **kw):
        start = time.perf_counter()
        try:
            result = mod.solve_orbit_library(*args, **kw)
            val = result['penalty'] if kw.get('details') else result[0]
            require(np.isfinite(val), 'nonfinite solve')
            return result
        except Exception as exc:
            bad.append(str(exc))
            raise
        finally:
            if kw.get('details'):
                clocks['full_solve_s'] = time.perf_counter()-start
    proxy = SimpleNamespace(**{**vars(mod), 'solve_orbit_library': solve})
    with timed(clocks, 'fit_s'):
        fit = mc.fit(proxy, mats, datasets, SUBSEED, details=True)
    clocks['upsilon_search_and_setup_s'] = clocks['fit_s']-clocks['full_solve_s']
    require(not bad and np.isfinite(fit['penalty']) and np.isfinite(fit['upsilon']) and
            np.isfinite(fit['weights']).all() and abs(fit['weights'].sum()-1) < 1e-7 and
            fit['weights'].min() >= -1e-9, f'failed fit: {bad}')
    return fit


def sources(report, mod):
    ctl = report['control']
    require(report['status'] == 'ok' and ctl['variant'] == VARIANT and ctl['ic_seed'] == SEED
            and ctl['int_time'] == TCIRC and ctl['mode'] == mod.VELOCITY_ERRORS == 'mixture'
            and report['args']['subsample_seed'] == SUBSEED and report['incl'] == mod.incl == 90,
            'wrong control scheme')
    geo = report['variants'][VARIANT]
    require((geo['geom_hash'], geo['history_id'], geo['kernel_hash']) ==
            (mod.GEOM_HASH, mod.HISTORY_ID, mod.datasets[1].kernel_hash), 'old targets or constraints differ')
    points = {}
    for name in POINTS:
        entry = report['points'][name]
        run = entry['runs'][f'T{TCIRC}_s{SEED}']
        require(run['control'] == 'ok' and run['ic']['ic_identical'] is True
                and entry['seed'] == SEED, f'{name}: failed source control')
        p, path = entry['params'], Path(run['ic']['ic_library'])
        require(set(p) == {'Q', 'gh', 'rh', 'rho0', 'alpha'} and path.is_file()
                and path.name == mod.orblib_key(**p)[0], f'{name}: incompatible library/key')
        expected = gc.expected_metadata(mod, p)
        expected.update(intTime=TCIRC, dsym_code=mod.DSYM_CODE, sersic_re_arcmin=mod.SERSIC_RE_ARCMIN)
        shapes = gc.library_shapes(path)
        require(storage.compatible_metadata(storage.metadata(path, deep=False), expected)
                and shapes == dict(matrix_dens=(mod.numOrbits, len(mod.datasets[0].target)),
                                   matrix_kinem=(mod.numOrbits, 25*mod.datasets[1].num_bsplines)),
                f'{name}: incompatible archive metadata')
        points[name] = dict(path=path, params=p, ref=ctl['points'][name], source=entry['source'])
    return points


def potential(mod, p):
    halo = mod.agama.Density(type='Spheroid', axisratioz=p['Q'], gamma=p['gh'], alpha=p['alpha'],
                             beta=mod.betah, densitynorm=p['rho0'], scaleradius=p['rh'],
                             outercutoffradius=55., cutoffstrength=2.5)
    return mod.agama.Potential(type='Multipole', density=mod.agama.Density(mod.densityStars, halo),
                               lmax=mod.POT_LMAX, mmax=0, gridSizeR=mod.POT_NGRID)


def binding(point, parent_hash, ic, times, mod, g):
    return dict(schema='stepped26-ring-v1', field='intrinsic_folded_losvd', parent=point['path'].name,
                parent_sha256=parent_hash, params=point['params'], ic_time_digest=array_digest(ic, times),
                old_geom=mod.GEOM_HASH, geometry_digest=g.digest, gridv_digest=array_digest(mod.gridv),
                ic_seed=SEED, int_time=TCIRC, incl=mod.incl, ser_id=mod.SER_ID, pot_tag=mod.POT_TAG,
                shape=[len(ic), mod.datasets[1].num_bsplines], dtype='<f4')


def read_delta(path, expected):
    with np.load(path, allow_pickle=False) as z:
        require(set(z.files) == {'ring', 'binding', 'digest'} and json.loads(str(z['binding'])) == expected,
                'delta is not bound to this parent/geometry/IC order')
        ring = z['ring']
        require(list(ring.shape) == expected['shape'] and ring.dtype.str == expected['dtype']
                and np.isfinite(ring).all() and str(z['digest']) == array_digest(ring), 'invalid delta contents')
    return ring


def save_delta(path, ring, expected):
    io = {}
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.tmp') as f:
        with timed(io, 'compress_write_s'):
            np.savez_compressed(f, ring=ring, binding=json.dumps(expected, sort_keys=True), digest=array_digest(ring))
            f.flush()
            os.fsync(f.fileno())
        with timed(io, 'roundtrip_check_s'):
            require(np.array_equal(read_delta(f.name, expected), ring), 'delta round-trip failed')
        with timed(io, 'publish_s'):
            os.link(f.name, path)  # Atomic publication; unlike replace(), refuses an existing destination.
            storage.fsync_directory(path.parent)
    return io


def compare_arrays(a, b, label):
    require(a.shape == b.shape and a.dtype == b.dtype, f'{label}: shape/dtype mismatch')
    if np.array_equal(a, b):
        return 0.
    maximum = max(float(np.max(np.abs(a[i:i+1024]-b[i:i+1024]))) for i in range(0, len(a), 1024))
    raise ValueError(f'{label}: A and B differ (max abs {maximum})')


def control(mod, point):
    clock = {}
    with timed(clock, 'read_inner_s'):
        mats = mc.load_matrices(point['path'])
    fit = checked_fit(mod, mats, mod.datasets, clock)
    ref = point['ref']
    require(fit['penalty'] == ref['penalty'] and abs(fit['upsilon']-ref['upsilon']) <= 1e-12,
            f"old fit mismatch: {fit['penalty']}, {fit['upsilon']} vs {ref}")
    return fit, dict(times=clock, source=point['source'], parent=point['path'].name, ref=ref,
                     penalty=fit['penalty'], upsilon=fit['upsilon'], weights_sha256=array_digest(fit['weights']))


def evaluate(method, point, ctx, old_fit, expected_ic, expected_time):
    mod, ds, target, g = ctx
    clocks = {}
    start = time.perf_counter()
    with timed(clocks, 'potential_s'):
        mod.agama.setRandomSeed(SEED)
        pot = potential(mod, point['params'])
    if method == 'A':
        with timed(clocks, 'parent_hash_s'):
            parent_hash = file_digest(point['path'])
        with timed(clocks, 'parent_read_s'):
            dens, old25 = mc.load_matrices(point['path'])
            with np.load(point['path'], allow_pickle=False) as z:
                ic, times = z['ic'], z['inttime']
        targets = [target]
    else:
        with timed(clocks, 'sample_ic_and_time_s'):
            ic = np.vstack(mod.densityStars.sample(mod.numOrbits, potential=pot)[0])
            times = pot.Tcirc(ic)*TCIRC
        targets = [mod.datasets[0].target, mod.datasets[1].target, target]
    with timed(clocks, 'verify_ic_s'):
        compare_arrays(ic, expected_ic, 'IC rows')
        compare_arrays(times, expected_time, 'durations')
    with mod.agama.setNumThreads(THREADS), timed(clocks, 'orbit_s'):
        matrices = mod.agama.orbit(potential=pot, ic=ic, time=times, Omega=0., targets=targets)
    with timed(clocks, 'fold_assemble_s'):
        if method == 'B':
            dens, raw25, raw_ring = matrices
            old25 = mod.datasets[1].fold_matrix(raw25)
            del raw25
        else:
            raw_ring = matrices[0] if isinstance(matrices, (tuple, list)) else matrices
        ring = mod.fold_losvd(raw_ring, 1, g.signs)
        del matrices, raw_ring
        require(ring.shape == (mod.numOrbits, ds.num_bsplines), 'wrong ring matrix')
        kin = np.concatenate((old25, ring), axis=1)
        del old25
    # Both methods start the objective with an empty response cache and identical subsampling.
    ds.response.cached = (None, None)
    with timed(clocks, 'frozen_s'):
        frozen = observables(ds, kin, old_fit['weights'], old_fit['upsilon'])
    fit = checked_fit(mod, [dens, kin], [mod.datasets[0], ds], clocks)
    with timed(clocks, 'joint_components_s'):
        joint = observables(ds, kin, fit['weights'], fit['upsilon'])
        require(np.isclose(joint['kinematic'], fit['penalty'], atol=1e-8, rtol=1e-12), 'joint score mismatch')
    clocks['same_result_wall_s'] = time.perf_counter()-start-clocks['verify_ic_s']
    tag = binding(point, parent_hash, ic, times, mod, g) if method == 'A' else None
    return (dens, kin), tag, dict(times=clocks, frozen=frozen, fitted=joint, penalty=fit['penalty'],
                                 upsilon=fit['upsilon'], weights_digest=array_digest(fit['weights']),
                                 probes=fit['probes'], process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def pair(name, methods, point, ctx, old_fit, out):
    mod, ds, _, g = ctx
    with np.load(point['path']) as z:
        expected_ic, expected_time = z['ic'], z['inttime']
    rows, first, delta_binding = {}, None, None
    for method in methods:
        print(f'{name} {method}: starting', flush=True)
        mats, tag, row = evaluate(method, point, ctx, old_fit, expected_ic, expected_time)
        rows[method] = row
        write_json(out/f'{name}_{method}.json', row)
        if tag:
            delta_binding = tag
        if first is None:
            first = mats
    # Matrices have a common orbit row order; compare the old and new blocks independently.
    nb = ds.num_bsplines
    diff = dict(dens=compare_arrays(first[0], mats[0], 'density'),
                inner=compare_arrays(first[1][:, :-nb], mats[1][:, :-nb], 'old25'),
                ring=compare_arrays(first[1][:, -nb:], mats[1][:, -nb:], 'ring'))
    for key in ('frozen', 'fitted', 'upsilon', 'penalty', 'weights_digest'):
        require(rows['A'][key] == rows['B'][key], f'{name}: mismatched {key}')
    # Only a validated delta is published; both full matrices were comparison temporaries.
    side = out/f"ringdelta_{name}_{g.digest[:12]}_{delta_binding['parent_sha256'][:12]}.npz"
    io = save_delta(side, mats[1][:, -nb:], delta_binding)
    io.update(bytes=side.stat().st_size, sha256=file_digest(side), file=side.name)
    comparison = {}
    for key in ('orbit_s', 'same_result_wall_s'):
        a, b = (rows[k]['times'][key] for k in 'AB')
        comparison[key] = dict(A=a, B=b, saved_s=b-a, speedup=b/a)
    result = dict(method_order=methods, max_abs_matrix_differences=diff, timing=comparison, sidecar=io,
                  parent_bytes=point['path'].stat().st_size, rows=rows)
    write_json(out/f'{name}_comparison.json', result)
    print(f'{name}: {comparison}; sidecar {side.name}', flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    run = parser.add_mutually_exclusive_group(required=True)
    run.add_argument('--dry-run', action='store_true')
    run.add_argument('--output', type=Path, help='new directory, never an existing run')
    args = parser.parse_args(argv)
    report = json.loads(args.report.read_text())
    init = time.perf_counter()
    mod, full = load_mod(False), load_mod(True)
    points = sources(report, mod)
    g = geometry(mod, full)
    ds, target = updated_dataset(mod, full, g)
    stars = full.xy_a2vleP_P21
    setup = dict(geometry=g.digest, parent_geom=mod.GEOM_HASH, sources={k:str(v['path']) for k,v in points.items()},
                 old_stars=len(mod.xy_a2vleP_P21), all_stars=len(stars), ring_stars=len(g.outer),
                 boundary_src=stars['src'][g.hit].tolist(), kernel_hash=ds.kernel_hash, ring_r_outer=g.upper)
    print('PREFLIGHT', json.dumps(setup), flush=True)
    print('compact: A then B; intermq: B then A; 4 integrations, frozen predictions + joint fits.', flush=True)
    if args.dry_run:
        return
    out = args.output
    require(len(os.sched_getaffinity(0)) == THREADS, 'need eight pinned CPUs (use launcher)')
    require(shutil.disk_usage(out.parent).free >= 2*1024**3, 'insufficient disk reserve')
    out.mkdir()
    setup.update(members=[stars['src'][i].tolist() for i in g.members], gh_observed=ds.ghm_val.tolist(),
                 gh_error=ds.ghm_err.tolist(), gh_columns=['V_code','sigma_code','h3','h4','h5','h6'],
                 vscale_kms=mod.vscale, outer_polygon=g.ring.tolist(), ring_grid=[g.gx.tolist(), g.gy.tolist()],
                 script_sha256=file_digest(__file__), report_sha256=file_digest(args.report),
                 harness_sha256=file_digest(mod.__file__), host=socket.gethostname(),
                 affinity=sorted(os.sched_getaffinity(0)), orbit_threads=THREADS, blas_threads=1,
                 init_s=time.perf_counter()-init)
    write_json(out/'setup.json', setup)
    fits, results = {}, {}
    for name, point in points.items():
        fits[name], info = control(mod, point)
        write_json(out/f'{name}_control.json', info)
    for name, order in zip(POINTS, ('AB', 'BA')):
        results[name] = pair(name, order, points[name], (mod, ds, target, g), fits[name], out)
    difference = {}
    for label in ('frozen_ring', 'joint26'):
        vals = [v['rows']['A']['frozen']['ring_velocity_score'] if label == 'frozen_ring'
                else v['rows']['A']['penalty'] for v in results.values()]
        difference[label] = vals[1]-vals[0]
    write_json(out/'comparison.json', dict(status='ok', results=results, intermediate_minus_compact=difference))
    print('intermediate - compact:', difference, flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1, user_api='blas'):
        main()
