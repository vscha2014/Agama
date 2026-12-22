"""One ser1 halo, stepped-26 inclination diagnostic. No optimizer or inventory scan."""
import argparse
import copy
import functools
import json
import os
import shutil
import signal
import sqlite3
import tempfile
import time
from contextlib import ExitStack, closing, contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

import orbit_process_pool as parallel
import run_regul_ser0 as reg
from run_incl_fan import DEFAULT_GRID

b, rl, v = reg.b, reg.rl, reg.v
ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / 'results/logs'
HISTORY = LOGS / 'ringonly_ser1_i90_A25q_T200/stepped26_ser1_i90_A25q_T200_joint.sqlite'
ART = LOGS / 'stepped26_20261130_133911/artifacts'
KEY = '35a5f49bab'
ANGLES = tuple(map(int, reversed(DEFAULT_GRID)))
LAM = (1., .03, .1, .3, 3., 10., 30.)
SEED, PILOT_N, CHUNK = 20261206, 4096, 128
LIMIT = .05


def put(path, data):
    doc = dict(data=data, sha256=rl.digest(data))
    if path.exists():
        b.require(get(path) == data, f'{path}: different content')
    else:
        reg.publish(path, doc)


def get(path):
    doc = json.loads(path.read_text())
    b.require(doc['sha256'] == rl.digest(doc['data']), f'{path}: checksum mismatch')
    return doc['data']


def local_mod(i, all_stars, threads=b.THREADS):
    args = SimpleNamespace(incl=i, suffix='pointfan', n_threads=threads, orblib_dir='unused')
    extra = ['--offline', '--data-sym', 'bi', '--model-sym', 'a', '--target-gamma', 'zero',
             '--n-apertures', '25', '--rings', 'quantile', '--velocity-errors', 'mixture']
    saved = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)}
    try:
        return b.gc.load_harness(args, 0, False, extra=extra + (['--r-max', 'none'] if all_stars else []),
                                 name=f'pointfan_{i}_{int(all_stars)}')
    finally:
        for s, handler in saved.items():
            signal.signal(s, handler)


def sky(mod, full, g):
    stars = full.xy_a2vleP_P21
    return b.array_digest(mod.gridx, mod.gridy, *mod.APERTURE_POLYGONS, mod.FOLD_V_SIGNS,
                          g.gx, g.gy, *g.images, g.signs, stars['src'], stars['sgn'],
                          *[stars['src'][m] for m in g.members], mod.gridv)


def read_inputs():
    with sqlite3.connect(HISTORY.as_uri()+'?mode=ro', uri=True) as db:
        name, data, checksum = db.execute(
            "SELECT parent,data,sha256 FROM history ORDER BY json_extract(data,'$.penalty'),parent LIMIT 1"
        ).fetchone()
    row = json.loads(data)
    b.require(name == row['parent'] and name.endswith('_'+KEY+'.npz') and rl.digest(row) == checksum,
              'best ser1 parent or historical checksum changed')
    ctx = rl.prepare(ART, rl.PROFILES['ser1'])
    b.require(ctx.mod.SER_ID == 1 and ctx.mod.numOrbits == 100000 and ctx.ds.num_aper == 26
              and reg.regul_default(ctx.mod) == 1 and reg.bounds(ctx.mod) == (.1, 1.6)
              and ctx.mod.UPS_SUBSAMPLE_FRAC == .25 and ctx.mod.UPS_XATOL == .005, 'wrong fit scheme')
    paths = list(map(Path, row['sources']))
    b.require(paths and all(p.name == name and b.file_digest(p) == row['parent_sha256'] for p in paths)
              and ctx.mod.orblib_key(**{k: row[k] for k in rl.PARAMS})[0] == name, 'source binding differs')
    point, ring = reg.va.verify(dict(row, alpha_implicit=False), ctx)
    views = {}
    for i in ANGLES:
        mod = ctx.mod if i == 90 else local_mod(i, False)
        full = b.load_mod(True) if i == 90 else local_mod(i, True)
        g = ctx.g if i == 90 else b.geometry(mod, full)
        ds, target = (ctx.ds, ctx.target) if i == 90 else b.updated_dataset(mod, full, g)
        geo = sky(mod, full, g)
        b.require(i == 90 or geo == views[90].sky, f'{i}: rebuilt and fixed polygons/membership differ; '
                  'separate geometries required, cannot alias')
        b.require(np.isclose(mod.kinemParams2['beta'], np.deg2rad(i)) and mod.kinemParams2['symmetry'] == 'a'
                  and mod.kinemParams2['gamma'] == mod.psf2 == 0 and ds.kernel_hash == ctx.ds.kernel_hash
                  and mod.incl == full.incl == i, 'wrong projection/observation target')
        views[i] = SimpleNamespace(mod=mod, full=full, g=g, ds=ds, ring=target, sky=geo)
    return row, point, ring, views


def spec(branch, i):
    orbit = i if branch == 'C' else 90
    projection = 90 if branch == 'A' else i
    return dict(branch=branch, i_requested=i, i_constraints=i, i_orbit=orbit, i_projection=projection)


def branches(i):
    return 'AB' if i == 90 else 'ABC'


def manifest(row, views, intervals, r_fit):
    sources = [Path(x.__file__) for x in (reg, v, reg.va, rl, b, b.gc, b.mc)]
    sources += [Path(__file__), Path(parallel.__file__), Path(views[90].mod.__file__), Path(views[90].mod.agama.schwarzlib.__file__),
                Path(views[90].mod.agama.__file__).with_name('agama.so'), ROOT/'py/losvd_velocity_errors.py',
                ROOT/'py/table3.dat', HISTORY, ART/'setup.json', ART/'comparison.json']
    return dict(schema='ser1-point-fan-v1', parent=row, family='compact', angles=list(ANGLES), lambdas=list(LAM),
                r_fit=r_fit, catalogue_seed=SEED, orbit_seed=b.SEED, brent_seed=b.SUBSEED, intervals=intervals,
                num_orbits=views[90].mod.numOrbits, Tcirc=b.TCIRC, integrator='AGAMA DOP853, accuracy=1e-8',
                potential='Multipole l24 m0 ngrid184, Sersic ser1 + Spheroid beta3 cutoff55 strength2.5',
                units=['kpc', 'vscale km/s', 'kpc/(vscale km/s)'], vscale=views[90].mod.vscale,
                components=reg.COMPONENTS, xpenq='2*lambda*N', projection_limit=LIMIT,
                quadrature='normalized trapezoid on stored timestamps', symmetry='bi/a, psf0, mixture',
                aliases={'C90': 'B90', 'B,C:fixed90': 'rebuilt at same i; identical sky grids and members'},
                geometry={str(i): dict(sky=w.sky, target=w.g.digest, axRZst=w.mod.axRZst,
                                        density=b.array_digest(w.mod.datasets[0].cons_val),
                                        constraints=b.array_digest(w.ds.cons_val, w.ds.cons_err))
                          for i, w in views.items()}, files={str(p): b.file_digest(p) for p in sources})


def weights(t):
    dt = np.diff(t)
    b.require(len(dt) and np.isfinite(dt).all() and (dt > 0).all(), 'invalid trajectory timestamps')
    return (np.r_[dt, 0.] + np.r_[0., dt]) / (2*dt.sum())


def targets(w):
    return [w.mod.datasets[0].target, w.mod.datasets[1].target, w.ring]


def fold(w, den, inner, ring):
    return den, np.concatenate((w.mod.datasets[1].fold_matrix(inner), w.mod.fold_losvd(ring, 1, w.g.signs)),
                               axis=-1)


def project(w, t, xv, stride=1):
    # Native LOSVD Targets consume intrinsic 6D, rotate BOTH x and v at beta=i,
    # apply model symmetry, and use the two different archived spatial grids.
    tgt = targets(w)
    rows = [[], [], []]
    with w.mod.agama.setNumThreads(1):
        for times, orbit in zip(t[:, ::stride], xv[:, ::stride], strict=True):
            sample = orbit, weights(times)
            for result, target in zip(rows, tgt):
                result.append(target(sample))
    return fold(w, *map(np.asarray, rows))


def initial(w, p, path):
    mod = w.mod
    mod.agama.setRandomSeed(b.SEED)
    pot = b.potential(mod, p)
    ic = np.vstack(mod.densityStars.sample(mod.numOrbits, potential=pot)[0])
    times = pot.Tcirc(ic)*b.TCIRC
    if mod.incl == 90:
        with np.load(path, allow_pickle=False) as z:
            b.compare_arrays(ic, z['ic'], 'edge-on IC')
            b.compare_arrays(times, z['inttime'], 'edge-on duration')
    return pot, ic, times


def integrate(w, pot, ic, duration, intervals, direct=()):
    kw = dict(targets=direct) if direct else {}
    with w.mod.agama.setNumThreads(b.THREADS):
        *native, t, xv = w.mod.agama.orbit(potential=pot, ic=ic, time=duration, Omega=0., accuracy=1e-8,
                                          trajsize=intervals+1, dtype='float64', separateTime=True, **kw)
    b.require(t.shape == (len(ic), intervals+1) and xv.shape == (*t.shape, 6)
              and t.dtype == xv.dtype == np.float64 and np.isfinite(xv).all() and np.all(np.diff(t) > 0)
              and np.all(t[:, 0] == 0) and np.allclose(t[:, -1], duration, rtol=1e-12, atol=0)
              and np.allclose(xv[:, 0], ic, rtol=1e-12, atol=1e-12), 'incomplete/reordered trajectories')
    return native, t, xv


def archive_mats(point, ring):
    den, inner = b.mc.load_matrices(point['path'])
    return den, np.concatenate((inner, ring), axis=1)


def fitted(w, ds, mats, lam, control_row=None):
    datasets = [w.mod.datasets[0], ds]
    if control_row is not None:
        b.require(lam == 1, 'control only at lambda=1')
        result = reg.control(w.mod, mats, datasets, control_row)
        reg.check_control(result, control_row)
        return result
    return reg.refit(w.mod, mats, datasets, lam)


def worker_config(w):
    den, kin = w.mod.datasets
    return dict(density=den.target_params, density_val=den.cons_val, density_err=den.cons_err,
                inner=kin.target_params, signs=kin.fold_v_signs, ring_signs=w.g.signs,
                ring=dict(w.mod.kinemParams2, apertures=w.g.images, gridx=w.g.gx, gridy=w.g.gy))


def init_worker(configs):
    global _worker_mod, _configs
    _configs = configs
    _worker_mod = local_mod(90, False, threads=1)


@functools.cache
def worker_view(i):
    # Reuse the actual harness methods, not a second implementation of the score.
    # Do not recompute any observational constraints at worker affinity.
    mod, cfg = _worker_mod, _configs[i]
    den, kin = map(copy.copy, mod.datasets)
    den.cons_val, den.cons_err = cfg['density_val'], cfg['density_err']
    den.target = mod.agama.Target(**cfg['density'])
    kin.target, kin.fold_v_signs = mod.agama.Target(**cfg['inner']), cfg['signs']
    proxy = SimpleNamespace(**{**vars(mod), 'datasets': [den, kin], 'incl': i})
    return SimpleNamespace(mod=proxy, ring=mod.agama.Target(**cfg['ring']), g=SimpleNamespace(signs=cfg['ring_signs']))


def pack_obs(ds):
    fields = ('num_aper', 'num_cons', 'num_bsplines', 'mod_degree', 'mod_gridv', 'ghbasis', 'ghm_val',
              'ghm_err', 'cons_val', 'cons_err', 'aperture_mass', 'aperture_mass_err')
    return {field: getattr(ds, field) for field in fields}, ds.response.kernels


def fit_task(job):
    i, (attrs, kernels), descriptor, lam, ref = job
    w = worker_view(i)
    ds = copy.copy(w.mod.datasets[1])
    vars(ds).update(attrs)
    ds.response = b.VelocityResponse(w.mod.agama, ds, kernels)
    with descriptor.open() as mats, w.mod.agama.setNumThreads(1):
        return fitted(w, ds, mats, lam, ref)


def fit_result(fn, job):
    try:
        return fn(job)
    except MemoryError:
        raise  # resource failure: leave this key unpublished so fewer workers can resume
    except Exception as exc:
        return dict(status='failed', error=f'{type(exc).__name__}: {exc}')


def worker_fit(item):
    return fit_result(fit_task, item[1])


def fit_batch(jobs, dispatch):
    # Coordinator owns observations, publication and gates. Workers receive only
    # small numeric constraints and descriptors for the same immutable matrices.
    if dispatch is None:
        for key, args in jobs:
            yield key, fit_result(lambda a: fitted(*a), args)
    else:
        tasks = ((key, (int(w.mod.incl), pack_obs(ds), mats, lam, ref))
                 for key, (w, ds, mats, lam, ref) in jobs)
        with closing(dispatch(worker_fit, tasks)) as results:
            for (key, _), rec in results:
                yield key, rec


def probe_projection(job):
    i, t, xv = job
    return b.array_digest(*project(worker_view(i), t, xv)), tuple(os.sched_getaffinity(0))


def probe_workers(count, views):
    # A cheap read-only smoke test of spawn, native target reconstruction and
    # CPU affinity; no trajectory integration, fit or real catalogue draw.
    rng = np.random.default_rng(19)
    t, xv = np.linspace(0., 2., 33)[None, :], rng.normal(size=(1, 33, 6))
    refs = {i: b.array_digest(*project(w, t, xv)) for i, w in views.items()}
    with parallel.workers(count, init_worker, ({i: worker_config(w) for i, w in views.items()},)) as dispatch:
        for (i, _, _), (sha, affinity) in dispatch(probe_projection, [(i, t, xv) for i in views]):
            b.require(sha == refs[i] and len(affinity) == 1, f'i={i}: worker projection/affinity mismatch')
    print('Worker preflight ok: synthetic 6D projections identical at every angle')


def access(mats, write=False):
    return mats.open(write) if isinstance(mats, parallel.Matrices) else nullcontext(mats)


@contextmanager
def supply(mats, dispatch):
    if dispatch is None:
        yield mats
        return
    b.require(all(a.dtype == mats[0].dtype for a in mats), 'matrix dtype mismatch')
    with parallel.shared_matrices([a.shape for a in mats], mats[0].dtype) as shared:
        with shared.open(write=True) as dest:
            for dst, src in zip(dest, mats):
                np.copyto(dst, src)
        del mats, dest, dst, src
        yield shared


def pilot_report(w, mats, dispatch):
    report = {}
    for k in ('coarse', 'fine'):
        # Include the terminal aperture and outer ring on orbits that actually visit them.
        def outer_mass(kin):
            return kin.reshape(len(kin), 26, -1)[:, -2:] @ w.ds.response.integrals
        with access(mats[k]) as projected, access(mats['native']) as native:
            dm = outer_mass(projected[1]) - outer_mass(native[1])
            report[k] = dict(matrix_rel_l2=[float(np.linalg.norm(x-y)/np.linalg.norm(y))
                                            for x, y in zip(projected, native)],
                             max_ap25_26_mass_error=abs(dm).max(axis=0).tolist(), fits={})
    lambdas = (1., min(LAM), max(LAM))
    jobs = [((k, lam), (w, w.ds, matrix, lam, None)) for k, matrix in mats.items() for lam in lambdas]
    fits = dict(fit_batch(jobs, dispatch))
    for rec in fits.values():
        b.require(rec['status'] == 'ok', rec.get('error', 'failed pilot fit'))
    for lam in lambdas:
        ref = fits['native', lam]
        for k in ('coarse', 'fine'):
            rec = fits[k, lam]
            dz = np.asarray(rec['residuals']) - ref['residuals']
            report[k]['fits'][reg.tag(lam)] = dict(dP=rec['penalty']-ref['penalty'],
                dU=rec['upsilon']-ref['upsilon'], max_abs_dz=float(np.max(abs(dz))),
                max_mass_dz=float(np.max(abs(dz[:, -1]))), dz=dz.tolist())
    return report


def pilot_group(out, m, mh, sources, orbit_view, state, dispatch=None):
    # Use a reproducible subset of full chunks. Keep these trajectories for the
    # full fan, not native matrices. B70 and B90 share even the pilot integration.
    pot, ic, duration = state
    blocks = np.sort(np.random.default_rng(b.SUBSEED).choice(len(ic)//CHUNK, PILOT_N//CHUNK, replace=False))
    pieces = {case: [[], []] for case in sources}
    direct = [tg for w in sources.values() for tg in targets(w)]
    i = int(orbit_view.mod.incl)
    started = time.monotonic()
    for block in blocks:
        start = int(block)*CHUNK
        ids = np.arange(start, start+CHUNK)
        native, t, xv = integrate(orbit_view, pot, ic[ids], duration[ids], m['intervals'], direct)
        chunk(out, mh, i, ids, ic[ids], duration[ids], (t, xv))
        for j, (case, w) in enumerate(sources.items()):
            for parts, matrix in zip(pieces[case], fold(w, *native[3*j:3*j+3])):
                parts.append(matrix)
        print(f'pilot i_orbit={i}: block {start} done', flush=True)
    integration_s = time.monotonic()-started
    cases, projection_s = {}, 0.
    for case, w in sources.items():
        with ExitStack() as stack:
            mats = {'native': stack.enter_context(supply(tuple(map(np.concatenate, pieces.pop(case))), dispatch))}
            tick = time.monotonic()
            for tag, stride in [('coarse', 2), ('fine', 1)]:
                mats[tag] = stack.enter_context(projected(out, i, w, m, blocks*CHUNK, stride, dispatch))
            projection_s += time.monotonic()-tick
            if dispatch:
                with np.load(chunk_path(out, i, int(blocks[0])*CHUNK), allow_pickle=False) as z:
                    serial = project(w, z['t'][:2], z['xv'][:2])
                with access(mats['fine']) as actual:
                    b.require(all(np.array_equal(a[:2], s) for a, s in zip(actual, serial)),
                              f'{case}: process and serial projection differ')
            cases[case] = pilot_report(w, mats, dispatch)
    return dict(manifest=mh, blocks=blocks.tolist(), elapsed_projection_and_integration_s=integration_s+projection_s,
                cases=cases)


def pilot_ok(cases):
    b.require(set(cases) == {'B90', 'B70', 'C70'}, 'incomplete projection pilot')
    for case in cases.values():
        for resolution in ('coarse', 'fine'):
            fits = case[resolution]['fits']
            b.require(set(fits) == {'1', '0.03', '30'} and all(np.isfinite(v['dP']) for v in fits.values()),
                      'missing projection comparisons')
        for record in case['fine']['fits'].values():
            b.require(abs(record['dP']) <= LIMIT and abs(record['dU']) <= .005
                      and record['max_abs_dz'] <= .1, 'projection gate failed; inspect pilot before proceeding')


def chunk_path(out, i, start):
    return out/'trajectories'/f'i{i}_{start:06}.npz'


def ensure_space(out, m):
    size = m['num_orbits'] * len(ANGLES) * ((m['intervals']+1)*7*8 + 64)
    free = shutil.disk_usage(out if out.exists() else out.parent).free
    existing = sum(p.stat().st_size for p in (out/'trajectories').glob('i*.npz'))
    b.require(free >= max(size-existing, 0)+rl.FLOOR, 'insufficient space including 20 GiB reserve')
    print(f"trajectory payload {size/rl.GIB:.1f} GiB, free {free/rl.GIB:.1f} GiB, reserve 20 GiB")


def chunk(out, mh, i, ids, ic, duration, data=None):
    path = chunk_path(out, i, int(ids[0]))
    binding = [mh, i, int(ids[0]), b.array_digest(ids, ic, duration)]
    if path.exists():
        with np.load(path, allow_pickle=False) as z:
            sha = str(z['sha256'])
            b.require(json.loads(str(z['binding'])) == binding and b.array_digest(z['t'], z['xv']) == sha
                      and binding[-1] == b.array_digest(z['orbit_id'], z['ic'], z['duration'])
                      and (data is None or b.array_digest(*data) == sha), f'{path}: trajectory binding differs')
    else:
        b.require(data is not None, f'{path}: missing chunk')
        t, xv = data
        sha = b.array_digest(t, xv)
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.tmp') as f:
            np.savez(f, binding=rl.encode(binding), orbit_id=ids, ic=ic, duration=duration,
                     t=t, xv=xv, sha256=sha)
            f.flush()
            os.fsync(f.fileno())
            os.link(f.name, path)
        b.storage.fsync_directory(path.parent)
    return sha


def trajectory(out, i, w, state, m, mh):
    pot, ic, duration = state
    hashes = []
    seal = out/f'trajectory_i{i}.json'
    for start in range(0, len(ic), CHUNK):
        ids = np.arange(start, min(start+CHUNK, len(ic)))
        data = None
        if not chunk_path(out, i, start).exists():
            b.require(not seal.exists(), f'i{i}, row {start}: missing sealed chunk')
            if start % (CHUNK*40) == 0:
                ensure_space(out, m)
            _, *data = integrate(w, pot, ic[ids], duration[ids], m['intervals'])
        hashes.append(chunk(out, mh, i, ids, ic[ids], duration[ids], data))
    put(seal, dict(manifest=mh, angle=i, chunks=hashes, ic_time=b.array_digest(ic, duration)))
    return rl.digest(hashes)


def project_task(job, view=None):
    path, angle, start, offset, count, stride, dest = job
    w = worker_view(angle) if view is None else view
    with np.load(path, allow_pickle=False) as z:
        b.require(np.array_equal(z['orbit_id'], np.arange(start, start+count)), f'{path}: wrong orbit order')
        block = project(w, z['t'], z['xv'], stride)
    with access(dest, write=True) as mats:
        for dst, src in zip(mats, block, strict=True):
            b.require(src.shape == (count, dst.shape[1]), f'{path}: incomplete projection')
            dst[offset:offset+count] = src
    return count


@contextmanager
def projected(out, i, w, m, starts, stride, dispatch):
    # Pilot chunks are sparse in the orbit archive but dense in the pilot fit.
    chunks = [(int(s), min(CHUNK, m['num_orbits']-int(s))) for s in starts]
    n = sum(count for _, count in chunks)
    shapes = [(n, len(w.mod.datasets[0].target)), (n, w.ds.num_aper*w.ds.num_bsplines)]
    cm = parallel.shared_matrices(shapes) if dispatch else nullcontext(tuple(np.empty(s, np.float32) for s in shapes))
    with cm as dest:
        jobs, offset = [], 0
        for start, count in chunks:
            jobs.append((chunk_path(out, i, start), int(w.mod.incl), start, offset, count, stride, dest))
            offset += count
        results = (dispatch(project_task, jobs) if dispatch else ((j, project_task(j, w)) for j in jobs))
        tick = time.monotonic()
        with closing(results):
            done = 0
            for j, size in results:
                done += size
                if done == n or done//(64*CHUNK) != (done-size)//(64*CHUNK):
                    print(f'projection {i}->{w.mod.incl:g}: {done}/{n}, '
                          f'{done/(time.monotonic()-tick):.1f} orbits/s', flush=True)
        b.require(done == n, 'incomplete projected matrix')
        yield dest


def name(branch, i, r, lam):
    return f'{branch}{i}_r{r}_L{reg.tag(lam)}'


def expected(m):
    return {name(k, i, r, lam): (k, i, r, lam) for i in ANGLES for k in branches(i)
            for r in range(m['r_fit']+1) for lam in LAM}


def use_control(k, i, r, lam):
    return (k, i, r, lam) == ('A', 90, 0, 1.)


def read_fits(out, m):
    mh, keys = rl.digest(m), expected(m)
    rows = {}
    for p in (out/'fits').glob('*.json'):
        rec = get(p)
        k, i, r, lam = keys[p.stem]
        b.require(rec['manifest'] == mh and rec['lam'] == lam and rec['r'] == r
                  and all(rec[f] == val for f, val in spec(k, i).items()), f'{p}: foreign fit')
        if rec['status'] == 'ok':
            z = np.asarray(rec['residuals'])
            b.require(z.shape == (26, 7) and np.allclose((z*z).sum(axis=1), rec['aperture_penalty'],
                      rtol=reg.TOL_DECOMP[0], atol=reg.TOL_DECOMP[1]), f'{p}: residual decomposition')
            if use_control(k, i, r, lam):
                reg.check_control(rec, m['parent'])
        obs = get(out/'observations'/f"{rec['observations']}.json")
        b.require(rl.digest(obs) == rec['observations'], f'{p}: observations changed')
        if k != 'A':
            seal = get(out/f"trajectory_i{rec['i_orbit']}.json")
            b.require(seal['manifest'] == mh and rl.digest(seal['chunks']) == rec['trajectory_digest'],
                      f'{p}: trajectory binding differs')
        rows[p.stem] = rec
    return rows


def observation(out, w, r):
    cat, vel = v.catalogue(w.full, r, SEED)
    ds = v.observations(w.mod, cat, w.g)[1] if r else w.ds
    data = dict(sky=w.sky, r=r, seed=SEED, velocity_digest=vel,
                src=cat.xy_a2vleP_P21['src'].tolist(), apertures=list(range(1, 27)),
                vscale=w.mod.vscale, velocity_unit='code (multiply by vscale for km/s)', mass_unit='fraction',
                **{f: getattr(ds, f).tolist() for f in ('ghm_val', 'ghm_err', 'aperture_mass', 'aperture_mass_err')})
    key = rl.digest(data)
    put(out/'observations'/f'{key}.json', data)
    return ds, key, vel


def run(out, m, row, point, ring, views, pilot_only, count=1):
    cm = (parallel.workers(count, init_worker, ({i: worker_config(w) for i, w in views.items()},))
          if count > 1 else nullcontext(None))
    with cm as dispatch, supply(archive_mats(point, ring), dispatch) as archive:
        _run(out, m, row, point, views, pilot_only, archive, dispatch)


def _run(out, m, row, point, views, pilot_only, archive, dispatch):
    mh = rl.digest(m)
    rows = read_fits(out, m)
    b.require(all(r['status'] == 'ok' for r in rows.values()), 'recorded fit failure; inspect before continuing')
    for lam in LAM:
        if name('B', 90, 0, lam) in rows:
            full_gate(rows, lam)
    obs = functools.lru_cache(None)(lambda i, r: observation(out, views[i], r))
    states = functools.lru_cache(None)(lambda i: initial(views[i], point['params'], point['path']))
    def batch(k, i, tasks, mats, traj=None):
        metadata = {}
        def jobs():
            for r, lam in tasks:
                key = name(k, i, r, lam)
                if key in rows:
                    continue
                ds, oid, vel = obs(i, r)
                b.require(vel == obs(90, r)[2], 'catalogues not paired by source star')
                metadata[key] = dict(manifest=mh, **spec(k, i), parent=row['parent'], params=point['params'],
                                     aperture_mode='fixed90' if k == 'A' else 'rebuilt=fixed90',
                                     aperture_digest=views[i].sky, r=r, lam=lam, observations=oid, trajectory_digest=traj)
                yield key, (views[i], ds, mats, lam, row if use_control(k, i, r, lam) else None)
        tick = time.monotonic()
        with closing(fit_batch(jobs(), dispatch)) as results:
            for key, result in results:
                rec = metadata[key] | result
                put(out/'fits'/f'{key}.json', rec)
                b.require(rec['status'] == 'ok', f"{key}: {rec.get('error')}")
                rows[key] = rec
                print(f"{key}: P={rec['penalty']:.8f}", flush=True)
        if metadata:
            print(f'{k}{i}: {len(metadata)} fits, {3600*len(metadata)/(time.monotonic()-tick):.1f} fits/h', flush=True)

    if name('A', 90, 0, 1.) in rows:
        # A resume may switch between serial and worker affinity. Never trust a
        # saved control as evidence that the current numerical runtime matches.
        (_, rec), = fit_batch([('control', (views[90], views[90].ds, archive, 1., row))], dispatch)
        reg.check_control(rec, row)
    batch('A', 90, [(0, 1.)], archive)
    pilot = out/'pilot.json'
    if not pilot.exists():
        cases = {}
        for orbit, sources in [(90, {'B90': views[90], 'B70': views[70]}), (70, {'C70': views[70]})]:
            path = out/f'pilot_orbit{orbit}.json'
            if not path.exists():
                put(path, pilot_group(out, m, mh, sources, views[orbit], states(orbit), dispatch))
            doc = get(path)
            b.require(doc['manifest'] == mh and set(doc['cases']) == set(sources), 'invalid pilot case')
            cases.update(doc['cases'])
        put(pilot, dict(manifest=mh, cases=cases))
    gate(out, m)
    if pilot_only:
        return
    sealed = {}
    for i in ANGLES:
        for k in branches(i):
            orbit = spec(k, i)['i_orbit']
            if k != 'A' and orbit not in sealed:
                sealed[orbit] = trajectory(out, orbit, views[orbit], states(orbit), m, mh)
            todo = [(r, lam) for r in range(m['r_fit']+1) for lam in LAM if name(k, i, r, lam) not in rows]
            if todo:
                cm = (nullcontext(archive) if k == 'A' else
                      projected(out, orbit, views[i], m, range(0, m['num_orbits'], CHUNK), 1, dispatch))
                with cm as mats:
                    traj = None if k == 'A' else sealed[orbit]
                    if k == 'B' and i == 90:
                        batch(k, i, [(0, lam) for lam in LAM], mats, traj)
                        for lam in LAM:
                            full_gate(rows, lam)
                    batch(k, i, todo, mats, traj)
    summarize(out, m, rows, complete=True)


def full_gate(rows, lam):
    a, b90 = (rows[name(k, 90, 0, lam)] for k in 'AB')
    b.require(abs(b90['penalty']-a['penalty']) <= LIMIT, f'full 90-degree replay: dP exceeds {LIMIT} at {lam}')


def gate(out, m):
    control = get(out/'fits'/f"{name('A', 90, 0, 1.)}.json")
    b.require(control['manifest'] == rl.digest(m), 'foreign archive control')
    reg.check_control(control, m['parent'])
    pilot = get(out/'pilot.json')
    b.require(pilot['manifest'] == control['manifest'], 'foreign pilot')
    pilot_ok(pilot['cases'])
    print('PILOT GATE ok (archive control, coarse/fine vs native at 90 and 70 degrees)')


def summarize(out, m, rows, complete=False):
    expected_n = len(expected(m))
    failed = [k for k, r in rows.items() if r['status'] != 'ok']
    print(f'fits {len(rows)}/{expected_n}, failed={failed}; C90=B90, rebuilt sky=fixed90')
    if len(rows) != expected_n or failed:
        b.require(not complete, 'incomplete fan')
        return
    pairs = []
    for i in ANGLES:
        for lam in LAM:
            grouped = []
            for r in range(m['r_fit']+1):
                a, bb, c = (rows[name(k, i, r, lam)] for k in ('AB'+('B' if i == 90 else 'C')))
                for label, left, right in [('A-B', a, bb), ('B-C', bb, c), ('Cfixed-Calg', c, c)]:
                    delta = {k: left[k]-right[k] for k in ('penalty', 'upsilon', 'n_eff')}
                    grouped.append(dict(i=i, lam=lam, r=r, contrast=label, **delta,
                        dP_component=(np.array(left['penalty_by_component'])-right['penalty_by_component']).tolist(),
                        dz=(np.array(left['residuals'])-right['residuals']).tolist()))
            pairs.extend(grouped)
            for label in ('A-B', 'B-C'):
                vals = [item['penalty'] for item in grouped if item['contrast'] == label]
                print(f'i={i} L={lam:g} {label}: dP(r0)={vals[0]:+.5f}; '
                      f'paired r>0 [16,50,84]%={np.percentile(vals[1:], [16,50,84]).round(5)}')
    put(out/'contrasts.json', dict(manifest=rl.digest(m), pairs=pairs))
    print('Point fan only. Stop here for PI review.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('preflight', 'pilot', 'chain', 'resume', 'check-pilot', 'summary'))
    parser.add_argument('output', type=Path)
    parser.add_argument('--intervals', type=int, default=4096)
    parser.add_argument('--r-fit', type=int, default=20)
    parser.add_argument('--workers', type=int, default=1, help='pinned processes for projection/fits (1 = serial)')
    args = parser.parse_args()
    out = args.output.resolve()
    b.require(out.parent == LOGS and out.name.startswith('pointfan_ser1_'), 'use logs/pointfan_ser1_<name>')
    path = out/'manifest.json'
    if args.mode in ('check-pilot', 'summary'):
        m = get(path)
        return gate(out, m) if args.mode == 'check-pilot' else summarize(out, m, read_fits(out, m))
    b.require(args.mode != 'resume' or path.is_file(), 'resume requires an existing manifest')
    b.require(not out.exists() or path.is_file(), 'refusing existing directory without manifest')
    old = get(path) if path.exists() else None
    n, r = (old['intervals'], old['r_fit']) if old else (args.intervals, args.r_fit)
    b.require(n >= 2 and n % 2 == 0 and r >= 1, 'positive paired catalogue count and even intervals required')
    print(f'Projection/fit workers={args.workers}, available slots={parallel.worker_cpus(args.workers)}')
    row, point, ring, views = read_inputs()
    m = manifest(row, views, n, r)
    b.require(json.loads(rl.encode(m)) == m, 'manifest not JSON round-trip stable')
    ensure_space(out, m)
    b.require(not old or old == m, 'manifest changed; do not resume this directory')
    print(f'PREFLIGHT {KEY}: 5 angles, identical fixed/rebuilt sky, {len(expected(m))} fits, r=0..{r}, '
          f'{n} time intervals, inputs verified')
    if args.mode == 'preflight':
        if old:
            read_fits(out, m)
        if args.workers > 1:
            probe_workers(args.workers, views)
        print('PREFLIGHT ok: no IC sampling, orbit, solve or run output')
        return
    if not old:
        out.mkdir(mode=0o700)
        for sub in ('trajectories', 'fits', 'observations'):
            (out/sub).mkdir()
        put(path, m)
    with rl.lock_dir(out), threadpool_limits(limits=1, user_api='blas'):
        run(out, m, row, point, ring, views, args.mode == 'pilot', args.workers)


if __name__ == '__main__':
    with threadpool_limits(limits=1, user_api='blas'):
        main()
