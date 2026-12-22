"""Paired stepped-26 benchmark for the superseded Sersic 16.4' (ser_id=0) libraries.

The current harness refuses ser_id=0, so the harness that built these libraries (commit
10d0c4f) is extracted from git, checked by SHA-256 and imported instead. Geometry, data,
integration and fits are those of run_stepped26_benchmark (imported unchanged as `b`).
Diagnostic only: ser0 results are not mixed with ser1 (DECISIONS 2026-11-22, 2026-12-04).
"""
import argparse
import functools
import hashlib
import json
import os
import shutil
import signal
import socket
import subprocess
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

from threadpoolctl import threadpool_limits

import run_stepped26_benchmark as b


HERE = Path(__file__).resolve().parent
HARNESS_COMMIT = '10d0c4f'
HARNESS_SHA256 = 'dca5a333bf19200b7ca1bfcec54641f8469128ec5a0163dd5ad7a94d239376b3'
HARNESS_REL = 'py/Fornax_P21_PCA_w3Sersic_orblib_exp.py'
SERSIC_ARCMIN = 16.4
POINTS = ('compact', 'nearsph')
PARAMS = ('Q', 'gh', 'rh', 'rho0', 'alpha')
_KEEP = []


@functools.cache
def harness_file():
    data = subprocess.run(['git', '-C', str(HERE.parent), 'show', f'{HARNESS_COMMIT}:{HARNESS_REL}'],
                          check=True, capture_output=True).stdout
    b.require(hashlib.sha256(data).hexdigest() == HARNESS_SHA256, 'archived harness has a different SHA-256')
    # Private copy for this process; removed at interpreter exit.
    tmp = tempfile.TemporaryDirectory(prefix='harness_ser0_')
    path = Path(tmp.name)/Path(HARNESS_REL).name
    path.write_bytes(data)
    _KEEP.append(tmp)
    return path


def load_mod(all_stars=False):
    ns = SimpleNamespace(incl=90., suffix='stepped26', n_threads=b.THREADS, orblib_dir='unused')
    extra = ['--offline', '--data-sym', 'bi', '--model-sym', 'a', '--target-gamma', 'zero',
             '--n-apertures', '25', '--rings', 'quantile', '--velocity-errors', 'mixture', '--ser-id', '0']
    handlers = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)}
    table = os.environ.get('AGAMA_TABLE3')
    # The archived copy lives outside py/: point it at the repository catalogue.
    os.environ['AGAMA_TABLE3'] = str(HERE/'table3.dat')
    try:
        mod = b.gc.load_harness(ns, 0, False, extra=extra + (['--r-max', 'none'] if all_stars else []),
                                name=f'stepped26ser0_all{int(all_stars)}', path=str(harness_file()))
    finally:
        for s, handler in handlers.items():
            signal.signal(s, handler)
        if table is None:
            os.environ.pop('AGAMA_TABLE3')
        else:
            os.environ['AGAMA_TABLE3'] = table
    b.require(b.file_digest(mod.__file__) == HARNESS_SHA256 and mod.SER_ID == 0
              and mod.scaleRst == mod.sc*SERSIC_ARCMIN/60 and not hasattr(mod, 'SERSIC_RE_ARCMIN')
              and mod.DSYM_CODE == 321 and mod.alphah == 2.0, 'not the archived 16.4 arcmin harness')
    return mod


def library_params(meta, mod):
    """Halo parameters of a library; without alpha.npy the potential used the harness alphah."""
    implicit = 'alpha' not in meta
    params = {k: meta[k] for k in PARAMS[:4]}
    params['alpha'] = float(mod.alphah) if implicit else meta['alpha']
    key = mod.orblib_key(**{k: v for k, v in params.items() if not (implicit and k == 'alpha')})[0]
    return params, implicit, key


def expected_metadata(mod, params, implicit, sersic=None):
    expected = dict(b.gc.expected_metadata(mod, params), intTime=b.TCIRC, dsym_code=mod.DSYM_CODE,
                    sersic_re_arcmin=sersic)
    if implicit:
        expected['alpha'] = None
    return expected


def sources(report, mod, parents):
    ctl = report['control']
    b.require(report['status'] == 'ok' and ctl['variant'] == b.VARIANT and ctl['ic_seed'] == b.SEED
              and ctl['int_time'] == b.TCIRC and ctl['mode'] == mod.VELOCITY_ERRORS == 'mixture'
              and report['args']['subsample_seed'] == b.SUBSEED and report['incl'] == mod.incl == 90
              and set(ctl['points']) == set(POINTS), 'wrong control scheme')
    geo = report['variants'][b.VARIANT]
    b.require((geo['geom_hash'], geo['history_id'], geo['kernel_hash']) ==
              (mod.GEOM_HASH, mod.HISTORY_ID, mod.datasets[1].kernel_hash), 'old targets or constraints differ')
    points = {}
    for name in POINTS:
        entry = report['points'][name]
        run = entry['runs'][f'T{b.TCIRC}_s{b.SEED}']
        b.require(run['control'] == 'ok' and run['ic']['ic_identical'] is True
                  and entry['seed'] == b.SEED, f'{name}: failed source control')
        origin = Path(run['ic']['ic_library'])
        b.require(set(entry['params']) == set(PARAMS) and origin.is_file(), f'{name}: incompatible report point')
        meta = b.storage.metadata(origin, deep=False)
        params, implicit, key = library_params(meta, mod)
        b.require(params == entry['params'] and key == origin.name, f'{name}: incompatible library/key')
        b.require('beta' not in meta and
                  b.storage.compatible_metadata(meta, expected_metadata(mod, params, implicit))
                  and b.gc.library_shapes(origin) == dict(
                      matrix_dens=(mod.numOrbits, len(mod.datasets[0].target)),
                      matrix_kinem=(mod.numOrbits, 25*mod.datasets[1].num_bsplines)),
                  f'{name}: incompatible archive metadata')
        # The ring batch must find the control parent in its inventory: use the copy there.
        copies = sorted(parents.rglob(origin.name))
        origin_sha = b.file_digest(origin)
        b.require(copies and all(c == origin or b.file_digest(c) == origin_sha for c in copies),
                  f'{name}: no identical copy under {parents}')
        points[name] = dict(path=copies[0], params=params, ref=ctl['points'][name], source=entry['source'],
                            alpha_implicit=implicit, report_library=str(origin))
    return points


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--parents', type=Path, required=True, help='root of the ring-batch parents')
    run = parser.add_mutually_exclusive_group(required=True)
    run.add_argument('--dry-run', action='store_true')
    run.add_argument('--output', type=Path, help='new directory, never an existing run')
    args = parser.parse_args(argv)
    report = json.loads(args.report.read_text())
    init = time.perf_counter()
    mod, full = load_mod(False), load_mod(True)
    points = sources(report, mod, args.parents.resolve())
    g = b.geometry(mod, full)
    ds, target = b.updated_dataset(mod, full, g)
    stars = full.xy_a2vleP_P21
    setup = dict(geometry=g.digest, parent_geom=mod.GEOM_HASH, sources={k: str(v['path']) for k, v in points.items()},
                 report_libraries={k: v['report_library'] for k, v in points.items()},
                 alpha_implicit={k: v['alpha_implicit'] for k, v in points.items()},
                 old_stars=len(mod.xy_a2vleP_P21), all_stars=len(stars), ring_stars=len(g.outer),
                 boundary_src=stars['src'][g.hit].tolist(), kernel_hash=ds.kernel_hash, ring_r_outer=g.upper,
                 harness_commit=HARNESS_COMMIT, sersic_arcmin=SERSIC_ARCMIN, history_id=mod.HISTORY_ID)
    print('PREFLIGHT', json.dumps(setup), flush=True)
    print('compact: A then B; nearsph: B then A; 4 integrations, frozen predictions + joint fits.', flush=True)
    if args.dry_run:
        return
    out = args.output
    b.require(len(os.sched_getaffinity(0)) == b.THREADS, 'need eight pinned CPUs (use launcher)')
    b.require(shutil.disk_usage(out.parent).free >= 2*1024**3, 'insufficient disk reserve')
    out.mkdir()
    setup.update(members=[stars['src'][i].tolist() for i in g.members], gh_observed=ds.ghm_val.tolist(),
                 gh_error=ds.ghm_err.tolist(), gh_columns=['V_code', 'sigma_code', 'h3', 'h4', 'h5', 'h6'],
                 vscale_kms=mod.vscale, outer_polygon=g.ring.tolist(), ring_grid=[g.gx.tolist(), g.gy.tolist()],
                 script_sha256=b.file_digest(__file__), base_script_sha256=b.file_digest(b.__file__),
                 report_sha256=b.file_digest(args.report), harness_sha256=b.file_digest(mod.__file__),
                 host=socket.gethostname(), affinity=sorted(os.sched_getaffinity(0)), orbit_threads=b.THREADS,
                 blas_threads=1, init_s=time.perf_counter()-init)
    b.write_json(out/'setup.json', setup)
    fits, results = {}, {}
    for name, point in points.items():
        fits[name], info = b.control(mod, point)
        b.write_json(out/f'{name}_control.json', info)
    for name, order in zip(POINTS, ('AB', 'BA')):
        results[name] = b.pair(name, order, points[name], (mod, ds, target, g), fits[name], out)
    difference = {}
    for label in ('frozen_ring', 'joint26'):
        vals = [v['rows']['A']['frozen']['ring_velocity_score'] if label == 'frozen_ring'
                else v['rows']['A']['penalty'] for v in results.values()]
        difference[label] = vals[1]-vals[0]
    b.write_json(out/'comparison.json', dict(status='ok', results=results, nearsph_minus_compact=difference))
    print('nearsph - compact:', difference, flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1, user_api='blas'):
        main()
