"""Extend a fixed inventory of local A25 parents; checkpoint projection and joint fit separately."""
import argparse
import fcntl
import hashlib
import json
import os
import shutil
import sqlite3
from collections import defaultdict
from contextlib import closing, contextmanager, nullcontext
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

import run_stepped26_benchmark as b
import run_stepped26_ser0 as b0


# ser1: nominal R_e = 20.1' (current harness); ser0: superseded 16.4' libraries (archived harness, diagnostic).
PROFILES = dict(
    ser1=SimpleNamespace(tag='stepped26_ser1_i90_A25q_T200_joint', bench=b, implicit_alpha=False,
                         glob='orblib_i90.0_d0_nb109_ser1_l24n184_geom2fa1b430_*.npz',
                         sersic=lambda mod: mod.SERSIC_RE_ARCMIN),
    ser0=SimpleNamespace(tag='stepped26_ser0_i90_A25q_T200_joint', bench=b0, implicit_alpha=True,
                         glob='orblib_i90.0_d0_nb109_ser0_l24n184_geom2fa1b430_*.npz', sersic=lambda mod: None))
TAG, PARENT_GLOB = PROFILES['ser1'].tag, PROFILES['ser1'].glob
PARAMS = ('Q', 'gh', 'rh', 'rho0', 'alpha')
GIB = 1024**3
FLOOR = 20 * GIB
DELTA_BUDGET = 21 * 1024**2


def encode(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(',', ':'))


def digest(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def stamp(path):
    s = path.stat()
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)


def inventory(root, mod, expected_count, prof=None):
    prof = prof or PROFILES['ser1']
    groups = defaultdict(list)
    for path in sorted(root.rglob(prof.glob)):
        groups[path.name].append(path)
    b.require(len(groups) == expected_count, f'found {len(groups)} parent keys, expected {expected_count}')
    points = {}
    for name, paths in groups.items():
        stamps = {str(p): stamp(p) for p in paths}
        if len(paths) > 1:
            b.require(len({b.file_digest(p) for p in paths}) == 1, f'{name}: conflicting parent copies')
        path = paths[0]
        meta = b.storage.metadata(path, deep=False)
        b.require(prof.implicit_alpha or 'alpha' in meta, f'{path}: no explicit alpha')
        params, implicit, key = b0.library_params(meta, mod)
        expected = b0.expected_metadata(mod, params, implicit, prof.sersic(mod))
        b.require('beta' not in meta and key == name and
                  b.storage.compatible_metadata(meta, expected), f'{path}: wrong physics key/metadata')
        b.require(b.gc.library_shapes(path) == dict(matrix_dens=(mod.numOrbits, len(mod.datasets[0].target)),
                  matrix_kinem=(mod.numOrbits, 25*mod.datasets[1].num_bsplines)), f'{path}: wrong matrices')
        points[name] = dict(path=path, params=params, stamps=stamps, alpha_implicit=implicit)
    return points


def prepare(artifacts, prof=None):
    prof = prof or PROFILES['ser1']
    bench = prof.bench
    setup = json.loads((artifacts/'setup.json').read_text())
    report = json.loads((artifacts/'comparison.json').read_text())
    mod, full = bench.load_mod(False), bench.load_mod(True)
    b.require(b.file_digest(bench.__file__) == setup['script_sha256'] and
              (bench is b or b.file_digest(b.__file__) == setup['base_script_sha256']) and
              b.file_digest(mod.__file__) == setup['harness_sha256'], 'benchmark/harness version changed')
    g = b.geometry(mod, full)
    ds, target = b.updated_dataset(mod, full, g)
    sources = full.xy_a2vleP_P21['src']
    b.require(report['status'] == 'ok' and set(report['results']) == set(bench.POINTS)
              and (mod.GEOM_HASH, g.digest, ds.kernel_hash) ==
              (setup['parent_geom'], setup['geometry'], setup['kernel_hash'])
              and [sources[idx].tolist() for idx in g.members] == setup['members']
              and np.array_equal(ds.ghm_val, setup['gh_observed'])
              and np.array_equal(ds.ghm_err, setup['gh_error']), 'benchmark setup/observations differ')
    refs = {}
    for label in bench.POINTS:
        source = Path(setup['sources'][label])
        result = report['results'][label]
        a, other = (result['rows'][k] for k in 'AB')
        b.require(all(v == 0 for v in result['max_abs_matrix_differences'].values()) and
                  all(a[k] == other[k] for k in ('upsilon', 'penalty', 'weights_digest')),
                  f'{label}: benchmark paths disagree')
        side = result['sidecar']
        path = artifacts/side['file']
        b.require(path.parent == artifacts and b.file_digest(path) == side['sha256'],
                  f'{label}: missing or changed control delta')
        refs[source.name] = dict(path=path, sha256=side['sha256'], fit=a, source=source)
    # Bind the science inputs, solver implementation and benchmark references across resumes.
    scheme = digest([prof.tag, g.digest, ds.kernel_hash, b.array_digest(ds.cons_val, ds.cons_err),
                     b.SUBSEED, setup['harness_sha256'], setup['script_sha256'],
                     *([] if bench is b else [setup['base_script_sha256']]),
                     b.file_digest(b.mc.__file__), b.file_digest(artifacts/'comparison.json')])
    return SimpleNamespace(mod=mod, ds=ds, target=target, g=g, scheme=scheme, refs=refs, tag=prof.tag)


def inputs(point, ctx):
    path = point['path']
    b.require(all(stamp(Path(p)) == s for p, s in point['stamps'].items()), f'{path}: parent changed')
    parent_sha = b.file_digest(path)
    with np.load(path, allow_pickle=False) as z:
        ic, times = z['ic'], z['inttime']
    n = ctx.mod.numOrbits
    b.require(ic.shape == (n, 6) and times.shape == (n,) and np.isfinite(ic).all() and
              np.isfinite(times).all() and (times > 0).all(), f'{path}: invalid orbit inputs')
    return ic, times, b.binding(point, parent_sha, ic, times, ctx.mod, ctx.g)


def ic_gate(point, ctx, ic, times, clocks):
    """Resample the parent's ICs at seed 42 in the rebuilt potential (no integration); stop on any bit."""
    mod = ctx.mod
    name = point['path'].name
    with b.timed(clocks, 'ic_gate_s'):
        mod.agama.setRandomSeed(b.SEED)
        pot = b.potential(mod, point['params'])
        sample = np.vstack(mod.densityStars.sample(mod.numOrbits, potential=pot)[0])
        b.compare_arrays(sample, ic, f'{name}: IC gate rows')
        b.compare_arrays(pot.Tcirc(sample)*b.TCIRC, times, f'{name}: IC gate durations')
    print(f"{name}: IC gate ok ({clocks['ic_gate_s']:.1f} s)", flush=True)
    return pot


def project(point, ctx, ic, times, clocks, pot):
    mod = ctx.mod
    with mod.agama.setNumThreads(b.THREADS), b.timed(clocks, 'orbit_s'):
        raw = mod.agama.orbit(potential=pot, ic=ic, time=times, Omega=0., targets=[ctx.target])
    if isinstance(raw, (list, tuple)):
        raw, = raw
    return mod.fold_losvd(raw, 1, ctx.g.signs)


def joint(point, ctx, ring, clocks):
    with b.timed(clocks, 'read_assemble_s'):
        den, inner = b.mc.load_matrices(point['path'])
        kin = np.concatenate((inner, ring), axis=1)
        del inner
    ctx.ds.response.cached = (None, None)
    try:
        fit = b.checked_fit(ctx.mod, [den, kin], [ctx.mod.datasets[0], ctx.ds], clocks)
        terms = b.observables(ctx.ds, kin, fit['weights'], fit['upsilon'])
        b.require(0 < fit['probes'] < 50 and np.isclose(terms['kinematic'], fit['penalty'],
                  atol=1e-8, rtol=1e-12), 'Upsilon search limit or joint objective mismatch')
        return dict(upsilon=fit['upsilon'], penalty=fit['penalty'], probes=fit['probes'],
                    weights_digest=b.array_digest(fit['weights']), components=terms['by_group'])
    finally:
        ctx.ds.response.cached = (None, None)


def side_path(out, name, refs):
    if name in refs:
        return refs[name]['path']
    return out/('ringdelta_' + name.removeprefix('orblib_'))


def reserve(path, missing):
    free = shutil.disk_usage(path).free
    needed = FLOOR + (missing+1)*DELTA_BUDGET
    b.require(free >= needed, f'{path}: {free/GIB:.2f} GiB free, need {needed/GIB:.2f} incl. reserve')
    return free


@contextmanager
def lock_dir(out):
    fd = os.open(out, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def history(db, manifest, create):
    if create:
        with db:
            db.execute('BEGIN IMMEDIATE')
            db.execute('CREATE TABLE manifest (contents TEXT NOT NULL)')
            db.execute('CREATE TABLE history (parent TEXT PRIMARY KEY, data TEXT NOT NULL, sha256 TEXT NOT NULL)')
            # Plain columns for analysis; the canonical row also contains timings, paths and checksums.
            cols = ('incl', *PARAMS, 'alpha_implicit', 'upsilon', 'penalty', 'timestamp', 'parent_sha256',
                    'delta_sha256', 'scheme')
            db.execute('CREATE VIEW fits AS SELECT parent,' + ','.join(
                f"json_extract(data, '$.{k}') AS {k}" for k in cols) + ' FROM history')
            db.execute('INSERT INTO manifest VALUES (?)', (encode(manifest),))
    b.require(db.execute('SELECT contents FROM manifest').fetchall() == [(encode(manifest),)],
              'scheme or inventory differs from existing history')
    records = {}
    for name, data, checksum in db.execute('SELECT parent,data,sha256 FROM history'):
        row = json.loads(data)
        b.require(row['parent'] == name and digest(row) == checksum, f'{name}: invalid historical row')
        records[name] = row
    return records


def check_control(result, ref):
    expected = ref['fit']
    b.require(abs(result['penalty']-expected['penalty']) <= 1e-8 and
              abs(result['upsilon']-expected['upsilon']) <= 1e-10, 'joint benchmark control failed')


def process(point, ctx, path, prior, db, dry=False):
    name = point['path'].name
    ref = ctx.refs.get(name)
    clocks = {}
    with b.timed(clocks, 'parent_checks_s'):
        ic, times, tag = inputs(point, ctx)
    exists = path.is_file()
    b.require(exists or (ref is None and prior is None), f'{name}: referenced delta missing')
    # Every parent still to be fitted is gated; a dry-run stops there for parents without a delta.
    pot = ic_gate(point, ctx, ic, times, clocks) if prior is None else None
    if not exists:
        if dry:
            return False
        reserve(path.parent, 1)
        ring = project(point, ctx, ic, times, clocks, pot)
        clocks.update(b.save_delta(path, ring, tag))
    ring = b.read_delta(path, tag)
    checksum = b.file_digest(path)
    if ref:
        b.require(checksum == ref['sha256'], 'changed benchmark delta')
    ids = dict(tag=ctx.tag, parent=name, parent_sha256=tag['parent_sha256'], scheme=ctx.scheme,
               geometry=tag['geometry_digest'], delta=str(path), delta_sha256=checksum,
               ic_time_digest=tag['ic_time_digest'], incl=ctx.mod.incl, **point['params'])
    if prior is not None:
        b.require(all(prior[k] == v for k, v in ids.items()), f'{name}: history does not match validated delta')
        if ref:
            check_control(prior, ref)
    if dry or (prior is not None and not ref):
        return False
    # Replay the two existing deltas at every apply, before allowing any new integration.
    result = joint(point, ctx, ring, clocks)
    if ref:
        check_control(result, ref)
    if prior is not None:
        return False
    b.require(stamp(point['path']) == point['stamps'][str(point['path'])], f'{name}: parent changed during fit')
    row = dict(**ids, alpha_implicit=point['alpha_implicit'], **result, delta_bytes=path.stat().st_size, times=clocks,
               sources=list(point['stamps']), timestamp=datetime.now(timezone.utc).isoformat())
    checksum = digest(row)
    with db:
        db.execute('INSERT INTO history VALUES (?,?,?)', (name, encode(row), checksum))
    stored, = db.execute('SELECT data FROM history WHERE parent=?', (name,)).fetchone()
    b.require(digest(json.loads(stored)) == checksum, 'history row readback failed')
    print(f"{name}: penalty={row['penalty']:.8f} upsilon={row['upsilon']:.8f}", flush=True)
    return True


def old_reference(spec):
    """FILE:ID of a search_state.json record or a report_dscmp.json control point (25-aperture fit)."""
    path, _, key = spec.rpartition(':')
    data = json.loads(Path(path).read_text())
    if 'evaluations' in data:
        rec, = [r for r in data['evaluations'] if r['id'] == int(key)]
        b.require(rec['status'] == 'ok' and rec['seed'] == b.SEED, f'{spec}: not a seed-42 success')
        return rec['library']['name'], rec['params'], dict(penalty=rec['penalty'], upsilon=rec['upsilon'])
    ctl, entry = data['control'], data['points'][key]
    b.require(data['status'] == 'ok' and ctl['ic_seed'] == b.SEED and ctl['int_time'] == b.TCIRC and
              entry['runs'][f'T{b.TCIRC}_s{b.SEED}']['control'] == 'ok', f'{spec}: not a seed-42 control')
    return Path(entry['runs'][f'T{b.TCIRC}_s{b.SEED}']['ic']['ic_library']).name, entry['params'], ctl['points'][key]


def old_controls(specs, points, mod):
    for spec in specs:
        name, params, ref = old_reference(spec)
        b.require(name in points and points[name]['params'] == params, f'{spec}: parent not in inventory')
        fit, _ = b.control(mod, dict(path=points[name]['path'], ref=ref, source=spec))
        print(f"OLD-CONTROL {name}: penalty={fit['penalty']!r} upsilon={fit['upsilon']!r} ok", flush=True)


def run(args):
    prof = PROFILES[args.scheme]
    out, root, artifacts = (p.resolve() for p in (args.output, args.parents, args.artifacts))
    b.require(out.parent.is_dir() and not any(out.is_relative_to(p) or p.is_relative_to(out)
              for p in (root, artifacts)), 'output must be separate from parents/benchmark')
    db_path = out/(prof.tag + '.sqlite')
    if args.apply:
        b.require(len(os.sched_getaffinity(0)) == b.THREADS, 'use the 8-CPU launcher')
        b.require((out.is_dir() if args.resume else not out.exists()), 'use --resume only for an existing store')
        b.require(args.resume or args.limit == 1, 'first apply requires --limit 1')
    ctx = prepare(artifacts, prof)
    points = inventory(root, ctx.mod, args.expected_parents, prof)
    for key, ref in ctx.refs.items():
        b.require(key in points and str(ref['source']) in points[key]['stamps'], 'benchmark parent missing')
    old_controls(args.old_control, points, ctx.mod)
    manifest = dict(tag=prof.tag, scheme=ctx.scheme, inventory={n: p['stamps'] for n, p in points.items()})
    if args.apply and not args.resume:
        reserve(out.parent, len(points)-len(ctx.refs))
        out.mkdir(mode=0o700)
    with lock_dir(out) if args.apply else nullcontext():
        exists = db_path.exists()
        extra = set(out.glob('ringdelta_*.npz')) - {side_path(out, n, ctx.refs) for n in points}
        b.require(not extra, 'unexpected local delta outside inventory')
        if out.exists() and not exists:
            b.require(not any(out.iterdir()), 'nonempty output store without history')
        conn = (sqlite3.connect(db_path) if args.apply else
                sqlite3.connect(db_path.as_uri()+'?mode=ro', uri=True) if exists else None)
        with closing(conn) if conn is not None else nullcontext():
            initialize = not exists
            if exists and args.apply and not conn.execute('SELECT 1 FROM sqlite_master LIMIT 1').fetchone():
                b.require(not list(out.glob('ringdelta_*.npz')), 'uninitialized history with published deltas')
                initialize = True  # interrupted before the initial schema transaction committed
            rows = history(conn, manifest, initialize) if conn is not None else {}
            b.require(rows.keys() <= points.keys(), 'history contains unknown parents')
            missing = sum(not side_path(out, n, ctx.refs).is_file() for n in points)
            free = reserve(out.parent, missing)
            print(f'PREFLIGHT paths={sum(len(p["stamps"]) for p in points.values())} parents={len(points)} '
                  f'controls={len(ctx.refs)} missing_deltas={missing} joint_rows={len(rows)} '
                  f'free_GiB={free/GIB:.2f} history={db_path}', flush=True)
            added = 0
            for n in [*ctx.refs, *sorted(points.keys()-ctx.refs.keys())]:
                side = side_path(out, n, ctx.refs)
                if not args.dry_run:
                    reserve(out, 0)
                    print(f'[{len(rows)+added}/{len(points)}] {"control" if n in ctx.refs else "parent"} {n}',
                          flush=True)
                published = process(points[n], ctx, side, rows.get(n), conn, args.dry_run)
                if published:
                    added += 1
                    if n not in ctx.refs and args.limit is not None:
                        args.limit -= 1
                        if not args.limit:
                            break
            print(f'{"DRY-RUN" if args.dry_run else "DONE"}: {len(rows)+added}/{len(points)} joint rows; '
                  f'{added} newly committed', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--dry-run', action='store_true')
    mode.add_argument('--apply', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--limit', type=int, help='new non-control fits this invocation')
    parser.add_argument('--parents', type=Path, required=True)
    parser.add_argument('--artifacts', type=Path, required=True, help='successful paired benchmark artifacts')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--expected-parents', type=int, required=True)
    parser.add_argument('--scheme', choices=sorted(PROFILES), default='ser1',
                        help="ser1: R_e 20.1' (default); ser0: superseded 16.4' libraries, archived harness")
    parser.add_argument('--old-control', action='append', default=[], metavar='FILE:ID',
                        help='dry-run: replay an old 25-aperture fit exactly (search_state.json:id or '
                             'report_dscmp.json:point)')
    args = parser.parse_args()
    if (args.limit is not None and args.limit < 1) or (args.dry_run and (args.resume or args.limit is not None)):
        parser.error('--limit must be positive; --resume and --limit are apply options')
    if args.apply and args.old_control:
        parser.error('--old-control is a dry-run option')
    with threadpool_limits(limits=1, user_api='blas'):
        run(args)


if __name__ == '__main__':
    main()
