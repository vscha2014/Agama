"""Paired star-level velocity-error pilot on fixed ser0 models, existing orbit matrices only.

Catalogue r=0 replays the joint 26-aperture fits (penalty, Upsilon) of the ring-only history.
Catalogues r>=1 add err_v*N(0,1) to every source star (one deviate per star, the same catalogue
for every model), rebuild all GH constraints and refit Upsilon and the orbit weights.
No orbit integration, IC sampling or halo search; parents, deltas and histories are read only.
"""
import argparse
import json
import os
import socket
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

import run_ringonly_local as rl

b, b0 = rl.b, rl.b0
SCHEMA = 'velnoise-ser0-v1'
TOL_P, TOL_U, TIE = 1e-8, 1e-10, 1e-8


def parse_models(spec):
    models = dict(item.split('=', 1) for item in spec.split(','))
    b.require(len(models) == len(spec.split(',')) and all(len(k) == 10 for k in models.values())
              and len(set(models.values())) == len(models), 'models: ROLE=key10,... with unique roles/keys')
    return models


def history_rows(path, models):
    with sqlite3.connect(Path(path).resolve().as_uri()+'?mode=ro', uri=True) as db:
        rows = [json.loads(d) for (d,) in db.execute('SELECT data FROM history')]
    found = {}
    for role, key in models.items():
        match = [row for row in rows if row['parent'].endswith(f'_{key}.npz')]
        b.require(len(match) == 1, f'{role}: {len(match)} history rows for key {key}')
        found[role] = match[0]
    return found


def load_model(row, ctx):
    point = dict(path=Path(row['sources'][0]), params={k: row[k] for k in rl.PARAMS},
                 stamps={s: rl.stamp(Path(s)) for s in row['sources']}, alpha_implicit=row['alpha_implicit'])
    b.require(row['scheme'] == ctx.scheme and row['geometry'] == ctx.g.digest and row['tag'] == ctx.tag,
              f"{row['parent']}: history row from another scoring scheme")
    ic, times, binding = rl.inputs(point, ctx)
    delta = Path(row['delta'])
    b.require(binding['parent_sha256'] == row['parent_sha256'] and b.array_digest(ic, times) ==
              row['ic_time_digest'] and b.file_digest(delta) == row['delta_sha256'],
              f"{row['parent']}: parent or ring delta differs from the history")
    ring = b.read_delta(delta, binding)
    den, inner = b.mc.load_matrices(point['path'])
    kin = np.concatenate((inner, ring), axis=1)
    return [den, kin]


def catalogue(full, r, seed):
    """Measured velocities (r=0) or one deviate per source star in P21 row order (r>=1)."""
    stars = full.xy_a2vleP_P21.copy()
    if r:
        z = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, r]))).standard_normal(len(full.P21))
        stars['vl'] = stars['vl'] + stars['err_v']*z[stars['src']]
    return SimpleNamespace(**{**vars(full), 'xy_a2vleP_P21': stars}), b.array_digest(stars['vl'])


def observations(mod, full, g):
    """Historical order: 25 cut-sample apertures, then the updated terminal aperture and the ring."""
    n = len(mod.xy_a2vleP_P21)
    v, e = b.observe(mod, full, np.arange(n), mod.target, mod.sectAPP, mod.FOLD_V_SIGNS)
    inner = b.mc.with_constraints(mod.datasets[1], v, e)
    ds, _ = b.updated_dataset(SimpleNamespace(**{**vars(mod), 'datasets': [mod.datasets[0], inner]}), full, g)
    return inner, ds


def check_unperturbed(mod, inner, ds, ref):
    old = mod.datasets[1]
    b.require(np.array_equal(inner.ghm_val, old.ghm_val) and np.array_equal(inner.ghm_err, old.ghm_err)
              and np.array_equal(ds.ghm_val, ref.ghm_val) and np.array_equal(ds.ghm_err, ref.ghm_err),
              'r=0 GH constraints differ from the history scheme')
    diff = {k: float(np.max(np.abs(getattr(ds, k)-getattr(ref, k)))) for k in ('ghbasis', 'cons_val', 'cons_err')}
    b.require(all(v <= 1e-12*max(1., float(np.max(np.abs(getattr(ref, k))))) for k, v in diff.items()),
              f'r=0 constraint vectors differ: {diff}')
    return diff


def fit(mod, mats, ds):
    clocks = {}
    ds.response.cached = (None, None)
    try:
        res = b.checked_fit(mod, mats, [mod.datasets[0], ds], clocks)
        terms = b.observables(ds, mats[1], res['weights'], res['upsilon'])
    finally:
        ds.response.cached = (None, None)
    b.require(0 < res['probes'] < 50 and np.isclose(terms['kinematic'], res['penalty'], atol=1e-8, rtol=1e-12),
              'Upsilon search limit or joint objective mismatch')
    return dict(penalty=res['penalty'], upsilon=res['upsilon'], probes=res['probes'],
                weights_digest=b.array_digest(res['weights']), components=terms['by_group'], fit_s=clocks['fit_s'])


def check_control(row, ref):
    b.require(abs(row['penalty']-ref['penalty']) <= TOL_P and abs(row['upsilon']-ref['upsilon']) <= TOL_U,
              f"control {row['role']}: P {row['penalty']!r} U {row['upsilon']!r} vs "
              f"{ref['penalty']!r} {ref['upsilon']!r}")


def gh_shift(ds, ref):
    """Mean squared GH shift in units of the unperturbed errors (about 1 for one measurement draw)."""
    return float(np.mean(((ds.ghm_val-ref.ghm_val)/ref.ghm_err)**2))


def quantiles(values):
    q16, q50, q84 = np.percentile(values, [16, 50, 84])
    return dict(n=len(values), median=float(q50), q16=float(q16), q84=float(q84),
                min=float(min(values)), max=float(max(values)))


def summarize(manifest, rows):
    roles, compact = list(manifest['models']), manifest['compact']
    ref, others = compact[0], [k for k in manifest['models'] if k not in compact]
    cat = sorted({row['r'] for row in rows if row['r'] > 0})
    table = {(row['r'], row['role']): row for row in rows}
    b.require(cat == list(range(1, manifest['catalogues']+1)) and
              all((r, k) in table for r in [0, *cat] for k in roles), 'incomplete catalogue blocks')
    P = {k: np.array([table[r, k]['penalty'] for r in cat]) for k in roles}
    U = {k: np.array([table[r, k]['upsilon'] for r in cat]) for k in roles}
    out = dict(catalogues=len(cat), reference=ref, compact=compact, contrasts={}, models={})
    for k in others:
        d = P[k]-P[ref]
        out['contrasts'][f'{k}-{ref}'] = dict(unperturbed=table[0, k]['penalty']-table[0, ref]['penalty'],
                                              negative=int((d < -TIE).sum()), ties=int((np.abs(d) <= TIE).sum()),
                                              **quantiles(d.tolist()))
    best_c = np.min([P[k] for k in compact], axis=0)
    lead = [compact[i] for i in np.argmin([P[k] for k in compact], axis=0)]
    best = [roles[i] for i in np.argmin([P[k] for k in roles], axis=0)]
    out['compact_leader'] = {k: lead.count(k) for k in compact}
    out['beats_all_compact'] = {k: int((P[k] < best_c-TIE).sum()) for k in others}
    out['best_of_all'] = {k: best.count(k) for k in roles}
    for k in roles:
        out['models'][k] = dict(key=manifest['models'][k]['key'], Q=manifest['models'][k]['params']['Q'],
                                penalty=quantiles(P[k].tolist()),
                                upsilon_shift=quantiles((U[k]-table[0, k]['upsilon']).tolist()))
    return out


def summary_text(s):
    lines = [f"Paired velocity-error pilot: {s['catalogues']} catalogues, reference {s['reference']}"]
    for k, c in s['contrasts'].items():
        lines.append(f"{k}: unperturbed {c['unperturbed']:+.4f}; median {c['median']:+.4f} "
                     f"[q16 {c['q16']:+.4f}, q84 {c['q84']:+.4f}]; min {c['min']:+.4f}; "
                     f"sign changes {c['negative']}/{c['n']}, ties {c['ties']}")
    lines.append(f"compact leader counts: {s['compact_leader']}")
    lines.append(f"beats all compact: {s['beats_all_compact']}; best of all: {s['best_of_all']}")
    for k, m in s['models'].items():
        lines.append(f"{k} ({m['key']}, Q={m['Q']:.4f}): P median {m['penalty']['median']:.4f} "
                     f"[{m['penalty']['q16']:.4f}, {m['penalty']['q84']:.4f}]; Ups-Ups0 median "
                     f"{m['upsilon_shift']['median']:+.5f} [{m['upsilon_shift']['q16']:+.5f}, "
                     f"{m['upsilon_shift']['q84']:+.5f}]")
    return '\n'.join(lines) + '\n'


def read_rows(path, manifest):
    rows, seen = [], set()
    if path.exists():
        for line in path.read_text().splitlines():
            row = json.loads(line)
            key = (row['r'], row['role'])
            b.require(key not in seen and row['role'] in manifest['models'] and
                      0 <= row['r'] <= manifest['catalogues'], f'duplicate or unknown fit row {key}')
            seen.add(key)
            rows.append(row)
    return rows


def append(path, row):
    with path.open('a') as f:
        f.write(json.dumps(row, sort_keys=True, allow_nan=False) + '\n')
        f.flush()
        os.fsync(f.fileno())


def run(args):
    models = parse_models(args.models)
    compact = args.compact.split(',')
    b.require(compact and set(compact) < set(models), '--compact: a proper subset of the model roles')
    hist = history_rows(args.history, models)
    ctx = rl.prepare(args.artifacts.resolve(), rl.PROFILES['ser0'])
    full = b0.load_mod(True)
    manifest = dict(schema=SCHEMA, script_sha256=b.file_digest(__file__), driver_sha256=b.file_digest(rl.__file__),
                    harness_sha256=b.file_digest(ctx.mod.__file__), scheme=ctx.scheme, seed=args.seed,
                    catalogues=args.catalogues, compact=compact, history=str(args.history.resolve()),
                    subsample_seed=b.SUBSEED, tolerances=dict(penalty=TOL_P, upsilon=TOL_U, tie=TIE),
                    models={k: dict(key=models[k], parent=row['parent'], parent_sha256=row['parent_sha256'],
                                    delta_sha256=row['delta_sha256'], params={p: row[p] for p in rl.PARAMS},
                                    penalty=row['penalty'], upsilon=row['upsilon']) for k, row in hist.items()})
    out = args.output
    if not args.dry_run:
        b.require(len(os.sched_getaffinity(0)) == b.THREADS, 'use the 8-CPU launcher')
        if out.exists():
            b.require(json.loads((out/'manifest.json').read_text()) == manifest, 'manifest differs: new --output')
        else:
            out.mkdir(mode=0o700)
            b.write_json(out/'manifest.json', manifest)
    rows = read_rows(out/'fits.jsonl', manifest) if out.exists() else []
    done = {(row['r'], row['role']): row for row in rows}
    print(f"PREFLIGHT models={list(models)} compact={compact} catalogues={args.catalogues} "
          f"done_fits={len(done)} output={out}", flush=True)
    mats = {}
    for k in models:
        mats[k] = load_model(hist[k], ctx)
        print(f'{k}: parent {models[k]} and ring delta verified', flush=True)
    for r in range(args.catalogues+1):
        cat, vl_digest = catalogue(full, r, args.seed)
        inner, ds = observations(ctx.mod, cat, ctx.g)
        info = dict(r=r, vl_sha256=vl_digest, gh_sha256=b.array_digest(ds.ghm_val, ds.ghm_err),
                    gh_shift=gh_shift(ds, ctx.ds))
        if r == 0:
            info['constraint_max_abs_diff'] = check_unperturbed(ctx.mod, inner, ds, ctx.ds)
        print(f"catalogue {r}: GH shift {info['gh_shift']:.3f} (mean squared, unperturbed errors)", flush=True)
        if args.dry_run:
            continue
        for k in models:
            prior = done.get((r, k))
            if prior is not None:
                b.require(prior['vl_sha256'] == vl_digest and prior['gh_sha256'] == info['gh_sha256'],
                          f'catalogue {r} {k}: stored row from other observations')
                if r == 0:
                    check_control(prior, hist[k])
                continue
            row = dict(info, role=k, key=models[k], **fit(ctx.mod, mats[k], ds),
                       host=socket.gethostname(), timestamp=datetime.now(timezone.utc).isoformat())
            if r == 0:
                row['weights_identical'] = row['weights_digest'] == hist[k]['weights_digest']
                check_control(row, hist[k])
            append(out/'fits.jsonl', row)
            done[r, k] = row
            print(f"r={r} {k}: penalty={row['penalty']:.8f} upsilon={row['upsilon']:.8f} probes={row['probes']}",
                  flush=True)
        if r == 0:
            print('CONTROL ok: unperturbed penalties and Upsilon reproduced', flush=True)
    if args.dry_run:
        print('DRY-RUN ok: no fits', flush=True)
        return
    summary = summarize(manifest, list(done.values()))
    (out/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    text = summary_text(summary)
    (out/'summary.txt').write_text(text)
    print(text + 'DONE', flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--history', type=Path, required=True, help='ser0 ring-only SQLite history')
    parser.add_argument('--artifacts', type=Path, required=True, help='ser0 stepped-26 benchmark artifacts')
    parser.add_argument('--models', required=True, help='ROLE=key10,... (first compact role is the reference)')
    parser.add_argument('--compact', required=True, help='compact roles, e.g. C1,C2,C3')
    parser.add_argument('--catalogues', type=int, default=20)
    parser.add_argument('--seed', type=int, default=20261206)
    parser.add_argument('--output', type=Path, required=True, help='new directory, or an existing one to resume')
    parser.add_argument('--dry-run', action='store_true', help='verify inputs and build all catalogues; no fits')
    args = parser.parse_args(argv)
    if args.catalogues < 1:
        parser.error('--catalogues must be positive')
    with threadpool_limits(limits=1, user_api='blas'):
        run(args)


if __name__ == '__main__':
    main()
