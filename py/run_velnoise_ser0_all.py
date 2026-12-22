"""All ser0 ring-only parents on the paired velocity-error catalogues of run_velnoise_ser0.py.

Model-major: the 21 catalogues (r=0 measured, r=1..N one deviate per source star) are built once;
each model's density/inner matrices and ring delta are read once and fitted on every catalogue.
r=0 must reproduce the model's ring-only history row (else stop). A failed perturbed fit is
recorded (status 'failed') and the run continues. No orbit integration; inputs are read only.
"""
import argparse
import json
import os
import socket
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

import run_velnoise_ser0 as v

rl, b, b0 = v.rl, v.b, v.b0
SCHEMA = 'velnoise-ser0-all-v1'
COMPACT_Q = 0.375   # between the compact search (Q <= 0.35) and the first slice (Q = 0.40)
FIELDS = ('Q', 'gh', 'rh', 'rho0', 'alpha')


def all_rows(history):
    import sqlite3
    with sqlite3.connect(Path(history).resolve().as_uri()+'?mode=ro', uri=True) as db:
        rows = [json.loads(d) for (d,) in db.execute('SELECT data FROM history')]
    # Best historical joint score first: the interesting models finish early.
    return {row['parent'][-14:-4]: row for row in sorted(rows, key=lambda r: (r['penalty'], r['parent']))}


def origin(row):
    name = row['sources'][0].split('/orblib_ghcheck/')[-1].rsplit('/', 1)[0]
    for prefix, label in (('localsearch_compact', 'compact'), ('localsearch_nearsph', 'nearsph'),
                          ('mockcal2', 'mock')):
        if name.startswith(prefix):
            return label
    return name.rsplit('/', 1)[-1]


def verify(row, ctx):
    point = dict(path=Path(row['sources'][0]), params={k: row[k] for k in rl.PARAMS},
                 stamps={s: rl.stamp(Path(s)) for s in row['sources']}, alpha_implicit=row['alpha_implicit'])
    b.require(row['scheme'] == ctx.scheme and row['geometry'] == ctx.g.digest and row['tag'] == ctx.tag,
              f"{row['parent']}: history row from another scoring scheme")
    ic, times, binding = rl.inputs(point, ctx)
    delta = Path(row['delta'])
    b.require(binding['parent_sha256'] == row['parent_sha256'] and b.array_digest(ic, times) ==
              row['ic_time_digest'] and b.file_digest(delta) == row['delta_sha256'],
              f"{row['parent']}: parent or ring delta differs from the history")
    return point, b.read_delta(delta, binding)


def quantiles(values):
    return v.quantiles(list(values)) if len(values) else None


def spearman(x, y):
    if len(x) < 3:
        return None
    rx, ry = (np.argsort(np.argsort(a)) for a in (x, y))
    return float(np.corrcoef(rx, ry)[0, 1])


def summarize(manifest, rows):
    n = manifest['catalogues']
    table = {(row['r'], row['key']): row for row in rows}
    keys = [k for k in manifest['models'] if all((r, k) in table for r in range(n+1))]
    failed = sorted({k for (r, k), row in table.items() if row.get('status') == 'failed'})
    ok = [k for k in keys if k not in failed]
    b.require(ok, 'no complete model yet')
    meta = manifest['models']
    P = np.array([[table[r, k]['penalty'] for k in ok] for r in range(n+1)])
    U = np.array([[table[r, k]['upsilon'] for k in ok] for r in range(n+1)])
    compact = np.array([meta[k]['params']['Q'] < COMPACT_Q for k in ok])
    groups = sorted({meta[k]['origin'] for k in ok})
    out = dict(models_complete=len(ok), models_total=len(meta), failed_models=failed, catalogues=n,
               compact_rule=f'Q < {COMPACT_Q}', per_catalogue=[], best_counts={}, best_group_counts={},
               contrasts={}, best_parameters={})
    best0 = ok[int(np.argmin(P[0]))]
    out['r0_best'] = best0
    for r in range(n+1):
        i = int(np.argmin(P[r]))
        k = ok[i]
        rank0 = int((P[r] < P[r][ok.index(best0)]).sum()) + 1
        out['per_catalogue'].append(dict(r=r, best=k, origin=meta[k]['origin'], penalty=float(P[r, i]),
                                         upsilon=float(U[r, i]), rank_of_r0_best=rank0,
                                         spearman_vs_r0=spearman(P[0], P[r]), **meta[k]['params']))
    cats = out['per_catalogue'][1:]
    for c in cats:
        out['best_counts'][c['best']] = out['best_counts'].get(c['best'], 0) + 1
        out['best_group_counts'][c['origin']] = out['best_group_counts'].get(c['origin'], 0) + 1
    if compact.any() and (~compact).any():
        best_c = P[:, compact].min(axis=1)
        for name, sel in [('noncompact', ~compact)] + [(g, np.array([meta[k]['origin'] == g for k in ok]) & ~compact)
                                                       for g in groups]:
            if sel.any():
                d = P[:, sel].min(axis=1) - best_c
                out['contrasts'][f'{name}-compact'] = dict(unperturbed=float(d[0]), negative=int((d[1:] < -v.TIE).sum()),
                                                           **quantiles(d[1:]))
    for f in (*FIELDS, 'upsilon', 'penalty'):
        vals = [c[f] for c in cats]
        out['best_parameters'][f] = dict(r0=out['per_catalogue'][0][f], **quantiles(vals))
    out['best_parameters']['rho0*upsilon'] = dict(
        r0=out['per_catalogue'][0]['rho0']*out['per_catalogue'][0]['upsilon'],
        **quantiles([c['rho0']*c['upsilon'] for c in cats]))
    out['spearman_vs_r0'] = quantiles([c['spearman_vs_r0'] for c in cats if c['spearman_vs_r0'] is not None])
    out['rank_of_r0_best'] = quantiles([c['rank_of_r0_best'] for c in cats])
    return out


def summary_text(s):
    lines = [f"Velocity-error catalogues on all ser0 parents: {s['models_complete']}/{s['models_total']} models "
             f"complete, {s['catalogues']} catalogues, failed models {len(s['failed_models'])}",
             f"r=0 best {s['r0_best']}; compact = {s['compact_rule']}",
             ' r  best        origin     Q      gh     rh     rho0    alpha  Ups     P        rank(r0 best) rho_S']
    for c in s['per_catalogue']:
        lines.append(f"{c['r']:2d}  {c['best']}  {c['origin']:9s} {c['Q']:.3f}  {c['gh']:.3f}  {c['rh']:5.2f}  "
                     f"{c['rho0']:6.1f}  {c['alpha']:.3f}  {c['upsilon']:.4f}  {c['penalty']:8.4f}  "
                     f"{c['rank_of_r0_best']:4d}  " + ('-' if c['spearman_vs_r0'] is None else f"{c['spearman_vs_r0']:.3f}"))
    lines.append(f"best model counts: {s['best_counts']}")
    lines.append(f"best origin counts: {s['best_group_counts']}")
    for k, c in s['contrasts'].items():
        lines.append(f"{k}: r=0 {c['unperturbed']:+.4f}; median {c['median']:+.4f} [q16 {c['q16']:+.4f}, "
                     f"q84 {c['q84']:+.4f}]; min {c['min']:+.4f}; non-compact best {c['negative']}/{c['n']}")
    for k, q in s['best_parameters'].items():
        lines.append(f"best {k}: r=0 {q['r0']:.4g}; median {q['median']:.4g} [q16 {q['q16']:.4g}, q84 {q['q84']:.4g}]"
                     f" range {q['min']:.4g}-{q['max']:.4g}")
    return '\n'.join(lines) + '\n'


def write_summary(out, manifest):
    s = summarize(manifest, v.read_rows(out/'fits.jsonl', manifest))
    (out/'summary.json').write_text(json.dumps(s, indent=2, allow_nan=False) + '\n')
    text = summary_text(s)
    (out/'summary.txt').write_text(text)
    return text


def run(args):
    out = args.output
    if args.summarize:
        print(write_summary(out, json.loads((out/'manifest.json').read_text())), flush=True)
        return
    hist = all_rows(args.history)
    b.require(len(hist) == args.expected_models, f'{len(hist)} history rows, expected {args.expected_models}')
    ctx = rl.prepare(args.artifacts.resolve(), rl.PROFILES['ser0'])
    full = b0.load_mod(True)
    manifest = dict(schema=SCHEMA, script_sha256=b.file_digest(__file__), pilot_sha256=b.file_digest(v.__file__),
                    driver_sha256=b.file_digest(rl.__file__), harness_sha256=b.file_digest(ctx.mod.__file__),
                    scheme=ctx.scheme, seed=args.seed, catalogues=args.catalogues, history=str(args.history.resolve()),
                    subsample_seed=b.SUBSEED, tolerances=dict(penalty=v.TOL_P, upsilon=v.TOL_U, tie=v.TIE),
                    models={k: dict(parent=row['parent'], origin=origin(row), parent_sha256=row['parent_sha256'],
                                    delta_sha256=row['delta_sha256'], params={p: row[p] for p in rl.PARAMS},
                                    penalty=row['penalty'], upsilon=row['upsilon']) for k, row in hist.items()})
    if not args.dry_run:
        b.require(len(os.sched_getaffinity(0)) == b.THREADS, 'use the 8-CPU launcher')
        if out.exists():
            b.require(json.loads((out/'manifest.json').read_text()) == manifest, 'manifest differs: new --output')
        else:
            out.mkdir(mode=0o700)
            b.write_json(out/'manifest.json', manifest)
    rows = v.read_rows(out/'fits.jsonl', manifest) if out.exists() else []
    done = {(row['r'], row['role']): row for row in rows}
    cats = []
    for r in range(args.catalogues+1):
        cat, vl_digest = v.catalogue(full, r, args.seed)
        inner, ds = v.observations(ctx.mod, cat, ctx.g)
        info = dict(r=r, vl_sha256=vl_digest, gh_sha256=b.array_digest(ds.ghm_val, ds.ghm_err),
                    gh_shift=v.gh_shift(ds, ctx.ds))
        if r == 0:
            v.check_unperturbed(ctx.mod, inner, ds, ctx.ds)
        cats.append((info, ds))
    print(f"PREFLIGHT models={len(hist)} catalogues={args.catalogues} done_fits={len(done)} output={out}; "
          f"catalogues built, r=0 constraints exact", flush=True)
    for i, (key, row) in enumerate(hist.items(), 1):
        todo = [(info, ds) for info, ds in cats if (info['r'], key) not in done]
        for info, _ in cats:
            prior = done.get((info['r'], key))
            if prior is not None:
                b.require(prior['vl_sha256'] == info['vl_sha256'] and prior['gh_sha256'] == info['gh_sha256'],
                          f"{key} r={info['r']}: stored row from other observations")
                if info['r'] == 0:
                    v.check_control(prior, row)
        if args.dry_run:
            verify(row, ctx)
            print(f'[{i}/{len(hist)}] {key} verified ({len(todo)} fits to do)', flush=True)
            continue
        if not todo:
            continue
        point, ring = verify(row, ctx)
        den, inner = b.mc.load_matrices(point['path'])
        mats = [den, np.concatenate((inner, ring), axis=1)]
        del inner
        for info, ds in todo:
            base = dict(info, role=key, key=key, host=socket.gethostname())
            try:
                res = dict(base, status='ok', **v.fit(ctx.mod, mats, ds))
            except Exception as exc:
                b.require(info['r'] != 0, f'{key}: r=0 control fit failed: {exc}')
                res = dict(base, status='failed', error=str(exc), penalty=None, upsilon=None)
            res['timestamp'] = datetime.now(timezone.utc).isoformat()
            if info['r'] == 0:
                res['weights_identical'] = res['weights_digest'] == row['weights_digest']
                v.check_control(res, row)
            v.append(out/'fits.jsonl', res)
            done[info['r'], key] = res
        del mats
        r0 = done[0, key]
        print(f"[{i}/{len(hist)}] {key} {origin(row)} Q={row['Q']:.3f}: r=0 P={r0['penalty']:.6f} ok; "
              f"{sum(done[c[0]['r'], key]['status'] == 'failed' for c in cats)} failed", flush=True)
        if i % args.summary_every == 0:
            try:
                write_summary(out, manifest)
            except Exception as exc:   # a progress summary must not stop the fits
                print(f'summary skipped: {exc}', flush=True)
    if args.dry_run:
        print('DRY-RUN ok: no fits', flush=True)
        return
    print(write_summary(out, manifest) + 'DONE', flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--history', type=Path, required=True, help='ser0 ring-only SQLite history')
    parser.add_argument('--artifacts', type=Path, required=True, help='ser0 stepped-26 benchmark artifacts')
    parser.add_argument('--expected-models', type=int, required=True)
    parser.add_argument('--catalogues', type=int, default=20)
    parser.add_argument('--seed', type=int, default=20261206)
    parser.add_argument('--summary-every', type=int, default=10, help='rewrite summary.* every N models')
    parser.add_argument('--output', type=Path, required=True, help='new directory, or an existing one to resume')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--dry-run', action='store_true', help='verify all inputs, build catalogues; no fits')
    mode.add_argument('--summarize', action='store_true', help='summary of the models completed so far')
    args = parser.parse_args(argv)
    if args.catalogues < 1 or args.summary_every < 1:
        parser.error('--catalogues and --summary-every must be positive')
    with threadpool_limits(limits=1, user_api='blas'):
        run(args)


if __name__ == '__main__':
    main()
