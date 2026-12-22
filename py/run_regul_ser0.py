"""Regularization-strength diagnostic on the ser0 ring-only inventory (measured catalogue only).

For each selected parent the density/inner matrices and the ring delta are read once. lambda=1 is the
control: one full solve at the archived Upsilon (no search) must reproduce the ring-only history row
(penalty, weights digest, 24/25th/ring aggregates), else stop. Every other lambda refits Upsilon and
the weights with the archived protocol (bounds, xatol, bounded Brent on the 25% subsample with seed
20261001, final solve on all orbits); only the weight penalty changes: xpenq = 2*lambda*N per orbit,
N the orbit count of that solve. The reported penalty never contains the regularizer.
Per (parent, lambda): signed residuals (model - target) of 26 apertures x (V, sigma, h3..h6, mass).
No orbit integration; parents, deltas and the history are read only.
"""
import argparse
import inspect
import json
import os
import socket
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

import run_velnoise_ser0_all as va

v, rl, b = va.v, va.rl, va.b
SCHEMA = 'regul-ser0-v1'
COMPONENTS = ['V', 'sigma', 'h3', 'h4', 'h5', 'h6', 'mass']
APERTURES = '1-24 cut-sample sectors (unchanged), 25 terminal sector (+1 boundary star), 26 outer ring'
N_APER = 26
TOL_P = v.TOL_P                 # control |P - P_ref|
TOL_DECOMP = [2e-6, 1e-8]       # rtol, atol of run_stepped26_benchmark.observables
COMPACT_Q = va.COMPACT_Q


def tag(lam):
    return f'{lam:g}'


def regul_default(mod):
    return float(inspect.signature(mod.halo_IC_lib_weights_pca_fixed).parameters['regul'].default)


def bounds(mod):
    p = inspect.signature(mod.halo_IC_lib_weights_pca_fixed).parameters
    return float(p['Upsilon_lower'].default), float(p['Upsilon_upper'].default)


def xpenq(regul, n, lam):
    """Per-orbit weight penalty actually passed to solveOpt (formula of mc.fit times lambda)."""
    return float((2. * regul * np.ones(1) * n)[0] * lam)


def scaled(mod, lam, seen):
    """Proxy whose solver multiplies every pen_reg by lambda: Brent probes and the final full solve alike."""
    def solve(upsilon, mats, datasets, rhs, pen_cons, pen_reg, mult, details=False):
        reg = pen_reg * lam
        b.require(np.all(reg == reg[0]), 'non-uniform weight penalty')
        seen.add((len(reg), float(reg[0])))
        return mod.solve_orbit_library(upsilon, mats, datasets, rhs, pen_cons, reg, mult, details=details)
    return SimpleNamespace(**{**vars(mod), 'solve_orbit_library': solve})


def check_xpenq(seen, mod, n, lam):
    regul = regul_default(mod)
    frac = mod.UPS_SUBSAMPLE_FRAC
    sizes = {n} | ({min(n, max(1000, int(n*frac)))} if 0. < frac < 1. else set())
    want = {(m, xpenq(regul, m, lam)) for m in sizes}
    b.require(seen == want and all(np.isclose(x, 2*lam*m, rtol=1e-14, atol=0) for m, x in seen),
              f'lambda={lam}: solver saw xpenq {sorted(seen)}, expected {sorted(want)}')
    return {str(m): x for m, x in sorted(seen)}


def solve_inputs(mod, mats, datasets):
    """rhs, pen_cons, pen_reg, mult of mc.fit for the final full solve (lambda=1)."""
    num_dof = sum([sum(d.cons_err > 0) for d in datasets])
    mult = num_dof ** 0.5 * 10
    rhs = [d.cons_val / mult for d in datasets]
    with np.errstate(divide='ignore'):
        pen_cons = [2 * d.cons_err ** -2 for d in datasets]
    n = len(mats[0])
    return rhs, pen_cons, 2. * regul_default(mod) * np.ones(n) * n, mult


def residuals(ds, kin, weights, ups):
    """Signed normalized residuals (26, 7) in COMPONENTS order and the standard penalty they must sum to."""
    raw = weights @ kin
    gh = ds.getGHMoments(raw, ups)        # GH of the broadened total profile in its own basis
    z = (gh - ds.ghm_val) / ds.ghm_err
    b.require(np.all(ds.aperture_mass_err > 0), 'zero aperture-mass tolerance')
    mass = raw.reshape(ds.num_aper, -1) @ ds.response.integrals   # unbroadened LOSVD integral
    zm = (mass - ds.aperture_mass) / ds.aperture_mass_err
    # Match the archived benchmark's arithmetic: GH residuals can be float32,
    # whereas mass residuals are float64. Stacking first promotes GH to float64
    # before squaring and changes the tightly checked historical aggregates.
    parts = (z * z).sum(axis=1) + zm**2
    Z = np.column_stack((z, zm))
    ref = np.asarray(ds.getPenalty(raw, ups), dtype=float)        # [mass, V, sigma, h3..h6]
    ref = np.r_[ref[1:], ref[:1]]
    mine = (Z * Z).sum(axis=0)
    rtol, atol = TOL_DECOMP
    b.require(Z.shape == (N_APER, len(COMPONENTS)) and np.isfinite(Z).all() and ref.shape == mine.shape
              and np.allclose(mine, ref, rtol=rtol, atol=atol)
              and np.isclose(mine.sum(), ref.sum(), rtol=rtol, atol=atol), 'residual decomposition != getPenalty')
    return Z, parts, ref


def weight_checks(w, n):
    b.require(len(w) == n and np.isfinite(w).all() and w.min() >= -1e-9 and abs(w.sum() - 1) < 1e-7,
              'weights not finite, admissible and normalized')
    u = w / w.sum()
    return float(1. / np.sum(u * u))


def at_bound(mod, ups):
    lo, hi = bounds(mod)
    return 'lower' if ups - lo <= mod.UPS_XATOL else 'upper' if hi - ups <= mod.UPS_XATOL else None


def record(mod, ds, kin, weights, ups, penalty, n):
    Z, Pa, ref = residuals(ds, kin, weights, ups)
    b.require(np.isclose(ref.sum(), penalty, atol=1e-8, rtol=1e-12), 'solver penalty != getPenalty sum')
    return dict(status='ok', upsilon=float(ups), penalty=float(penalty), upsilon_at_bound=at_bound(mod, ups),
                n_eff=weight_checks(weights, n), weights_digest=b.array_digest(weights),
                components=[float(Pa[:-2].sum()), float(Pa[-2]), float(Pa[-1])],
                penalty_by_component=ref.tolist(), aperture_penalty=Pa.tolist(), residuals=Z.tolist())


def control(mod, mats, datasets, row):
    """lambda=1: archived Upsilon, one full solve, no search; must reproduce the history row."""
    ds = datasets[-1]
    rhs, pen_cons, pen_reg, mult = solve_inputs(mod, mats, datasets)
    clocks = {}
    ds.response.cached = (None, None)
    try:
        with b.timed(clocks, 'solve_s'):
            res = mod.solve_orbit_library(row['upsilon'], mats, datasets, rhs, pen_cons, pen_reg, mult,
                                          details=True)
        with b.timed(clocks, 'residuals_s'):
            out = record(mod, ds, mats[1], res['weights'], row['upsilon'], float(res['penalty']), len(mats[0]))
    finally:
        ds.response.cached = (None, None)
    return dict(out, lam=1., probes=0, xpenq={str(len(pen_reg)): float(pen_reg[0])}, times=clocks)


def check_control(rec, row):
    b.require(rec['status'] == 'ok' and rec['upsilon'] == row['upsilon'] and
              abs(rec['penalty'] - row['penalty']) <= TOL_P and rec['weights_digest'] == row['weights_digest'] and
              np.allclose(rec['components'], row['components'], rtol=1e-10, atol=1e-10),
              f"control {row['parent']}: P {rec.get('penalty')!r} vs {row['penalty']!r}, weights "
              f"{rec.get('weights_digest', '')[:12]} vs {row['weights_digest'][:12]}, components "
              f"{rec.get('components')} vs {row['components']}")


def refit(mod, mats, datasets, lam):
    ds, seen, clocks = datasets[-1], set(), {}
    ds.response.cached = (None, None)
    try:
        fit = b.checked_fit(scaled(mod, lam, seen), mats, datasets, clocks)
        b.require(0 < fit['probes'] < 50, f"Upsilon search stopped after {fit['probes']} probes")
        xp = check_xpenq(seen, mod, len(mats[0]), lam)
        with b.timed(clocks, 'residuals_s'):
            out = record(mod, ds, mats[1], fit['weights'], fit['upsilon'], fit['penalty'], len(mats[0]))
    finally:
        ds.response.cached = (None, None)
    return dict(out, lam=lam, probes=fit['probes'], xpenq=xp, times=clocks)


def pair_path(out, key, lam):
    return out/'pairs'/f'{key}_lambda{tag(lam)}.json'


def publish(path, rec):
    """Atomic: complete file or nothing; never replaces an existing pair."""
    data = json.dumps(rec, sort_keys=True, allow_nan=False) + '\n'
    with tempfile.NamedTemporaryFile('w', dir=path.parent, prefix='.', suffix='.tmp') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
        os.link(f.name, path)
    b.storage.fsync_directory(path.parent)


def check_pair(rec, manifest, mhash, key, lam):
    b.require(rec.get('schema') == SCHEMA and rec.get('manifest_sha256') == mhash and rec.get('key') == key
              and rec.get('lam') == lam and rec.get('status') in ('ok', 'failed'), f'{key} lambda={lam}: foreign pair')
    if rec['status'] == 'failed':
        b.require(lam != 1. and rec.get('error'), f'{key}: failed control pair or no error text')
        return rec
    Z = np.array(rec['residuals'], dtype=float)
    Pa = (Z * Z).sum(axis=1)
    rtol, atol = TOL_DECOMP
    b.require(Z.shape == (N_APER, len(COMPONENTS)) and np.isfinite(Z).all()
              and np.allclose(Pa, rec['aperture_penalty'], rtol=rtol, atol=atol)
              and np.isclose(Pa.sum(), rec['penalty'], rtol=rtol, atol=atol)
              and 1 <= rec['n_eff'] <= manifest['num_orbits'], f'{key} lambda={lam}: inconsistent stored pair')
    if lam == 1.:
        check_control(rec, manifest['models'][key]['ref'])
    return rec


def read_pairs(out, manifest):
    mhash = rl.digest(manifest)
    lams = {tag(lam): lam for lam in manifest['lambdas']}
    pairs = {}
    for path in sorted((out/'pairs').glob('*.json')):
        key, _, t = path.stem.partition('_lambda')
        b.require(key in manifest['models'] and t in lams, f'{path.name}: unknown model or lambda')
        pairs[key, lams[t]] = check_pair(json.loads(path.read_text()), manifest, mhash, key, lams[t])
    for key, lam in pairs:
        b.require((key, 1.) in pairs, f'{key}: lambda={lam} pair without its control')
    return pairs


def select(hist, max_delta_p):
    p0 = min(row['penalty'] for row in hist.values())
    keep = {k: row for k, row in hist.items() if max_delta_p is None or row['penalty'] - p0 <= max_delta_p}
    drop = {k: dict(delta_p=row['penalty'] - p0, origin=va.origin(row)) for k, row in hist.items() if k not in keep}
    return p0, keep, drop


def pilot_keys(models):
    """Best of every origin group plus the selected model with the largest delta_p (edge of the cut)."""
    first = {}
    for k, m in models.items():                     # ordered by historical joint penalty
        first.setdefault(m['origin'], k)
    edge = max(models, key=lambda k: models[k]['delta_p'])
    return list(dict.fromkeys([*first.values(), edge]))


def make_manifest(args, hist, ctx, mod):
    p0, keep, drop = select(hist, args.max_delta_p)
    regul = regul_default(mod)
    lo, hi = bounds(mod)
    n = mod.numOrbits
    models = {k: dict(parent=row['parent'], origin=va.origin(row), parent_sha256=row['parent_sha256'],
                      delta_sha256=row['delta_sha256'], params={p: row[p] for p in rl.PARAMS},
                      delta_p=row['penalty'] - p0,
                      ref={f: row[f] for f in ('parent', 'penalty', 'upsilon', 'weights_digest', 'components')})
              for k, row in keep.items()}
    n_sub = min(n, max(1000, int(n * mod.UPS_SUBSAMPLE_FRAC)))
    return dict(schema=SCHEMA, script_sha256=b.file_digest(__file__), velnoise_all_sha256=b.file_digest(va.__file__),
                pilot_sha256=b.file_digest(v.__file__), driver_sha256=b.file_digest(rl.__file__),
                benchmark_sha256=b.file_digest(b.__file__), mock_calibration_sha256=b.file_digest(b.mc.__file__),
                harness_sha256=b.file_digest(mod.__file__), scheme=ctx.scheme, history=str(args.history.resolve()),
                history_sha256=b.file_digest(args.history), catalogue='measured (r=0)',
                lambdas=args.lambdas, control_lambda=1., regul_default=regul, num_orbits=n,
                xpenq={tag(lam): {str(m): xpenq(regul, m, lam) for m in (n_sub, n)} for lam in args.lambdas},
                upsilon_bounds=[lo, hi], upsilon_xatol=mod.UPS_XATOL, subsample_frac=mod.UPS_SUBSAMPLE_FRAC,
                subsample_seed=b.SUBSEED, tolerances=dict(control_penalty=TOL_P, decomposition=TOL_DECOMP),
                residuals=dict(order=COMPONENTS, sign='model - target', apertures=APERTURES,
                               gh='(getGHMoments(w@K, U) - ghm_val)/ghm_err, broadened total profile, own GH basis',
                               mass='(w@K summed with response.integrals - aperture_mass)/aperture_mass_err'),
                selection=dict(rule='all' if args.max_delta_p is None else f'P - P_min <= {args.max_delta_p}',
                               max_delta_p=args.max_delta_p, reference_penalty=p0, selected=len(keep),
                               excluded=drop),
                compact_rule=f'Q < {COMPACT_Q}', models=models, pilot=pilot_keys(models))


def quantiles(values):
    return v.quantiles(list(values)) if len(values) else None


def summarize(manifest, pairs):
    lams, meta = manifest['lambdas'], manifest['models']
    failed = sorted([k, lam] for (k, lam), p in pairs.items() if p['status'] != 'ok')
    ok = [k for k in meta if all(pairs.get((k, lam), {}).get('status') == 'ok' for lam in lams)]
    b.require(ok, 'no model complete at every lambda yet')
    get = lambda f: np.array([[pairs[k, lam][f] for k in ok] for lam in lams], dtype=float)
    P, U, N = get('penalty'), get('upsilon'), get('n_eff')
    Z = np.array([[pairs[k, lam]['residuals'] for k in ok] for lam in lams])     # (lambda, model, 26, 7)
    compact = np.array([meta[k]['params']['Q'] < COMPACT_Q for k in ok])
    origin = np.array([meta[k]['origin'] for k in ok])
    out = dict(models_selected=len(meta), models_complete=len(ok), failed_pairs=failed, lambdas=lams,
               selection=manifest['selection']['rule'], compact_rule=manifest['compact_rule'],
               per_lambda=[], contrasts={}, decomposition={})
    best1 = int(np.argmin(P[0]))
    for i, lam in enumerate(lams):
        j = int(np.argmin(P[i]))
        bound = sum(1 for (k, l), p in pairs.items() if l == lam and p['status'] == 'ok' and p['upsilon_at_bound'])
        out['per_lambda'].append(dict(
            lam=lam, best=ok[j], origin=str(origin[j]), penalty=float(P[i, j]), upsilon=float(U[i, j]),
            n_eff=float(N[i, j]), **meta[ok[j]]['params'], rank_of_lambda1_best=int((P[i] < P[i, best1]).sum()) + 1,
            spearman_vs_lambda1=va.spearman(P[0], P[i]), delta_penalty=quantiles(P[i] - P[0]),
            delta_upsilon=quantiles(U[i] - U[0]), n_eff_ratio=quantiles(N[i] / N[0]),
            upsilon_at_bound=bound, failed=sum(1 for (k, l), p in pairs.items() if l == lam and p['status'] != 'ok')))
    if compact.any():
        # Cut check: largest reduction of any model's gap to the fixed lambda=1 best compact model.
        c = int(np.flatnonzero(compact)[np.argmin(P[0, compact])])
        shrink = -((P - P[:, c:c+1]) - (P[0] - P[0, c]))
        i, j = np.unravel_index(np.argmax(shrink), shrink.shape)
        dmax = manifest['selection'].get('max_delta_p')
        out['cut_check'] = dict(reference=ok[c], max_gap_reduction=float(shrink[i, j]), model=ok[j], lam=lams[i],
                                threshold=None if dmax is None else dmax/2,
                                ok=None if dmax is None else bool(shrink[i, j] < dmax/2))
    if compact.any() and (~compact).any():
        groups = [('noncompact', ~compact)] + [(g, (origin == g) & ~compact) for g in sorted(set(origin))]
        for name, sel in groups:
            if not sel.any():
                continue
            d = P[:, sel].min(axis=1) - P[:, compact].min(axis=1)
            out['contrasts'][f'{name}-compact'] = {tag(lam): float(x) for lam, x in zip(lams, d)}
            # Fixed pair (the lambda=1 bests): which apertures/components move P_g - P_c with lambda.
            g = int(np.flatnonzero(sel)[np.argmin(P[0, sel])])
            D = Z[:, g]**2 - Z[:, c]**2
            dD = D - D[0]
            out['decomposition'][f'{name}-compact'] = dict(pair=[ok[g], ok[c]], per_lambda={tag(lam): dict(
                difference=float(D[i].sum()), change=float(dD[i].sum()),
                change_by_component=dict(zip(COMPONENTS, dD[i].sum(axis=0).round(6).tolist())),
                change_by_aperture_group={'1-24': float(dD[i, :24].sum()), '25': float(dD[i, 24].sum()),
                                          '26': float(dD[i, 25].sum())},
                top_cells=[dict(aperture=int(a) + 1, component=COMPONENTS[m], change=float(dD[i, a, m]))
                           for a, m in zip(*np.unravel_index(np.argsort(-np.abs(dD[i]), axis=None)[:3], dD[i].shape))])
                for i, lam in enumerate(lams)})
    return out, dict(keys=np.array(ok), lambdas=np.array(lams), residuals=Z, penalty=P, upsilon=U, n_eff=N)


def summary_text(s):
    lines = [f"Regularization diagnostic (ser0, measured catalogue): {s['models_complete']}/{s['models_selected']} "
             f"models complete at lambdas {s['lambdas']}; selection {s['selection']}; failed pairs "
             f"{len(s['failed_pairs'])}; compact {s['compact_rule']}",
             'lambda best        origin    Q      gh     rh     rho0   alpha  Ups     P        N_eff    rank1 rho_S'
             '  dP med [q16,q84]           dUps med   Neff/Neff1 bound']
    for c in s['per_lambda']:
        dp, du, nr = c['delta_penalty'], c['delta_upsilon'], c['n_eff_ratio']
        rho = '-' if c['spearman_vs_lambda1'] is None else f"{c['spearman_vs_lambda1']:.3f}"
        lines.append(f"{c['lam']:6g} {c['best']}  {c['origin']:8s} {c['Q']:.3f}  {c['gh']:.3f}  {c['rh']:5.2f}  "
                     f"{c['rho0']:5.1f}  {c['alpha']:.3f}  {c['upsilon']:.4f}  {c['penalty']:8.4f}  {c['n_eff']:7.0f}  "
                     f"{c['rank_of_lambda1_best']:4d}  {rho}  {dp['median']:+.3f} [{dp['q16']:+.3f},{dp['q84']:+.3f}]  "
                     f"{du['median']:+.4f}  {nr['median']:.3f}  {c['upsilon_at_bound']}")
    if 'cut_check' in s:
        c = s['cut_check']
        lines.append(f"cut check: largest gap reduction to {c['reference']} is {c['max_gap_reduction']:+.4f} "
                     f"({c['model']}, lambda {c['lam']:g}); threshold {c['threshold']}; ok {c['ok']}")
    for k, d in s['contrasts'].items():
        lines.append(f"{k}: " + ', '.join(f'lambda {lam} {x:+.4f}' for lam, x in d.items()))
    for k, d in s['decomposition'].items():
        lines.append(f"{k} fixed pair {d['pair'][0]} - {d['pair'][1]}:")
        for lam, e in d['per_lambda'].items():
            if lam == '1':
                continue
            comp = ' '.join(f'{c}{x:+.3f}' for c, x in e['change_by_component'].items())
            top = ', '.join(f"a{t['aperture']}/{t['component']} {t['change']:+.3f}" for t in e['top_cells'])
            grp = e['change_by_aperture_group']
            lines.append(f"  lambda {lam}: change {e['change']:+.4f} (1-24 {grp['1-24']:+.3f}, 25 {grp['25']:+.3f}, "
                         f"26 {grp['26']:+.3f}); {comp}; top {top}")
    return '\n'.join(lines) + '\n'


def write_summary(out, manifest):
    s, arrays = summarize(manifest, read_pairs(out, manifest))
    (out/'summary.json').write_text(json.dumps(s, indent=2, allow_nan=False) + '\n')
    np.savez_compressed(out/'residuals.npz', components=np.array(COMPONENTS), **arrays)
    text = summary_text(s)
    (out/'summary.txt').write_text(text)
    return text


def pilot_gate(manifest, pairs):
    """Reasons to stop after the pilot: missing or failed pilot pairs, or a failed cut check."""
    lams, keys = manifest['lambdas'], manifest['pilot']
    missing = [[k, lam] for k in keys for lam in lams if (k, lam) not in pairs]
    failed = [[k, lam] for k in keys for lam in lams if (k, lam) in pairs and pairs[k, lam]['status'] != 'ok']
    why = [f'missing pilot pairs {missing}'] * bool(missing) + [f'failed pilot pairs {failed}'] * bool(failed)
    if why:
        return why, None
    s, _ = summarize(manifest, {kl: p for kl, p in pairs.items() if kl[0] in keys})
    c = s.get('cut_check')
    if c is None or c['ok'] is False:
        why.append(f'cut check failed: {c}')
    return why, s


def run_model(key, row, load, mod, datasets, lambdas, out, mhash, done):
    """Control first (stop on mismatch), then every missing lambda; each pair is published atomically."""
    t0 = time.perf_counter()
    mats = load()
    read_s = time.perf_counter() - t0
    base = dict(schema=SCHEMA, manifest_sha256=mhash, key=key, parent=row['parent'], host=socket.gethostname())
    if (key, 1.) not in done:
        rec = control(mod, mats, datasets, row)
        rec['times']['read_assemble_s'] = read_s
        check_control(rec, row)
        rec = dict(base, **rec, timestamp=datetime.now(timezone.utc).isoformat())
        publish(pair_path(out, key, 1.), rec)
        done[key, 1.] = rec
    for lam in lambdas[1:]:
        if (key, lam) in done:
            continue
        try:
            rec = refit(mod, mats, datasets, lam)
        except Exception as exc:
            rec = dict(status='failed', lam=lam, error=f'{type(exc).__name__}: {exc}', penalty=None, upsilon=None)
        rec = dict(base, **rec, timestamp=datetime.now(timezone.utc).isoformat())
        publish(pair_path(out, key, lam), rec)
        done[key, lam] = rec
    return [done[key, lam] for lam in lambdas]


def run(args):
    out = args.output
    if args.summarize:
        print(write_summary(out, json.loads((out/'manifest.json').read_text())), flush=True)
        return
    if args.check_pilot:
        manifest = json.loads((out/'manifest.json').read_text())
        why, s = pilot_gate(manifest, read_pairs(out, manifest))
        if s is not None:
            print(summary_text(s), end='', flush=True)
        b.require(not why, 'PILOT GATE: ' + '; '.join(why))
        print(f"PILOT GATE ok: {len(manifest['pilot'])} models x {len(manifest['lambdas'])} lambdas, no failures, "
              f"cut check passed", flush=True)
        return
    hist = va.all_rows(args.history)
    b.require(len(hist) == args.expected_models, f'{len(hist)} history rows, expected {args.expected_models}')
    ctx = rl.prepare(args.artifacts.resolve(), rl.PROFILES['ser0'])
    mod = ctx.mod
    b.require(regul_default(mod) == 1. and mod.UPS_SUBSAMPLE_FRAC == .25 and bounds(mod) == (.1, 1.6),
              'archived harness: unexpected regul / subsample / Upsilon bounds')
    manifest = make_manifest(args, hist, ctx, mod)
    sel = manifest['selection']
    b.require(sel['selected'] == args.expected_selected,
              f"selection {sel['rule']} gives {sel['selected']} models, expected {args.expected_selected}")
    b.require(json.loads(json.dumps(manifest, allow_nan=False)) == manifest, 'manifest not JSON round-trip stable')
    mhash = rl.digest(manifest)
    datasets = [mod.datasets[0], ctx.ds]
    b.require(ctx.ds.num_aper == N_APER, 'not the 26-aperture scoring dataset')
    exists = (out/'manifest.json').exists()
    if exists:
        b.require(json.loads((out/'manifest.json').read_text()) == manifest, 'manifest differs: use a new --output')
    else:
        b.require(not out.exists(), f'{out} exists without a manifest of this diagnostic')
    done = read_pairs(out, manifest) if exists else {}
    keys = manifest['pilot'] if args.pilot else list(manifest['models'])
    todo = [k for k in keys if any((k, lam) not in done for lam in args.lambdas)]
    print(f"PREFLIGHT selected={sel['selected']} ({sel['rule']}, P_min={sel['reference_penalty']:.6f}) "
          f"excluded={len(sel['excluded'])} lambdas={args.lambdas} pairs={len(args.lambdas)*sel['selected']} "
          f"done={len(done)} failed={sum(p['status'] != 'ok' for p in done.values())} "
          f"{'pilot' if args.pilot else 'run'} models to do={len(todo)} output={out}", flush=True)
    print(f"xpenq per orbit: {manifest['xpenq']}; pilot {manifest['pilot']}", flush=True)
    if args.dry_run:
        for i, key in enumerate(manifest['models'], 1):
            va.verify(hist[key], ctx)
            if i % 25 == 0 or i == len(manifest['models']):
                print(f'[{i}/{sel["selected"]}] parents and ring deltas verified', flush=True)
        print('DRY-RUN ok: no solve, no orbit integration, nothing written', flush=True)
        return
    b.require(len(os.sched_getaffinity(0)) == b.THREADS, 'use the 8-CPU launcher')
    if not exists:
        out.mkdir(mode=0o700)
        (out/'pairs').mkdir()
        b.write_json(out/'manifest.json', manifest)
    with rl.lock_dir(out):
        for i, key in enumerate(todo, 1):
            row = hist[key]

            def load():
                point, ring = va.verify(row, ctx)
                den, inner = b.mc.load_matrices(point['path'])
                return [den, np.concatenate((inner, ring), axis=1)]
            t0 = time.perf_counter()
            recs = run_model(key, row, load, mod, datasets, args.lambdas, out, mhash, done)
            text = ' '.join(f"{tag(r['lam'])}:" + ('FAILED' if r['status'] != 'ok' else
                            f"P={r['penalty']:.4f},U={r['upsilon']:.4f}" + (f",{r['upsilon_at_bound']}"
                                                                           if r['upsilon_at_bound'] else ''))
                            for r in recs)
            print(f"[{i}/{len(todo)}] {key} {manifest['models'][key]['origin']} dP={manifest['models'][key]['delta_p']:.3f}"
                  f" {time.perf_counter()-t0:.0f}s control ok; {text}", flush=True)
            if i % args.summary_every == 0:
                try:
                    write_summary(out, manifest)
                except Exception as exc:    # a progress summary must not stop the fits
                    print(f'summary skipped: {exc}', flush=True)
    print(write_summary(out, manifest) + ('PILOT DONE' if args.pilot else 'DONE'), flush=True)


def parse_lambdas(text):
    lams = [float(x) for x in text.split(',')]
    if not lams or lams[0] != 1. or len(set(lams)) != len(lams) or min(lams) <= 0:
        raise argparse.ArgumentTypeError('positive, unique, the control 1 first')
    return lams


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--history', type=Path, required=True, help='ser0 ring-only SQLite history')
    parser.add_argument('--artifacts', type=Path, required=True, help='ser0 stepped-26 benchmark artifacts')
    parser.add_argument('--expected-models', type=int, required=True, help='history rows')
    parser.add_argument('--lambdas', type=parse_lambdas, default=parse_lambdas('1,0.1,0.3,3,10'))
    parser.add_argument('--max-delta-p', type=float, help='keep P - P_min <= this (joint history); default all')
    parser.add_argument('--expected-selected', type=int, required=True, help='models passing the selection')
    parser.add_argument('--summary-every', type=int, default=25)
    parser.add_argument('--output', type=Path, required=True, help='new directory, or an existing one to resume')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--dry-run', action='store_true', help='read-only preflight: no solve, nothing written')
    mode.add_argument('--pilot', action='store_true', help='only the pilot models of the manifest')
    mode.add_argument('--summarize', action='store_true')
    mode.add_argument('--check-pilot', action='store_true', help='exit 1 unless the pilot is complete and passes')
    args = parser.parse_args(argv)
    if args.summary_every < 1 or (args.max_delta_p is not None and args.max_delta_p < 0):
        parser.error('--summary-every positive, --max-delta-p non-negative')
    with threadpool_limits(limits=1, user_api='blas'):
        run(args)


if __name__ == '__main__':
    main()
