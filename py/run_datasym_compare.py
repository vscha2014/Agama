#!/usr/bin/env python3
"""Data-symmetrisation comparison on one shared orbit integration (diagnostic, DECISIONS 2026-11-15).

Every variant is a separate import of Fornax_P21_PCA_w3Sersic_orblib_exp.py with its own observed
GH constraints, apertures and model Target symmetry:

  L0t / L0a  legacy data ('t' Target on the doubled stars, paired noise), Target gamma = posang-90
             (apertures 47.7 deg off the galaxy axes, Q38), model 't' (gh_id=3) / 'a' (gh_id=4);
             controls: reproduce the gh3 / gh4 values of the same IC seed;
  L1t / L1a  as L0, Target gamma = 0 (apertures along the galaxy axes, same construction);
  Pt / Pa    --data-sym point: (u,w,v) -> (|u|, sgn(u) w, sgn(u) v), each star once, ~25 apertures;
  Bt / Ba    --data-sym bi:    (u,w,v) -> (|u|, |w|, sgn(u) v), each star once, ~25 apertures;
  Nt / Na    --data-sym none (optional, `--variants`).
Non-legacy variants take geometry tokens: Ba-A12-q = Ba with --n-apertures 12 --rings quantile;
Ba-Rnone = Ba without the r_max cut (see variant_config).

For each point and integration time the orbits are integrated ONCE (agama.setRandomSeed(<row
seed>), the stored IC stream) with the density target and the LOSVD targets of all variants; every
variant then runs the unchanged harness objective (Upsilon search, history block) on its own
matrices. The objective's agama.orbit is replaced by a proxy that serves the shared result and
checks that the variant sampled bit-identical ICs and integration times. Nothing is stored unless
--save-orblib: then every variant writes its own .npz (own key/GEOM_HASH) into --orblib-dir.

Points: as ghid_check.py (best near-spherical / compact row with seed 42 of the l24 search tables).
Rows: dscmp_<hostname_proc>.txt per variant in the state directory (no pool glob matches).
Run from py/:  python run_datasym_compare.py --dry-run

IC-seed scan (--ic-seeds 42,1-20 with --points-report; diagnostic, DECISIONS 2026-11-18): the
frozen points are integrated once per seed K (agama.setRandomSeed(K)), seed-major (every point
at K before K+1), report keys T<T>_s<K>; nothing is saved (the library key does not depend on
K). A failed (seed, point) is recorded in entry['errors'] and the scan goes on.
--explicit-alpha gives points without alpha the explicit alpha=2.0 (the evaluation path of the
free-alpha search). --control-report report_pair.json: the result at the points' own seed must
reproduce its penalty exactly (Upsilon within the history-row precision) on identical ICs,
otherwise the scan stops (status control_failed). --summarize-seeds REPORT... (standard library)
merges scans into report_icnoise.{json,txt}: penalty/Upsilon scatter per point and the paired
difference of every two points over common seeds (compact - nearsph; otherwise later - earlier name).
--points-localpca NAME=STATE_DIR:ID (repeatable, instead of --points-report/--control-report): the
point is record ID of a run_local_pca.py search_state.json (incl. its free alpha); the state must have
the run's incl, potential, subsample seed, intTime, velocity errors and harness options of the single
variant, the module must have the state's exp_id/GEOM_HASH/evaluation context, and at the record's IC
seed the scan must reproduce its penalty/Upsilon on the ICs of its saved library (DECISIONS 2026-11-28).
"""
import argparse
import datetime
import json
import os
import re
import socket
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ghid_check as gc  # noqa: E402
import run_single_model as rsm  # noqa: E402

# variant -> (gh_id, extra harness CLI)
VARIANTS = {
    'L0t': (3, ()),
    'L0a': (4, ()),
    'L1t': (3, ('--target-gamma', 'zero')),
    'L1a': (4, ('--target-gamma', 'zero')),
    'Pt': (0, ('--data-sym', 'point', '--model-sym', 't')),
    'Pa': (0, ('--data-sym', 'point', '--model-sym', 'a')),
    'Bt': (0, ('--data-sym', 'bi', '--model-sym', 't')),
    'Ba': (0, ('--data-sym', 'bi', '--model-sym', 'a')),
    'Nt': (0, ('--data-sym', 'none', '--model-sym', 't')),
    'Na': (0, ('--data-sym', 'none', '--model-sym', 'a')),
}
DEFAULT_VARIANTS = ('L0t', 'L0a', 'L1t', 'L1a', 'Pt', 'Pa', 'Bt', 'Ba')
EXPLICIT_ALPHA = 2.0          # CONTRACT alphah; --explicit-alpha writes it into points without alpha
UPSILON_CONTROL_TOL = 1e-12   # run Upsilon comes from the history row (~16 digits), the control from memory
SUMMARY_NAME = 'report_icnoise'
# Geometry tokens after a non-legacy base, '-'-separated (e.g. Ba-A12-q, Ba-A25-Rnone):
#   A<n>  --n-apertures n;  q  --rings quantile;  R<x>  --r-max x (kpc or 'none').


class ConfigError(RuntimeError):
    pass


def variant_config(name):
    """(gh_id, harness CLI) of a variant name: a VARIANTS base plus optional geometry tokens."""
    base, *tokens = name.split('-')
    if base not in VARIANTS:
        raise ValueError(f'unknown variant base {base!r}')
    gh_id, extra = VARIANTS[base]
    if tokens and '--data-sym' not in extra:
        raise ValueError(f'{name}: geometry tokens only for --data-sym variants (legacy geometry is fixed)')
    extra, seen = list(extra), set()
    for token in tokens:
        if token[:1] == 'A' and token[1:].isdigit() and int(token[1:]) >= 2:
            kind, extra = 'A', extra + ['--n-apertures', str(int(token[1:]))]
        elif token == 'q':
            kind, extra = 'q', extra + ['--rings', 'quantile']
        elif token[:1] == 'R' and (token[1:] == 'none' or token[1:].replace('.', '', 1).isdigit()) \
                and (token[1:] == 'none' or float(token[1:]) > 0):
            kind, extra = 'R', extra + ['--r-max', token[1:]]
        else:
            raise ValueError(f'{name}: bad geometry token {token!r} (A<n>, q, R<kpc>|Rnone)')
        if kind in seen:
            raise ValueError(f'{name}: token {kind} repeated')
        seen.add(kind)
    return gh_id, tuple(extra)


class SharedOrbits:
    """One agama.orbit call per (point, intTime) for the targets of all variants."""

    def __init__(self, agama, variants):
        self.agama, self.variants, self.result, self.stats = agama, variants, None, {}

    def clear(self):
        self.result = None

    def call(self, name, kwargs):
        targets = kwargs.pop('targets')
        mods = self.variants
        if len(targets) != 2 or targets[1] is not mods[name].datasets[1].target:
            raise ConfigError(f'{name}: unexpected targets for the shared integration')
        if self.result is None:
            density = targets[0]
            for other, mod in mods.items():
                if str(mod.datasets[0].target) != str(density):
                    raise ConfigError(f'{other}: density target differs from {name}')
            order = list(mods)
            started = time.perf_counter()
            matrices = self.agama.orbit(targets=[density] + [mods[v].datasets[1].target for v in order], **kwargs)
            self.stats = dict(first=name, orbit_s=time.perf_counter() - started,
                              kinem_columns={v: len(mods[v].datasets[1].target) for v in order})
            self.result = dict(ic=kwargs['ic'], time=kwargs['time'], dens=matrices[0],
                               kinem=dict(zip(order, matrices[1:])))
        import numpy
        if not (numpy.array_equal(kwargs['ic'], self.result['ic'])
                and numpy.array_equal(kwargs['time'], self.result['time'])):
            raise ConfigError(f'{name}: ICs or integration times differ from the shared integration')
        return [self.result['dens'], self.result['kinem'][name]]


class AgamaProxy:
    def __init__(self, agama, hub, name):
        self._agama, self._hub, self._name = agama, hub, name

    def __getattr__(self, attr):
        return getattr(self._agama, attr)

    def orbit(self, **kwargs):
        return self._hub.call(self._name, dict(kwargs))


def load_variants(args):
    mods = {}
    for name in args.variants:
        gh_id, extra = variant_config(name)
        if args.velocity_errors is not None:
            extra = [*extra, '--velocity-errors', args.velocity_errors]
        safe = name.replace('.', 'p')
        args.suffix = f'dscmp{safe}'
        print(f'[dscmp] loading variant {name}: gh_id={gh_id} {" ".join(extra)}', flush=True)
        mods[name] = gc.load_harness(args, gh_id, reuse=False, extra=extra, name=f'orblib_exp_dscmp_{safe}',
                                     save=args.save_orblib)
    return mods


def variant_summary(mod):
    import numpy
    kinem = mod.datasets[1]
    weights = getattr(mod, 'fold_partition', {}).get('aperture_weights') or [float('nan')]
    return dict(data_sym=mod.DATA_SYM, model_sym=mod.MODEL_SYMMETRY, target_gamma=mod.TARGET_GAMMA,
                velocity_errors=mod.VELOCITY_ERRORS, score_tag=mod.SCORE_TAG,
                kernel_hash=getattr(kinem, 'kernel_hash', None),
                gh_id=mod.GH_ID, n_bin=int(mod.N_BIN), apertures=len(mod.sectAPP),
                rings=getattr(mod, 'RINGS', 'greedy'), r_max=float(mod.max_r), stars=len(mod.xy_a2vleP_P21),
                ap_weight_min=float(min(weights)), ap_weight_max=float(max(weights)),
                images=len(mod.FOLD_V_SIGNS or (1,)), geom_hash=mod.GEOM_HASH, history_id=mod.HISTORY_ID,
                kinem_constraints=int((kinem.cons_err > 0).sum()),
                mean_sigma_kms=float(numpy.mean(mod.ghm_val_P21[:, 2]) * mod.vscale),
                mean_err_v_kms=float(numpy.mean(mod.ghm_err_P21[:, 1]) * mod.vscale))


def library_path(mod, params):
    """Path of the variant's saved library (None if it was not written)."""
    _, path = mod.orblib_key(*(params[k] for k in rsm.PARAM_KEYS),
                             **{k: params[k] for k in ('alpha', 'beta') if params.get(k) is not None})
    return path if os.path.exists(path) else None


def write_report(report, state_dir):
    report['updated'] = datetime.datetime.now().isoformat(timespec='seconds')
    path = os.path.join(state_dir, 'report_dscmp.json')
    with open(path + '.tmp', 'w') as stream:
        json.dump(report, stream, indent=1, sort_keys=True, default=str)
    os.replace(path + '.tmp', path)
    with open(os.path.join(state_dir, 'report_dscmp.txt'), 'w') as stream:
        stream.write(format_report(report))


def format_report(report):
    lines = [f"dscmp status={report['status']} host={report['host']} incl={report['incl']}"]
    for name, v in report.get('variants', {}).items():
        lines.append(f"  {name:4s} data={v['data_sym']:6s} model={v['model_sym']} gamma={v['target_gamma']:6s} "
                     f"n_bin={v['n_bin']} ap={v['apertures']}x{v['images']} cons={v['kinem_constraints']} "
                     f"rings={v.get('rings', 'greedy')} r_max={v.get('r_max', 2.1):g} stars={v.get('stars')} "
                     f"w_ap={v.get('ap_weight_min', float('nan')):.1f}..{v.get('ap_weight_max', float('nan')):.1f} "
                     f"sigma={v['mean_sigma_kms']:.3f} err_v={v['mean_err_v_kms']:.3f} geom={v['geom_hash']}")
    for family, entry in report['points'].items():
        lines.append(f"  {family}: ref P={entry['reference_penalty']:.9f} ({entry['source']})")
        for key, run in entry.get('runs', {}).items():
            lines.append(f"    {key}: orbit_s={run.get('orbit_s', 0):.0f} ic={run.get('ic')}")
            for name, r in run.get('results', {}).items():
                cons = report['variants'][name]['kinem_constraints']
                lines.append(f"      {name:4s} P={r['penalty']:.9f} P/cons={r['penalty'] / cons:.5f} "
                             f"Ups={r['upsilon']:.6f} wall_s={r['wall_s']:.1f}"
                             + (f" saved={r['library']} ({r.get('size_mb')} MB)" if r.get('library') else ''))
        if entry.get('error'):
            lines.append(f"    error: {entry['error']}")
        for key, error in entry.get('errors', {}).items():
            lines.append(f"    error {key}: {error}")
    if report.get('control_error'):
        lines.append(f"  control: {report['control_error']}")
    return '\n'.join(lines) + '\n'


def run(args, config):
    import orblib_storage
    os.makedirs(args.state_dir, exist_ok=True)
    os.makedirs(args.orblib_dir, exist_ok=True)
    mods = load_variants(args)
    if args.explicit_alpha and any(float(m.alphah) != EXPLICIT_ALPHA for m in mods.values()):
        raise ConfigError(f'--explicit-alpha: harness alphah != {EXPLICIT_ALPHA}')
    first = next(iter(mods.values()))
    if len({(m.incl, m.numOrbits, m.intTime) for m in mods.values()}) != 1:
        raise ConfigError('variants differ in incl/numOrbits/intTime')
    store = orblib_storage.Store(first.ORBLIB_DIR, int(os.environ.get('ORBLIB_RESERVE_BYTES', '2000000000')),
                                 save_slots=1)
    hub = SharedOrbits(first.agama, mods)
    for name, mod in mods.items():
        rsm.prepare_module(mod, store)
        mod.agama = AgamaProxy(mod.agama, hub, name)
        if args.num_orbits:   # smoke test of the plumbing only: not a model
            import functools
            mod.halo_IC_lib_weights_pca_fixed = functools.partial(mod.halo_IC_lib_weights_pca_fixed,
                                                                  numOrbits=int(args.num_orbits))
    report = dict(status='started', host=os.environ.get('HOSTNAME_SUFFIX', socket.gethostname()),
                  incl=args.incl, started=datetime.datetime.now().isoformat(timespec='seconds'), args=vars(args),
                  variants={n: variant_summary(m) for n, m in mods.items()}, points={})
    check_localpca_context(config, mods)
    histories = {n: os.path.join(args.state_dir, f'dscmp_{m.hostname_proc}.txt') for n, m in mods.items()}
    report['history'] = histories
    write_report(report, args.state_dir)
    if args.ic_seeds:
        return run_seeds(args, config, mods, hub, report, histories)
    failed = 0
    for family, point in config['points'].items():
        params = gc.point_params(point)
        entry = report['points'][family] = dict(params=params, reference_penalty=point['penalty'],
                                                source=point['source'], seed=point['seed'], runs={})
        try:
            for int_time in args.int_times:
                key = f'T{int_time:g}'
                run_entry = entry['runs'][key] = dict(results={})
                hub.clear()
                for name, mod in mods.items():
                    print(f'[dscmp] {family} {key} {name}', flush=True)
                    result = run_entry['results'][name] = gc.evaluate(mod, dict(params), histories[name], args,
                                                                      ic_seed=point['seed'], int_time=int_time)
                    if args.save_orblib:
                        result['library'] = library_path(mod, params)
                    write_report(report, args.state_dir)
                run_entry.update(orbit_s=hub.stats.get('orbit_s'), kinem_columns=hub.stats.get('kinem_columns'),
                                 ic=gc.compare_ic(hub.result['ic'], point['library_path']))
                hub.clear()
                write_report(report, args.state_dir)
        except Exception as error:
            traceback.print_exc()
            entry['error'], failed = repr(error), failed + 1
            hub.clear()
        write_report(report, args.state_dir)
    report['status'] = 'failed' if failed else 'ok'
    write_report(report, args.state_dir)
    print(format_report(report), end='', flush=True)
    return 1 if failed else 0


def run_seeds(args, config, mods, hub, report, histories):
    """IC-seed scan at the frozen points: seed-major, one shared integration per (seed, point,
    intTime); a failed pair is recorded and the scan goes on; a control mismatch stops it."""
    report['ic_seeds'] = list(args.ic_seeds)
    if config.get('control'):
        report['control'] = config['control']
    for family, point in config['points'].items():
        report['points'][family] = dict(params=gc.point_params(point), reference_penalty=point['penalty'],
                                        source=point['source'], seed=point['seed'], runs={}, errors={})
    write_report(report, args.state_dir)
    failed = 0
    for seed in args.ic_seeds:
        for family, point in config['points'].items():
            entry = report['points'][family]
            for int_time in args.int_times:
                key = f'T{int_time:g}_s{seed}'
                run_entry = entry['runs'][key] = dict(ic_seed=seed, int_time=float(int_time), results={})
                hub.clear()
                try:
                    for name, mod in mods.items():
                        print(f'[dscmp] {family} {key} {name}', flush=True)
                        rsm.mark_seed(histories[name], seed)
                        run_entry['results'][name] = gc.evaluate(mod, dict(entry['params']), histories[name], args,
                                                                 ic_seed=seed, int_time=int_time)
                        write_report(report, args.state_dir)
                    run_entry.update(orbit_s=hub.stats.get('orbit_s'), kinem_columns=hub.stats.get('kinem_columns'),
                                     ic=gc.compare_ic(hub.result['ic'], point['library_path'])
                                     if seed == point['seed'] else dict(ic_identical=None))
                except Exception as error:
                    traceback.print_exc()
                    entry['errors'][key], failed = repr(error), failed + 1
                hub.clear()
                problem = control_problem(config.get('control'), family, seed, int_time, run_entry,
                                          entry['errors'].get(key))
                if problem == '':
                    run_entry['control'] = 'ok'
                write_report(report, args.state_dir)
                if problem:
                    report['status'], report['control_error'] = 'control_failed', problem
                    write_report(report, args.state_dir)
                    print(format_report(report), end='', flush=True)
                    return 1
    report['status'] = 'failed' if failed else 'ok'
    write_report(report, args.state_dir)
    print(format_report(report), end='', flush=True)
    return 1 if failed else 0


def control_problem(control, family, seed, int_time, run_entry, error=None):
    """None: no control for this run; '' : control passed; otherwise the mismatch."""
    if not control or seed != control['ic_seed'] or float(int_time) != control['int_time'] \
            or family not in control['points']:
        return None
    if error:
        return f'{family} s{seed}: control evaluation failed: {error}'
    expected, result = control['points'][family], run_entry['results'].get(control['variant'])
    if result is None:
        return f"{family} s{seed}: no {control['variant']} result"
    problems = []
    if result['penalty'] != expected['penalty']:
        problems.append(f"penalty {result['penalty']!r} != {expected['penalty']!r}")
    if not abs(result['upsilon'] - expected['upsilon']) <= UPSILON_CONTROL_TOL:
        problems.append(f"Upsilon {result['upsilon']!r} != {expected['upsilon']!r}")
    if (run_entry.get('ic') or {}).get('ic_identical') is not True:
        problems.append(f"ICs not identical to the reference library ({run_entry.get('ic')})")
    return f'{family} s{seed}: ' + '; '.join(problems) if problems else ''


def load_control(path, args, points):
    """Expected penalty/Upsilon of every point at the control seed (run_velocity_pair.py report)."""
    with open(path) as stream:
        report = json.load(stream)
    mode = args.velocity_errors
    problems = []
    if report.get('status') != 'ok' or float(report.get('incl', 'nan')) != float(args.incl):
        problems.append(f'need status ok at incl={args.incl:g}')
    if report.get('variant') not in args.variants:
        problems.append(f"variant {report.get('variant')!r} not in --variants")
    if float(report.get('int_time', 'nan')) not in [float(t) for t in args.int_times]:
        problems.append(f"int_time {report.get('int_time')!r} not in --int-times")
    if report.get('ic_seed') not in args.ic_seeds:
        problems.append(f"ic_seed {report.get('ic_seed')!r} not in --ic-seeds")
    if mode is None:
        raise gc.ConfigError(f'{path}: --velocity-errors must be given explicitly for the control')
    expected = {}
    for family, point in points.items():
        entry = report.get('points', {}).get(family)
        if entry is None or mode not in entry.get('fits', {}):
            problems.append(f'no {mode} fit of {family}')
            continue
        stored = entry.get('params', {})
        if any(stored.get(k) != point[k] for k in rsm.PARAM_KEYS) or point['seed'] != report.get('ic_seed'):
            problems.append(f'{family}: parameters or IC seed differ from the points')
        if stored.get('alpha') != point.get('alpha') and not (stored.get('alpha') is None
                                                              and point.get('alpha') == EXPLICIT_ALPHA):
            problems.append(f"{family}: alpha {stored.get('alpha')!r} != {point.get('alpha')!r}")
        fit = entry['fits'][mode]
        expected[family] = dict(penalty=float(fit['penalty']), upsilon=float(fit['upsilon']))
    if problems:
        raise gc.ConfigError(f'{path}: ' + '; '.join(problems))
    return dict(path=path, variant=report['variant'], int_time=float(report['int_time']),
                ic_seed=int(report['ic_seed']), mode=mode, points=expected)


# --------------------------------------------------------------------------
# IC-seed summary (standard library only)
# --------------------------------------------------------------------------
def _quantile(sorted_values, q):
    position = q * (len(sorted_values) - 1)
    low = int(position)
    high = min(low + 1, len(sorted_values) - 1)
    return sorted_values[low] + (position - low) * (sorted_values[high] - sorted_values[low])


def describe(values):
    import statistics
    values = list(values)
    out = dict(n=len(values))
    if not values:
        return out
    ordered = sorted(values)
    out.update(mean=statistics.fmean(values), median=statistics.median(values), min=ordered[0], max=ordered[-1],
               q16=_quantile(ordered, 0.16), q84=_quantile(ordered, 0.84))
    if len(values) > 1:
        out['std'] = statistics.stdev(values)
        out['sem'] = out['std'] / len(values) ** 0.5
    return out


IDENTITY_KEYS = ('geom_hash', 'history_id', 'velocity_errors', 'kernel_hash', 'n_bin', 'apertures')


def summarize_seeds(paths):
    """Merge IC-seed scan reports: values[(family, variant, T)][seed] = (penalty, upsilon)."""
    import statistics
    values, requested, failed, duplicates, conflicts, files = {}, set(), [], [], [], []
    params, own_seed, identity = {}, {}, {}
    for path in paths:
        with open(path) as stream:
            report = json.load(stream)
        if not report.get('ic_seeds'):
            raise ConfigError(f'{path}: not an IC-seed scan (no ic_seeds)')
        files.append(dict(path=path, status=report.get('status'), ic_seeds=report['ic_seeds'],
                          control_error=report.get('control_error')))
        for name, v in report.get('variants', {}).items():
            ident = {k: v.get(k) for k in IDENTITY_KEYS}
            if identity.setdefault(name, ident) != ident:
                raise ConfigError(f'{path}: variant {name} differs from the other reports ({ident})')
        times = [float(t) for t in report['args']['int_times']]
        for family, entry in report['points'].items():
            if params.setdefault(family, entry['params']) != entry['params']:
                raise ConfigError(f'{path}: {family} parameters differ from the other reports')
            own_seed.setdefault(family, entry['seed'])
            for seed in report['ic_seeds']:
                for t in times:
                    requested.update((family, name, t, seed) for name in report['variants'])
            for key, error in entry.get('errors', {}).items():
                failed.append(dict(path=path, family=family, key=key, error=error))
            for key, run in entry['runs'].items():
                if key in entry.get('errors', {}):
                    continue
                for name, result in run['results'].items():
                    cell = values.setdefault((family, name, float(run['int_time'])), {})
                    seed, value = int(run['ic_seed']), (result['penalty'], result['upsilon'])
                    if seed in cell:
                        (duplicates if cell[seed] == value else conflicts).append(
                            dict(path=path, family=family, variant=name, key=key))
                        continue
                    cell[seed] = value
    if conflicts:
        raise ConfigError(f'repeated (point, seed) with different values: {conflicts}')
    obtained = {(f, n, t, s) for (f, n, t), cell in values.items() for s in cell}
    missing = sorted(requested - obtained)
    points = {}
    for (family, name, t), cell in sorted(values.items()):
        control = own_seed[family]
        sample = {s: v for s, v in cell.items() if s != control}
        pen = describe(v[0] for v in sample.values())
        ups = describe(v[1] for v in sample.values())
        if ups.get('std') is not None:
            ups['rel_std'] = ups['std'] / ups['mean']
        item = dict(seeds=sorted(sample), penalty=pen, upsilon=ups)
        if control in cell:
            item['control'] = dict(seed=control, penalty=cell[control][0], upsilon=cell[control][1])
            if pen.get('std'):
                item['control']['z'] = (cell[control][0] - pen['mean']) / pen['std']
        points.setdefault(family, dict(params=params[family], control_seed=control, runs={}))
        points[family]['runs'][f'{name} T{t:g}'] = item
    pairs = {}
    families = sorted(params)
    for i, first in enumerate(families):
        for second in families[i + 1:]:
            # compact - nearsph keeps its historical key and orientation; otherwise later - earlier name
            legacy = {first, second} == {'compact', 'nearsph'}
            a, b = ('compact', 'nearsph') if legacy else (second, first)
            for (family, name, t), cell in sorted(values.items()):
                other = values.get((b, name, t))
                if family != a or other is None:
                    continue
                controls = {own_seed[a], own_seed[b]}
                common = sorted(s for s in set(cell) & set(other) if s not in controls)
                d = [cell[s][0] - other[s][0] for s in common]
                pair = dict(seeds=common, minuend=a, subtrahend=b)
                pair[f'{a}_minus_{b}'] = describe(d)
                if common:
                    pair[f'{a}_minus_{b}']['fraction_gt_zero'] = sum(x > 0 for x in d) / len(d)
                if len(common) > 2:
                    try:
                        pair['penalty_correlation'] = statistics.correlation([cell[s][0] for s in common],
                                                                             [other[s][0] for s in common])
                    except statistics.StatisticsError:
                        pair['penalty_correlation'] = None
                shared = [s for s in controls if s in cell and s in other]
                if len(controls) == 1 and shared:
                    pair['control_difference'] = cell[shared[0]][0] - other[shared[0]][0]
                pairs[f'{name} T{t:g}' if legacy else f'{name} T{t:g} {a}-{b}'] = pair
    completeness = dict(requested=len(requested), obtained=len(obtained), missing=[list(m) for m in missing],
                        failed=failed, duplicates=duplicates,
                        complete=not missing and all(f['status'] == 'ok' for f in files))
    return dict(files=files, points=points, pairs=pairs, completeness=completeness,
                note='scatter over IC realisations at fixed points; the control seed is excluded from the '
                     'sample statistics; penalty is not chi^2')


def format_seed_summary(summary):
    def fmt(s, digits=4):
        keys = ('n', 'mean', 'std', 'sem', 'median', 'q16', 'q84', 'min', 'max')
        return ' '.join(f'{k}={s[k]:.{digits}f}' if isinstance(s.get(k), float) else f'{k}={s.get(k)}'
                        for k in keys if k in s)
    lines = [f"IC-seed scatter: {len(summary['files'])} report(s)"]
    for f in summary['files']:
        lines.append(f"  {f['path']}: status={f['status']} seeds={len(f['ic_seeds'])}"
                     + (f" control_error={f['control_error']}" if f.get('control_error') else ''))
    for family, entry in summary['points'].items():
        shape = ' '.join(f'{k}={v!r}' for k, v in entry['params'].items())
        lines.append(f"  {family}: {shape}")
        for key, item in entry['runs'].items():
            lines.append(f"    {key} P: {fmt(item['penalty'])}")
            lines.append(f"    {key} Ups: {fmt(item['upsilon'], 5)}"
                         + (f" rel_std={item['upsilon']['rel_std']:.4f}" if 'rel_std' in item['upsilon'] else ''))
            c = item.get('control')
            if c:
                lines.append(f"    {key} control s{c['seed']}: P={c['penalty']:.6f} Ups={c['upsilon']:.6f}"
                             + (f" z={c['z']:+.2f}" if 'z' in c else ''))
    for key, pair in summary['pairs'].items():
        a, b = pair.get('minuend', 'compact'), pair.get('subtrahend', 'nearsph')
        diff = pair[f'{a}_minus_{b}']
        lines.append(f"  {a} - {b} {key.split(' ')[0]} {key.split(' ')[1]}: {fmt(diff)}"
                     + (f" frac>0={diff['fraction_gt_zero']:.2f}" if 'fraction_gt_zero' in diff else '')
                     + (f" corr={pair['penalty_correlation']:.3f}" if pair.get('penalty_correlation') is not None else '')
                     + (f" control={pair['control_difference']:.4f}" if 'control_difference' in pair else ''))
    c = summary['completeness']
    lines.append(f"  completeness: {c['obtained']}/{c['requested']} complete={c['complete']} "
                 f"missing={len(c['missing'])} failed={len(c['failed'])} duplicates={len(c['duplicates'])}")
    return '\n'.join(lines) + '\n'


def write_seed_summary(paths, state_dir):
    summary = summarize_seeds(paths)
    text = format_seed_summary(summary)
    if state_dir:
        os.makedirs(state_dir, exist_ok=True)
        path = os.path.join(state_dir, SUMMARY_NAME)
        with open(path + '.json.tmp', 'w') as stream:
            json.dump(summary, stream, indent=1, sort_keys=True)
        os.replace(path + '.json.tmp', path + '.json')
        with open(path + '.txt', 'w') as stream:
            stream.write(text)
    return summary, text


def parse_variants(spec):
    names = [v.strip() for v in spec.split(',') if v.strip()]
    try:
        configs = [(g, frozenset(zip(e[::2], e[1::2]))) for g, e in map(variant_config, names)]
    except ValueError as error:
        raise argparse.ArgumentTypeError(f'bad --variants {spec!r}: {error}') from None
    if not names or len(set(names)) != len(names) or len(set(configs)) != len(configs):
        raise argparse.ArgumentTypeError(f'bad --variants {spec!r}: distinct variants from {", ".join(VARIANTS)} '
                                         f'(+ geometry tokens -A<n>, -q, -R<kpc>|-Rnone)')
    return names


def parse_args(argv):
    stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0], allow_abbrev=False)
    parser.add_argument('--incl', type=float, default=90.0)
    parser.add_argument('--search', action='append', default=None, metavar='GLOB')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--points-incl', type=float, default=None,
                        help='incl of the search tables the points come from (default --incl); the '
                             'stored-library IC comparison is meaningful only at the same incl')
    parser.add_argument('--nearsph-q-min', type=float, default=0.8)
    parser.add_argument('--compact-q-max', type=float, default=0.5)
    parser.add_argument('--library-dir', action='append', default=None, metavar='DIR',
                        help='where stored libraries are looked up for the IC comparison')
    parser.add_argument('--points-report', default=None, metavar='JSON',
                        help='freeze the points (parameters, IC seed) of an earlier report_dscmp.json instead of '
                             'selecting them from the search tables; its first saved library is the IC reference')
    parser.add_argument('--points-localpca', action='append', default=None, metavar='NAME=STATE_DIR:ID',
                        help='IC-seed scan point: record ID of a run_local_pca.py state (with its free alpha); '
                             'its penalty/Upsilon/library are the control at its IC seed (repeatable)')
    parser.add_argument('--family', choices=('nearsph', 'compact', 'both'), default='both')
    parser.add_argument('--int-times', type=gc.parse_int_times, default=[100.0], metavar='T1,T2,...')
    parser.add_argument('--variants', type=parse_variants, default=list(DEFAULT_VARIANTS), metavar='V1,V2,...')
    parser.add_argument('--velocity-errors', choices=('none', 'mixture'))
    parser.add_argument('--orblib-dir', default=None)
    parser.add_argument('--state-dir', default=None)
    parser.add_argument('--n_threads', type=int, default=None)
    parser.add_argument('--subsample-seed', type=int, default=20261001)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--save-orblib', action='store_true',
                        help='store every variant library (folded matrix + ICs) in --orblib-dir; never reused here')
    parser.add_argument('--num-orbits', type=int, default=None,
                        help='smoke test with fewer orbits (plumbing only, penalties meaningless)')
    parser.add_argument('--ic-seeds', default=None, metavar='SPEC',
                        help="IC-seed scan of the --points-report points, e.g. '42,1-20' (seed-major, nothing saved)")
    parser.add_argument('--explicit-alpha', action='store_true',
                        help=f'points without alpha get the explicit alpha={EXPLICIT_ALPHA:g} (free-alpha evaluation path)')
    parser.add_argument('--control-report', default=None, metavar='JSON',
                        help='report_pair.json: the scan must reproduce its penalty/Upsilon at its IC seed, else stop')
    parser.add_argument('--summarize-seeds', nargs='+', default=None, metavar='REPORT',
                        help='merge IC-seed scan reports into report_icnoise.{json,txt} in --state-dir '
                             '(printed only without --state-dir; standard library only)')
    args = parser.parse_args(argv)
    if args.ic_seeds is not None:
        try:
            args.ic_seeds = rsm.parse_seed_list(args.ic_seeds)
        except ValueError as error:
            parser.error(f'--ic-seeds: {error}')
        if not args.points_report and not args.points_localpca:
            parser.error('--ic-seeds needs --points-report or --points-localpca (frozen points)')
        if args.save_orblib:
            parser.error('--ic-seeds: libraries are not saved (the library key does not depend on the IC seed)')
    if args.control_report and not args.ic_seeds:
        parser.error('--control-report needs --ic-seeds')
    if args.points_localpca:
        if args.points_report or args.control_report or args.explicit_alpha or not args.ic_seeds:
            parser.error('--points-localpca needs --ic-seeds and excludes --points-report, --control-report, '
                         '--explicit-alpha (the state record is the point and its control)')
        specs = []
        for spec in args.points_localpca:
            name, _, rest = spec.partition('=')
            state_dir, _, rid = rest.rpartition(':')
            if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*', name) or not state_dir or not rid.isdigit():
                parser.error(f'--points-localpca {spec!r}: expected NAME=STATE_DIR:ID')
            if name in [s[0] for s in specs]:
                parser.error(f'--points-localpca: name {name!r} repeated')
            specs.append((name, state_dir, int(rid)))
        args.points_localpca = specs
    args.summary_dir = args.state_dir
    args.mode, args.gh_id, args.suffix = 'dscmp', None, 'dscmp'
    args.points_incl = args.incl if args.points_incl is None else args.points_incl
    args.library_dir = args.library_dir or list(gc.DEFAULT_LIBRARY_DIRS)
    args.orblib_dir = args.orblib_dir or os.path.join('orblib_ghcheck', f'dscmp_{stamp}')
    args.state_dir = args.state_dir or os.path.join('..', 'results', 'logs', 'ghcheck', f'dscmp_{stamp}')
    return args


def points_from_report(path, incl, family):
    """Points of an earlier comparison report: frozen parameters (incl. explicit alpha/beta), IC seed,
    reference penalty/source, and its first saved library (resolved from py/) as the IC reference."""
    with open(path) as stream:
        report = json.load(stream)
    if report.get('status') != 'ok' or float(report.get('incl', 'nan')) != float(incl):
        raise gc.ConfigError(f'{path}: need status ok at incl={incl:g}')
    points = {}
    for name, entry in report.get('points', {}).items():
        if family not in (name, 'both'):
            continue
        point = {key: entry['params'].get(key) for key in (*rsm.PARAM_KEYS, 'alpha', 'beta')}
        if any(point[key] is None for key in rsm.PARAM_KEYS) or entry.get('seed') is None:
            raise gc.ConfigError(f'{path}: {name} lacks parameters or IC seed')
        saved = [r['library'] for run in entry.get('runs', {}).values()
                 for r in run.get('results', {}).values() if r.get('library')]
        reference = saved[0] if saved and os.path.isabs(saved[0]) else (os.path.join(HERE, saved[0]) if saved else None)
        point.update(family=name, penalty=float(entry['reference_penalty']), seed=int(entry['seed']),
                     source=f'{path}:{name}', library_path=reference if reference and os.path.exists(reference) else None)
        points[name] = point
    if not points:
        raise gc.ConfigError(f'{path}: no point for --family {family}')
    return points


def harness_options(argv):
    """Harness option -> value of a CLI list; flags without value (--save-orblib) are dropped, the
    velocity-error mode is compared separately, Target gamma 'zero' is the --data-sym default."""
    argv, options = [a for a in argv if a != '--save-orblib'], {}
    if len(argv) % 2 or any(not a.startswith('--') for a in argv[::2]):
        raise gc.ConfigError(f'unexpected harness options {argv}')
    options = dict(zip(argv[::2], argv[1::2]))
    options.pop('--velocity-errors', None)
    if '--data-sym' in options:
        options.setdefault('--target-gamma', 'zero')
    return options


def points_from_localpca(args):
    """Points and their seed-K control from run_local_pca.py states (read-only, standard library)."""
    if args.velocity_errors is None:
        raise gc.ConfigError('--points-localpca: --velocity-errors must be given explicitly')
    if len(args.variants) != 1 or len(args.int_times) != 1:
        raise gc.ConfigError('--points-localpca: exactly one variant and one intTime')
    variant, int_time = args.variants[0], float(args.int_times[0])
    want = harness_options(list(variant_config(variant)[1]))
    points, expected, seeds, sources = {}, {}, set(), []
    for name, state_dir, rid in args.points_localpca:
        path = os.path.join(state_dir, 'search_state.json')
        where = f'{path}:{rid}'
        try:
            with open(path) as stream:
                state = json.load(stream)
        except (OSError, ValueError) as error:
            raise gc.ConfigError(f'{name}: cannot read {path}: {error}')
        cfg, problems = state.get('config') or {}, []
        scheme = cfg.get('scheme') or {}
        if float(cfg.get('incl', 'nan')) != float(args.incl) or float(args.points_incl) != float(args.incl):
            problems.append(f"incl {cfg.get('incl')!r} != {args.incl!r}")
        if cfg.get('pot') != 'l24':
            problems.append(f"potential {cfg.get('pot')!r} != 'l24'")
        if cfg.get('subsample_seed') != args.subsample_seed:
            problems.append(f"subsample seed {cfg.get('subsample_seed')!r} != {args.subsample_seed}")
        if scheme.get('velocity_errors') != args.velocity_errors:
            problems.append(f"velocity errors {scheme.get('velocity_errors')!r} != {args.velocity_errors!r}")
        if scheme.get('int_time') is None or float(scheme['int_time']) != int_time:
            problems.append(f"intTime {scheme.get('int_time')!r} != {int_time:g}")
        try:
            options = harness_options(list(scheme.get('harness_args') or []))
        except gc.ConfigError as error:
            options = None
            problems.append(str(error))
        if options is not None and options != want:
            problems.append(f'harness options {options} != variant {variant} {want}')
        contexts = {tuple(r.get(k) for k in ('exp_id', 'geom_hash', 'evaluation_context'))
                    for r in state.get('runs') or []}
        if len(contexts) != 1 or None in next(iter(contexts), (None,)):
            problems.append(f'need one recorded exp_id/geom_hash/evaluation context, got {len(contexts)}')
        records = [e for e in state.get('evaluations') or [] if e.get('id') == rid]
        record = records[0] if len(records) == 1 else {}
        if len(records) != 1:
            problems.append(f'{len(records)} records with id {rid}')
        elif record.get('status') != 'ok':
            problems.append(f"record status {record.get('status')!r}")
        params = record.get('params') or {}
        library = record.get('library') or {}
        library_path = os.path.join(library['dir'], library['name']) if library.get('dir') and library.get('name') else None
        if record and (any(not isinstance(params.get(k), (int, float)) for k in rsm.PARAM_KEYS)
                       or not isinstance(record.get('seed'), int)
                       or not all(isinstance(record.get(k), float) for k in ('penalty', 'upsilon'))):
            problems.append('record lacks parameters, IC seed, penalty or Upsilon')
        if record and (library_path is None or not os.path.exists(library_path)):
            problems.append(f'saved library missing ({library_path})')
        if record.get('seed') is not None and record['seed'] not in args.ic_seeds:
            problems.append(f"its IC seed {record['seed']} not in --ic-seeds")
        if problems:
            raise gc.ConfigError(f'{name} ({where}): ' + '; '.join(problems))
        exp_id, geom_hash, context = next(iter(contexts))
        points[name] = dict({k: float(params[k]) for k in rsm.PARAM_KEYS},
                            alpha=float(params['alpha']) if params.get('alpha') is not None else None, beta=None,
                            family=name, penalty=record['penalty'], seed=record['seed'], source=where,
                            library_path=library_path,
                            context=dict(exp_id=exp_id, geom_hash=geom_hash, evaluation_context=context))
        expected[name] = dict(penalty=record['penalty'], upsilon=record['upsilon'])
        seeds.add(record['seed'])
        sources.append(where)
    if len(seeds) != 1:
        raise gc.ConfigError(f'--points-localpca: records come from different IC seeds {sorted(seeds)}')
    control = dict(path=', '.join(sources), variant=variant, int_time=int_time, ic_seed=seeds.pop(),
                   mode=args.velocity_errors, points=expected)
    return dict(rows=0, points=points, control=control)


def check_localpca_context(config, mods):
    """A --points-localpca point is valid only for a module with the state's identity."""
    for family, point in config['points'].items():
        context = point.get('context')
        if not context:
            continue
        for name, mod in mods.items():
            live = dict(exp_id=mod.EXP_ID, geom_hash=mod.GEOM_HASH, evaluation_context=mod.EVALUATION_CONTEXT)
            if live != context:
                raise ConfigError(f'{family}: variant {name} {live} differs from the state context {context}')


def plan(args):
    if args.points_localpca:
        return points_from_localpca(args)
    if args.points_report:
        config = dict(rows=0, points=points_from_report(args.points_report, args.points_incl, args.family))
        if args.explicit_alpha:
            for point in config['points'].values():
                if point.get('alpha') is None:
                    point['alpha'] = EXPLICIT_ALPHA
        if args.control_report:
            config['control'] = load_control(args.control_report, args, config['points'])
        return config
    patterns = args.search or [p.format(incl=args.points_incl) for p in gc.DEFAULT_SEARCH]
    rows = gc.read_search_rows(p for pattern in patterns for p in gc.glob.glob(pattern))
    points = gc.select_points(rows, args.seed, args.nearsph_q_min, args.compact_q_max)
    points = {f: p for f, p in points.items() if args.family in (f, 'both')}
    for point in points.values():
        point['library_path'] = gc.find_library(point['library'], args.library_dir)
    return dict(rows=len(rows), points=points)


def format_plan(args, config):
    seeds = getattr(args, 'ic_seeds', None)
    lines = [f"dscmp incl={args.incl:g}: {config['rows']} rows; variants {args.variants}; "
             f"intTime {args.int_times} Tcirc; integrations: "
             f"{len(config['points']) * len(args.int_times) * len(seeds or [None])} "
             f"(each with {len(args.variants)} LOSVD targets)"]
    if seeds:
        lines.append(f"  IC seeds ({len(seeds)}, seed-major, nothing saved): {','.join(map(str, seeds))}")
    if config.get('control'):
        c = config['control']
        lines.append(f"  control: {c['variant']} T{c['int_time']:g} s{c['ic_seed']} {c['mode']} "
                     + ' '.join(f"{f} P={v['penalty']!r} Ups={v['upsilon']!r}" for f, v in c['points'].items())
                     + f" ({c['path']})")
    for family, p in config['points'].items():
        shape = ''.join(f' {k}={p[k]!r}' for k in ('alpha', 'beta') if p[k] is not None)
        lines.append(f"  {family:8s} P={p['penalty']:.9f} Q={p['Q']!r} gh={p['gh']!r} rh={p['rh']!r} "
                     f"rho0={p['rho0']!r}{shape} seed={p['seed']} ({p['source']}); "
                     f"IC reference {p['library_path'] or '-'}")
    return '\n'.join(lines) + '\n'


def main(argv=None):
    args = parse_args(argv)
    if args.summarize_seeds:
        try:
            _, text = write_seed_summary(args.summarize_seeds, args.summary_dir)
        except ConfigError as error:
            print(f'ERROR: {error}', file=sys.stderr)
            return 2
        print(text, end='')
        return 0
    try:
        config = plan(args)
    except gc.ConfigError as error:
        print(f'ERROR: {error}', file=sys.stderr)
        return 2
    print(format_plan(args, config), end='', flush=True)
    if args.dry_run:
        return 0
    started = time.perf_counter()
    code = run(args, config)
    print(f'[dscmp] wall {time.perf_counter() - started:.0f} s, report in {args.state_dir}', flush=True)
    return code


if __name__ == '__main__':
    sys.exit(main())
