#!/usr/bin/env python3
"""Local TuRBO search in a full 4D PCA basis with common random numbers (diagnostic, not production).

All four halo parameters (Q, gh, rh, rho0) are searched inside a local box (--box,
within bounds_original) by a trust-region Bayesian optimiser in the coordinates of
a 4-component PCA of x = (Q, gh, log10 rh, log10 rho0), built as in the harness
(best 30 % of the points, at least 10; weights exp(-(P - Pmin)/0.1); weighted
mean/std with a floor of 0.05 x the box width) and refitted every 6 evaluations.
The box is imposed as linear constraints in PCA coordinates (no clipping).
A box item NAME=v:v fixes that parameter: PCA, GP and TuRBO then work on the
remaining free parameters (at least two), e.g. gh=1:1 for a fixed-cusp search.
Every evaluation calls agama.setRandomSeed(42) first (DECISIONS 2026-10-28,
2026-11-03), exactly as run_q_profile.py, so known seed-42 evaluations of Q-profile
states (--prior-states) enter the GP and the PCA without recomputation.

Free-alpha mode (--fit-alpha [--pca-components=4], DECISIONS 2026-11-07, diagnostic):
the halo transition sharpness alpha (AGAMA Spheroid `alpha`, frozen 2 elsewhere) is a
fifth physical coordinate in [0.5, 3] (Hayashi et al. 2020, 2023), x = (Q, gh, log10 rh,
log10 rho0, alpha). The PCA of the five is cut to four components; the dropped one is
pinned at the best point of every refit, so GP/TuRBO work in a 4D plane through it.
Q, gh, rh or rho0 may be fixed (NAME=v:v, e.g. a Q profile at free alpha, DECISIONS 2026-11-21);
alpha stays free, and with at most four free parameters the PCA keeps all of them.
Q-profile prior states (alpha=2 four-parameter evaluations) are not imported; history localpca_alpha_*;
orbit-library names and metadata carry alpha. Warm start (DECISIONS 2026-11-27): --prior-states of
earlier free-alpha local-PCA states (same evaluation context and scheme, stored bounds inside the
current ones) enter the GP and the PCA without recomputation; if the harness changed since, only with
--prior-control DIR, a finished one-evaluation control run of the current code that reproduced one of
those prior evaluations bit for bit.

New data scheme (--data-sym/--model-sym/--n-apertures/--rings/--r-max/--velocity-errors,
--int-time, --save-all-libraries, --weight-temp; DECISIONS 2026-11-19, diagnostic): the flags go
to the harness import of the shared evaluator, the objective runs at --int-time (checked in every
history block), the harness itself writes the (folded) library of every evaluation into
--orblib-dir. --control-report R --control-point P: initial point 0 must reproduce P's fit of R
(penalty exactly, Upsilon, ICs, GEOM_HASH), otherwise the run stops.

Schedule: --n-sobol scrambled Sobol points in the box, then TuRBO steps until
--budget new evaluations. Rows go to localpca_* history files that no pool glob
reads; orbit libraries with penalty <= --save-below (Q != 1) are saved into the
shared directory as by run_q_profile.py. search_state.json is rewritten after every
evaluation; --resume continues, a larger --budget extends. --dry-run and
--summarize need only the standard library. See doc/ai/harness/orblib_exp.md,
section "Local PCA search".
"""
import argparse
import hashlib
import itertools
import json
import math
import os
import socket
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import run_q_profile as rqp  # noqa: E402

rsm = rqp.rsm
ConfigError, StopRun, RunFailed = rqp.ConfigError, rqp.StopRun, rqp.RunFailed

NAMES = ('Q', 'gh', 'rh', 'rho0')
LOG_NAMES = ('rh', 'rho0')
DEFAULTS = dict(opt_seed=42, budget=60, n_sobol=8, sobol_seed=20261103, subsample_seed=20261001,
                tr_init=0.6, tr_min=0.5 ** 7, tr_max=1.6, success_tol=3, failure_tol=4, improve_rel=1e-4,
                refit_every=6, target_fraction=0.3, min_good=10, cutoff_start=0.6, weight_temp=0.1,
                std_floor_frac=0.05, dup_tol=1e-6, max_dup_run=50)
SECONDS_PER_EVAL = 550.0
PREFIX = 'localpca'
STATE_NAME = 'search_state.json'
TABLE_NAME = 'search.tsv'
REPORT_NAME = 'report_localpca'
TABLE_COLUMNS = ('id', 'kind', 'Q', 'gh', 'rh', 'rho0', 'seed', 'status', 'penalty', 'upsilon', 'wall_s',
                 'orbit_s', 'tr_length', 'basis', 'library', 'source', 'finished')
CONTEXT_KEYS = ('exp_id', 'geom_hash', 'evaluation_context', 'harness_sha256')


def prefix_of(config):
    if 'fixed_beta' in config:
        return 'rhprofile'
    return ALPHA_PREFIX if config.get('fit_alpha') else PREFIX


def table_columns(config):
    shape = (('alpha',) if config.get('fit_alpha') else ()) + (('beta',) if 'fixed_beta' in config else ())
    at = TABLE_COLUMNS.index('rho0') + 1
    return TABLE_COLUMNS[:at] + shape + TABLE_COLUMNS[at:]


# Free-alpha mode (--fit-alpha, DECISIONS 2026-11-07): the halo transition sharpness
# alpha becomes a fifth physical coordinate (linear) in the range of Hayashi et al.
# 2020, 2023 (= ALPHA_FIT_BOUNDS of the harness); PCA keeps --pca-components of the
# five directions and pins the dropped one at the best point of every refit.
ALPHA = 'alpha'
ALPHA_BOUNDS = (0.5, 3.0)
ALPHA_PREFIX = 'localpca_alpha'
ALPHA_COMPONENTS = 4
ALPHA_DEFAULTS = dict(min_alpha_loading=0.05, min_variance_frac=1e-12)

# New data scheme (handoff of 2026-11-18, DECISIONS 2026-11-19): harness data/geometry/scoring
# flags passed through by the shared evaluator, the objective's intTime, every orbit library
# written by the harness itself (folded matrix, dsym_code, intTime), optional seed-42 control.
HARNESS_FLAGS = ('data_sym', 'model_sym', 'target_gamma', 'n_apertures', 'rings', 'r_max', 'velocity_errors')
HARNESS_INT_TIME = 100.0      # objective default (Tcirc)
CONTROL_ALPHA = 2.0           # CONTRACT alphah: a control report without alpha was computed with it
CONTROL_UPSILON_TOL = 1e-12   # Upsilon of a run comes from the history row, the control's from memory


# --------------------------------------------------------------------------
# Coordinates and the local box (standard library)
# --------------------------------------------------------------------------
def names_of(mapping):
    """Parameter names of a box/bounds/params mapping: alpha only in the free-alpha mode."""
    return NAMES + (ALPHA,) if ALPHA in mapping else NAMES


def to_x(params):
    x = [float(params['Q']), float(params['gh']), math.log10(params['rh']), math.log10(params['rho0'])]
    if ALPHA in params:
        x.append(float(params[ALPHA]))
    return x


def from_x(x):
    params = dict(Q=float(x[0]), gh=float(x[1]), rh=10 ** float(x[2]), rho0=10 ** float(x[3]))
    if len(x) > len(NAMES):
        params[ALPHA] = float(x[4])
    return params


def box_x(box):
    names = names_of(box)
    return (to_x({k: box[k][0] for k in names}), to_x({k: box[k][1] for k in names}))


def free_names(box):
    return tuple(k for k in names_of(box) if box[k][1] > box[k][0])


def free_index(box):
    return [i for i, k in enumerate(names_of(box)) if box[k][1] > box[k][0]]


def fixed_params(box):
    return {k: box[k][0] for k in names_of(box) if box[k][1] == box[k][0]}


def searched_components(config):
    """PCA components searched by GP/TuRBO: --pca-components, at most the free parameters."""
    d = len(free_names(config['box']))
    return min(config.get('pca_components', d), d)


def search_bounds(bounds, fit_alpha):
    """bounds_original, plus the alpha range in the free-alpha mode."""
    return dict(bounds, **{ALPHA: ALPHA_BOUNDS}) if fit_alpha else bounds


def parse_box(spec, bounds):
    """'Q=a:b,gh=a:b,rh=a:b,rho0=a:b' inside bounds_original; a == b fixes that parameter.
    With alpha in `bounds` (free-alpha mode) the box also needs alpha=a:b with alpha free."""
    names = names_of(bounds)
    box = {}
    for item in str(spec or '').split(','):
        item = item.strip()
        if not item:
            continue
        name, sep, span = item.partition('=')
        lo, sep2, hi = span.partition(':')
        name = name.strip()
        if not sep or not sep2 or name not in names:
            raise ConfigError(f'bad --box item {item!r} (expected NAME=lo:hi, NAME in {", ".join(names)})')
        if name in box:
            raise ConfigError(f'--box: {name} given twice')
        try:
            box[name] = [float(lo), float(hi)]
        except ValueError:
            raise ConfigError(f'bad --box item {item!r}')
    if set(box) != set(names):
        raise ConfigError(f'--box needs all of {", ".join(names)}')
    for name, (lo, hi) in box.items():
        if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
            raise ConfigError(f'--box {name}: need finite lo <= hi (lo == hi fixes the parameter)')
        blo, bhi = bounds[name]
        if lo < blo or hi > bhi:
            source = 'the alpha range' if name == ALPHA else 'bounds_original'
            raise ConfigError(f'--box {name} [{lo:g}, {hi:g}] outside {source} [{blo:g}, {bhi:g}]')
    box = {k: box[k] for k in names}
    if len(free_names(box)) < 2:
        raise ConfigError('--box: at least two parameters must have lo < hi')
    if ALPHA in box and ALPHA not in free_names(box):
        raise ConfigError('--fit-alpha: alpha must be free (lo < hi); only Q, gh, rh, rho0 may be fixed')
    return box


def in_box(params, box, tol=1e-9):
    return all(box[k][0] - tol * max(1.0, abs(box[k][0])) <= params[k] <= box[k][1] + tol * max(1.0, abs(box[k][1]))
               for k in names_of(box))


def clip_to_box(params, box):
    return {k: min(box[k][1], max(box[k][0], float(params[k]))) for k in names_of(box)}


def same_params(a, b):
    return all(math.isclose(a[k], b[k], rel_tol=1e-12, abs_tol=1e-12) for k in names_of(a))


def box_distance(a, b, box):
    lo, hi = box_x(box)
    return math.sqrt(sum(((p - q) / (h - l)) ** 2 for p, q, l, h in zip(to_x(a), to_x(b), lo, hi) if h > l))


# --------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------
def read_prior_states(paths, box, bounds, incl):
    """Seed-42 evaluations of Q-profile states inside the box. Every state must be a
    seed-42 L24 profile at this incl with these bounds and one evaluation context."""
    priors, skipped, outside, context, sources = [], [], 0, None, []
    reference = {k: list(v) for k, v in bounds.items()}
    for path in paths:
        file = os.path.join(path, rqp.STATE_NAME) if os.path.isdir(path) else path
        try:
            with open(file, 'rb') as stream:
                raw = stream.read()
            state = json.loads(raw)
        except (OSError, ValueError) as error:
            raise ConfigError(f'{file}: unreadable prior state ({error})')
        cfg = state.get('config') or {}
        name = os.path.basename(os.path.dirname(os.path.abspath(file)))
        problems = []
        if cfg.get('opt_seed') != DEFAULTS['opt_seed']:
            problems.append(f"opt_seed={cfg.get('opt_seed')}")
        if cfg.get('pot') != 'l24':
            problems.append(f"pot={cfg.get('pot')}")
        if not isinstance(cfg.get('incl'), (int, float)) or abs(cfg['incl'] - incl) > 1e-6:
            problems.append(f"incl={cfg.get('incl')}")
        if {k: list(v) for k, v in (cfg.get('bounds') or {}).items()} != reference:
            problems.append('bounds differ from bounds_original')
        contexts = {json.dumps({k: r.get(k) for k in CONTEXT_KEYS}, sort_keys=True) for r in state.get('runs') or []}
        ctx = json.loads(next(iter(contexts))) if len(contexts) == 1 else None
        if ctx is None or any(v is None for v in ctx.values()):
            problems.append('runs without one complete evaluation context')
        if problems:
            raise ConfigError(f'{file}: incompatible prior state: ' + '; '.join(problems))
        if context is None:
            context = ctx
        elif ctx != context:
            raise ConfigError(f'{file}: evaluation context differs from the other prior states')
        sources.append(dict(name=name, file=os.path.abspath(file), sha256=hashlib.sha256(raw).hexdigest()))
        for record in state.get('evaluations', []):
            where = f"{name}:{record.get('id')}"
            if record.get('kind') == 'prior' or record.get('source') != 'qprofile':
                continue
            params = dict(record['params'], Q=record['Q'])
            if not in_box(params, box):
                outside += 1
                continue
            status, penalty = record.get('status'), record.get('penalty')
            if status != 'ok':
                penalty = rqp.rejected_penalty(record)
                if penalty is None or not rqp.is_rejected_value(penalty):
                    skipped.append(f'{where} ({status})')
                    continue
                status = 'rejected'
            if any(same_params(p['params'], params) for p in priors):
                skipped.append(f'{where} (duplicate)')
                continue
            priors.append(dict(params={k: float(params[k]) for k in NAMES}, penalty=float(penalty),
                               upsilon=record.get('upsilon'), status=status, source=where))
    return priors, skipped, outside, context, sources


def _alpha_record_params(record):
    params = record.get('params') or {}
    return {k: float(params[k]) for k in NAMES + (ALPHA,)} if all(k in params for k in NAMES + (ALPHA,)) else None


def read_alpha_prior_states(paths, box, bounds, incl, subsample_seed, scheme):
    """Warm start of a free-alpha search: seed-42 evaluations of earlier free-alpha local-PCA
    states inside the box. Their stored bounds must lie inside the current bounds (the harness
    clips to bounds_original, so a point inside the old bounds was evaluated unchanged); seed,
    pot, incl, subsample seed and scheme must be equal and all runs share one evaluation context."""
    priors, skipped, outside, context, sources = [], [], 0, None, []
    for path in paths:
        file = os.path.join(path, STATE_NAME) if os.path.isdir(path) else path
        try:
            with open(file, 'rb') as stream:
                raw = stream.read()
            state = json.loads(raw)
        except (OSError, ValueError) as error:
            raise ConfigError(f'{file}: unreadable free-alpha prior state ({error}); '
                              'Q-profile (alpha=2) states are not imported')
        cfg = state.get('config') or {}
        name = os.path.basename(os.path.dirname(os.path.abspath(file)))
        problems = []
        if not cfg.get('fit_alpha'):
            problems.append('not a free-alpha state (alpha=2 evaluations are not imported)')
        if cfg.get('opt_seed') != DEFAULTS['opt_seed']:
            problems.append(f"opt_seed={cfg.get('opt_seed')}")
        if cfg.get('pot') != 'l24':
            problems.append(f"pot={cfg.get('pot')}")
        if not isinstance(cfg.get('incl'), (int, float)) or abs(cfg['incl'] - incl) > 1e-6:
            problems.append(f"incl={cfg.get('incl')}")
        if cfg.get('subsample_seed') != subsample_seed:
            problems.append(f"subsample_seed={cfg.get('subsample_seed')}")
        if (cfg.get('scheme') or {}) != (scheme or {}):
            problems.append('scheme differs')
        stored = cfg.get('bounds') or {}
        if set(stored) != set(bounds) or any(not (bounds[k][0] <= stored[k][0] <= stored[k][1] <= bounds[k][1])
                                             for k in bounds):
            problems.append('stored bounds not inside bounds_original')
        contexts = {json.dumps({k: r.get(k) for k in CONTEXT_KEYS}, sort_keys=True) for r in state.get('runs') or []}
        ctx = json.loads(next(iter(contexts))) if len(contexts) == 1 else None
        if ctx is None or any(v is None for v in ctx.values()):
            problems.append('runs without one complete evaluation context')
        if problems:
            raise ConfigError(f'{file}: incompatible prior state: ' + '; '.join(problems))
        if context is None:
            context = ctx
        elif ctx != context:
            raise ConfigError(f'{file}: evaluation context differs from the other prior states')
        sources.append(dict(name=name, file=os.path.abspath(file), sha256=hashlib.sha256(raw).hexdigest()))
        for record in state.get('evaluations', []):
            where = f"{name}:{record.get('id')}"
            if record.get('kind') == 'prior' or record.get('source') != ALPHA_PREFIX:
                continue
            params = _alpha_record_params(record)
            if params is None:
                skipped.append(f'{where} (no alpha)')
                continue
            if not in_box(params, box, tol=0):
                outside += 1
                continue
            status, penalty = record.get('status'), record.get('penalty')
            if status not in ('ok', 'rejected') or not isinstance(penalty, (int, float)):
                skipped.append(f'{where} ({status})')
                continue
            if any(same_params(p['params'], params) for p in priors):
                skipped.append(f'{where} (duplicate)')
                continue
            priors.append(dict(params=params, penalty=float(penalty), upsilon=record.get('upsilon'), status=status,
                               source=where))
    return priors, skipped, outside, context, sources


def read_prior_control(path, sources, priors, context):
    """--prior-control DIR: a finished control run (initial point 0 reproduced a prior evaluation:
    P exactly, Upsilon, identical ICs) whose report names one of the prior states and an ok record of
    it with the same parameters and penalty, in the prior evaluation context. Its harness sha is the
    one the priors may be combined with; the driver sha must be this file's."""
    file = os.path.join(path, STATE_NAME) if os.path.isdir(path) else path
    try:
        with open(file, 'rb') as stream:
            raw = stream.read()
        state = json.loads(raw)
    except (OSError, ValueError) as error:
        raise ConfigError(f'{file}: unreadable prior control state ({error})')
    cfg, control = state.get('config') or {}, state.get('control') or {}
    problems = []
    if state.get('status') != 'done' or control.get('status') != 'ok' or control.get('ic_identical') is not True:
        problems.append(f"status {state.get('status')!r}, control {control.get('status')!r}, "
                        f"ICs {control.get('ic_identical')!r} (need done, ok, True)")
    report_file = (cfg.get('control') or {}).get('file')
    try:
        with open(report_file) as stream:
            report = json.load(stream)
    except (OSError, TypeError, ValueError) as error:
        raise ConfigError(f'{file}: unreadable control report {report_file!r} ({error})')
    source = os.path.abspath(str(report.get('source')))
    prior_files = {s['file']: s['name'] for s in sources}
    record = next((r for r in state.get('evaluations', []) if r.get('id') == control.get('record_id')), None)
    target = f"{prior_files.get(source)}:{report.get('record_id')}"
    prior = next((p for p in priors if p['source'] == target), None)
    if source not in prior_files:
        problems.append(f'control source {source} is not one of the prior states')
    elif prior is None or prior['status'] != 'ok':
        problems.append(f'prior record {target} is not an ok prior in the box')
    elif record is None or not same_params(_alpha_record_params(record) or {}, prior['params']) \
            or record.get('penalty') != prior['penalty']:
        problems.append(f'control evaluation does not reproduce prior {target} (params/penalty)')
    runs = state.get('runs') or []
    shas = {(r.get('harness_sha256'), r.get('driver_sha256')) for r in runs}
    driver = rqp.sha256_file(__file__)
    if len(shas) != 1 or next(iter(shas))[1] != driver:
        problems.append('control runs not made by this driver (one harness/driver sha)')
    if any({k: r.get(k) for k in CONTEXT_KEYS if k != 'harness_sha256'}
           != {k: (context or {}).get(k) for k in CONTEXT_KEYS if k != 'harness_sha256'} for r in runs):
        problems.append('control evaluation context differs from the priors')
    if problems:
        raise ConfigError(f'{file}: prior control refused: ' + '; '.join(problems))
    return dict(file=os.path.abspath(file), sha256=hashlib.sha256(raw).hexdigest(), prior=target,
                penalty=prior['penalty'], harness_sha256=next(iter(shas))[0], driver_sha256=driver)


def read_initial_points(path, box, bounds, priors):
    if path is None:
        return [], None
    try:
        with open(path, 'rb') as stream:
            raw = stream.read()
        lines = raw.decode('utf-8').splitlines()
    except (OSError, UnicodeError) as error:
        raise ConfigError(f'{path}: unreadable initial points ({error})')
    points = []
    for number, line in enumerate(lines, 1):
        tokens = line.partition('#')[0].split()
        if not tokens:
            continue
        where = f'{path}:{number}'
        names = names_of(box)
        if len(tokens) != len(names):
            raise ConfigError(f'{where}: expected {"four" if len(names) == 4 else "five"} coordinates: '
                              + ' '.join(names))
        try:
            params = dict(zip(names, map(float, tokens)))
        except ValueError:
            raise ConfigError(f'{where}: initial coordinates must be numeric')
        if not all(math.isfinite(v) for v in params.values()):
            raise ConfigError(f'{where}: initial coordinates must be finite')
        if not in_box(params, bounds, tol=0):
            raise ConfigError(f'{where}: initial point outside bounds_original'
                              + (' or the alpha range' if ALPHA in names else ''))
        if not in_box(params, box, tol=0):
            raise ConfigError(f'{where}: initial point outside --box')
        if any(same_params(params, p) for p in points):
            raise ConfigError(f'{where}: duplicate initial point')
        if any(same_params(params, p['params']) for p in priors):
            raise ConfigError(f'{where}: initial point duplicates a prior observation')
        points.append(params)
    if not points:
        raise ConfigError(f'{path}: no points in --initial-points')
    return points, dict(name=os.path.basename(path), file=os.path.abspath(path), sha256=hashlib.sha256(raw).hexdigest())


def alpha_options(args):
    """Config entries of the free-alpha mode ({} otherwise, so old states stay resumable)."""
    fit_alpha = getattr(args, 'fit_alpha', False)
    components = getattr(args, 'pca_components', None)
    if not fit_alpha:
        if components is not None:
            raise ConfigError('--pca-components needs --fit-alpha')
        return {}
    if components is None:
        components = ALPHA_COMPONENTS
    if components != ALPHA_COMPONENTS:
        raise ConfigError(f'--fit-alpha: --pca-components must be {ALPHA_COMPONENTS} (five parameters -> four)')
    return dict(ALPHA_DEFAULTS, fit_alpha=True, pca_components=components)


def scheme_options(args):
    """Config entry `scheme` of the new data scheme ({} without any of its options, so old
    states stay resumable). In the sky-plane modes the driver's own library capture holds the
    unfolded matrices: libraries come only from the harness (--save-all-libraries)."""
    flags = {k: getattr(args, k, None) for k in HARNESS_FLAGS}
    flags = {k: v for k, v in flags.items() if v is not None}
    int_time = getattr(args, 'int_time', None)
    save_all = bool(getattr(args, 'save_all_libraries', False))
    if not flags and int_time is None and not save_all:
        return {}
    data_sym = flags.get('data_sym', 'legacy')
    if data_sym != 'legacy' and 'model_sym' not in flags:
        raise ConfigError(f'--data-sym {data_sym} needs --model-sym t|a|n')
    if data_sym == 'legacy' and any(k in flags for k in ('model_sym', 'n_apertures', 'rings', 'r_max')):
        raise ConfigError('--model-sym/--n-apertures/--rings/--r-max need --data-sym none|point|bi')
    if data_sym == 'legacy' and flags.get('velocity_errors') == 'mixture':
        raise ConfigError('--velocity-errors mixture needs --data-sym none|point|bi')
    if int_time is not None and not (math.isfinite(int_time) and int_time > 0):
        raise ConfigError('--int-time must be a positive number of Tcirc')
    if (save_all or data_sym != 'legacy') and getattr(args, 'shared_orblib', None) is not None:
        raise ConfigError('--shared-orblib: with --save-all-libraries or --data-sym none|point|bi the harness '
                          'writes the libraries into --orblib-dir (the driver capture holds unfolded matrices)')
    harness = []
    for k in HARNESS_FLAGS:
        if k in flags:
            harness += ['--' + k.replace('_', '-'), str(flags[k])]
    if save_all:
        harness.append('--save-orblib')
    return dict(flags, int_time=HARNESS_INT_TIME if int_time is None else float(int_time), save_all=save_all,
                velocity_errors=flags.get('velocity_errors', 'none' if data_sym == 'legacy' else 'mixture'),
                harness_args=harness)


def read_control(args, scheme, initial):
    """Seed-42 control of initial point 0 from a report_pair.json-like report: its point
    `--control-point` must have the same coordinates (alpha 2.0 if the report has none), IC
    seed, subsample seed and intTime; the first evaluation must reproduce its fit."""
    path = getattr(args, 'control_report', None)
    if path is None:
        if getattr(args, 'control_point', None) is not None:
            raise ConfigError('--control-point needs --control-report')
        return None
    point = getattr(args, 'control_point', None)
    if point is None:
        raise ConfigError('--control-report needs --control-point NAME')
    if not initial:
        raise ConfigError('--control-report needs --initial-points (initial point 0 is the control)')
    try:
        with open(path, 'rb') as stream:
            raw = stream.read()
        report = json.loads(raw)
    except (OSError, ValueError) as error:
        raise ConfigError(f'{path}: unreadable control report ({error})')
    mode = (scheme or {}).get('velocity_errors', 'none')
    entry = (report.get('points') or {}).get(point)
    fit = ((entry or {}).get('fits') or {}).get(mode)
    if not fit or entry.get('params') is None:
        raise ConfigError(f'{path}: no {mode!r} fit of point {point!r}')
    problems = []
    if report.get('ic_seed') != DEFAULTS['opt_seed']:
        problems.append(f"ic_seed {report.get('ic_seed')!r} != {DEFAULTS['opt_seed']}")
    if report.get('subsample_seed') != args.subsample_seed:
        problems.append(f"subsample_seed {report.get('subsample_seed')!r} != {args.subsample_seed}")
    int_time = (scheme or {}).get('int_time', HARNESS_INT_TIME)
    if not isinstance(report.get('int_time'), (int, float)) or float(report['int_time']) != int_time:
        problems.append(f"int_time {report.get('int_time')!r} != {int_time:g}")
    params = dict(entry['params'])
    if ALPHA in initial[0]:
        params.setdefault(ALPHA, CONTROL_ALPHA)
    if set(params) != set(initial[0]) or any(float(params[k]) != initial[0][k] for k in initial[0]):
        problems.append(f'initial point 0 {initial[0]} differs from the control parameters {params}')
    if problems:
        raise ConfigError(f'{path}: control report does not match: ' + '; '.join(problems))
    return dict(file=os.path.abspath(path), sha256=hashlib.sha256(raw).hexdigest(), point=point, mode=mode,
                penalty=float(fit['penalty']), upsilon=float(fit['upsilon']), geom_hash=report.get('geom_hash'),
                library=entry.get('library'))


def build_config(args, bounds):
    options = alpha_options(args)
    prior_control_path = getattr(args, 'prior_control', None)
    if prior_control_path and not (options and args.prior_states):
        raise ConfigError('--prior-control needs --fit-alpha and --prior-states')
    bounds = search_bounds(bounds, bool(options))
    box = parse_box(args.box, bounds)
    budget = DEFAULTS['budget'] if args.budget is None else args.budget
    if budget < 1:
        raise ConfigError('--budget must be >= 1')
    if not 0 <= args.n_sobol <= budget:
        raise ConfigError('--n-sobol must be between 0 and --budget')
    scheme = scheme_options(args)
    if options:
        priors, skipped, outside, context, sources = read_alpha_prior_states(
            args.prior_states or [], box, bounds, args.incl, args.subsample_seed, scheme)
    else:
        priors, skipped, outside, context, sources = read_prior_states(args.prior_states or [], box, bounds, args.incl)
    if prior_control_path:
        options['prior_control'] = read_prior_control(prior_control_path, sources, priors, context)
    initial, initial_source = read_initial_points(args.initial_points, box, bounds, priors)
    if len(initial) + args.n_sobol > budget:
        raise ConfigError('initial points + --n-sobol must not exceed --budget')
    control = read_control(args, scheme, initial)
    if scheme:
        options['scheme'] = scheme
    if control:
        options['control'] = control
    weight_temp = getattr(args, 'weight_temp', None)
    if weight_temp is not None:
        if not (math.isfinite(weight_temp) and weight_temp > 0):
            raise ConfigError('--weight-temp must be positive')
        options['weight_temp'] = float(weight_temp)
    return dict(DEFAULTS, incl=float(args.incl), pot='l24', box=box, bounds={k: list(v) for k, v in bounds.items()},
                budget=budget, n_sobol=args.n_sobol, sobol_seed=args.sobol_seed, subsample_seed=args.subsample_seed,
                priors=priors, prior_skipped=skipped, prior_outside=outside, prior_context=context,
                prior_sources=sources, initial_points=initial, initial_source=initial_source, **options)


def check_prior_context(config, live):
    """Priors are usable only with the evaluation context they were computed in."""
    context = config.get('prior_context')
    if not context:
        return
    differ = sorted(k for k in CONTEXT_KEYS if k in live and live[k] != context.get(k))
    if differ == ['harness_sha256'] and (config.get('prior_control') or {}).get('harness_sha256') == live[differ[0]]:
        return          # the harness changed, but the control run of this harness reproduced a prior
    if differ:
        raise ConfigError('prior states were computed in another evaluation context: ' + ', '.join(
            f'{k} {context.get(k)} != {live[k]}' for k in differ))


def identity(config):
    result = {k: v for k, v in config.items() if k != 'budget'}
    result.setdefault('initial_points', [])
    result.setdefault('initial_source', None)
    return result


# --------------------------------------------------------------------------
# PCA basis and box constraints (numpy, imported lazily)
# --------------------------------------------------------------------------
def adaptive_cutoff(penalties, target_fraction, min_points, cutoff_start):
    """Port of the harness's adaptive_penalty_cutoff."""
    penalties = sorted(penalties)
    n = len(penalties)
    if n <= min_points:
        return penalties[-1]
    cutoff = penalties[min(n, max(min_points, math.ceil(target_fraction * n))) - 1]
    if cutoff > cutoff_start and sum(p <= cutoff_start for p in penalties) >= min_points:
        cutoff = cutoff_start
    if sum(p <= cutoff for p in penalties) < min_points:
        cutoff = penalties[min_points - 1]
    return cutoff


def fit_basis(records, config, at):
    """Full-rank weighted PCA of the ok points over the free parameters, as in the harness.
    With config['pca_components'] = k < d (free-alpha mode) only the first k components
    are searched; the dropped ones are pinned at the coordinates of the best ok point
    (`anchor`), so the searched k-dimensional affine plane always contains it. A
    degenerate basis or alpha (almost) only in the dropped direction stops the run."""
    import numpy
    free = free_index(config['box'])
    x_fixed = box_x(config['box'])[0]
    lo, hi = (numpy.array(v)[free] for v in box_x(config['box']))
    d = len(free)
    ok = [r for r in records if r['status'] == 'ok']
    if len(ok) >= 2:
        P = numpy.array([r['penalty'] for r in ok])
        X = numpy.array([to_x(r['params']) for r in ok])[:, free]
        cutoff = adaptive_cutoff(P.tolist(), config['target_fraction'], config['min_good'], config['cutoff_start'])
        good = P <= cutoff
        Xg, Pg = X[good], P[good]
        weights = numpy.exp(-(Pg - Pg.min()) / config['weight_temp'])
        mean = numpy.average(Xg, weights=weights, axis=0)
        std = numpy.sqrt(numpy.average((Xg - mean) ** 2, weights=weights, axis=0))
        std = numpy.maximum(std, config['std_floor_frac'] * (hi - lo))
        scaled = (Xg - mean) / std
        center = scaled.mean(axis=0)
        _, singular, components = numpy.linalg.svd(scaled - center, full_matrices=True)
        variance = numpy.zeros(d)
        variance[:len(singular)] = singular ** 2
        n_good = int(good.sum())
    else:
        cutoff, n_good = None, len(ok)
        mean, std = (lo + hi) / 2, hi - lo
        center, components, variance = numpy.zeros(d), numpy.eye(d), numpy.zeros(d)
    rows = numpy.arange(d)
    sign = numpy.sign(components[rows, numpy.argmax(numpy.abs(components), axis=1)])
    components = components * numpy.where(sign == 0, 1.0, sign)[:, None]
    explained = variance / variance.sum() if variance.sum() > 0 else numpy.full(d, 1.0 / d)
    k = config.get('pca_components', d)
    reduced = {}
    if k < d:
        if len(ok) < 2:
            raise RunFailed(f'PCA {d}->{k}: fewer than two successful evaluations to build the basis')
        if not variance[k - 1] > config['min_variance_frac'] * variance.sum():
            raise RunFailed(f'PCA {d}->{k}: degenerate basis (component {k} carries no variance; '
                            f'{n_good} good points); state kept, run stopped')
        best = min(ok, key=lambda r: r['penalty'])
        dropped = components[k:]
        anchor = dropped @ ((numpy.array(to_x(best['params']))[free] - mean) / std - center)
        residual = (scaled - center) @ dropped.T - anchor
        reduced = dict(n_components=k, dropped=dropped.tolist(), anchor=anchor.tolist(), anchor_id=best.get('id'),
                       dropped_explained=float(explained[k:].sum()),
                       drop_residual_rms=float(numpy.sqrt(numpy.mean(residual ** 2))))
        if ALPHA in config['box']:
            loading = float(numpy.linalg.norm(components[:k, free.index(len(NAMES))]))
            reduced['alpha_loading'] = loading
            if loading < config['min_alpha_loading']:
                raise RunFailed(f'PCA {d}->{k}: alpha loading on the kept components {loading:.3g} < '
                                f"{config['min_alpha_loading']} (alpha would stay fixed); state kept, run stopped")
        components = components[:k]
    corners = numpy.array(list(itertools.product(*zip(lo, hi))))
    Z = ((corners - mean) / std - center) @ components.T
    return dict(at=at, n_points=len(ok), n_good=n_good, cutoff=None if cutoff is None else float(cutoff),
                mean=mean.tolist(), std=std.tolist(), center=center.tolist(), components=components.tolist(),
                explained=explained.tolist(), zlo=Z.min(axis=0).tolist(), zhi=Z.max(axis=0).tolist(),
                free=free, x_fixed=x_fixed, **reduced)


def _arrays(basis):
    """Stored bases of all-free searches (before fixed parameters) have no free/x_fixed keys;
    reduced bases (free-alpha mode) shift the plane by the pinned dropped components."""
    import numpy
    a = {k: numpy.array(basis[k]) for k in ('mean', 'std', 'center', 'components', 'zlo', 'zhi')}
    a['free'] = basis.get('free', list(range(len(NAMES))))
    a['x_fixed'] = numpy.array(basis.get('x_fixed', [0.0] * len(NAMES)), dtype=float)
    a['shift'] = (a['center'] + numpy.array(basis['anchor']) @ numpy.array(basis['dropped'])
                  if basis.get('dropped') else a['center'])
    return a


def to_u(params, basis):
    """Physical parameters -> normalised PCA coordinates ([0,1]^d = PCA box of the local box)."""
    import numpy
    a = _arrays(basis)
    z = ((numpy.array(to_x(params))[a['free']] - a['mean']) / a['std'] - a['center']) @ a['components'].T
    return ((z - a['zlo']) / (a['zhi'] - a['zlo'])).tolist()


def x_from_u(u, basis):
    """Normalised PCA coordinates -> full x; fixed parameters take their box value."""
    import numpy
    a = _arrays(basis)
    z = a['zlo'] + numpy.asarray(u, dtype=float) * (a['zhi'] - a['zlo'])
    x = a['x_fixed'].copy()
    x[a['free']] = a['mean'] + a['std'] * (z @ a['components'] + a['shift'])
    return x.tolist()


def box_constraints(basis, box):
    """Rows A, rhs b with A u >= b  <=>  the point lies in the local box (x linear in u)."""
    import numpy
    a = _arrays(basis)
    lo, hi = (numpy.array(v)[a['free']] for v in box_x(box))
    M = ((a['zhi'] - a['zlo'])[:, None] * a['components']) * a['std'][None, :]
    offset = a['mean'] + a['std'] * (a['zlo'] @ a['components'] + a['shift'])
    return numpy.vstack([M.T, -M.T]).tolist(), numpy.concatenate([lo - offset, offset - hi]).tolist()


def feasible(u, A, b, lo, hi, tol=1e-9):
    import numpy
    u = numpy.asarray(u, dtype=float)
    return bool(numpy.all(u >= numpy.asarray(lo) - tol) and numpy.all(u <= numpy.asarray(hi) + tol)
                and numpy.all(numpy.asarray(A) @ u >= numpy.asarray(b) - tol * numpy.maximum(1.0, numpy.abs(b))))


def feasible_point(target, A, b, lo, hi, seed, fallback):
    """Feasible point of the trust region nearest to `target` among uniform samples; `fallback` if none."""
    import numpy
    rng = numpy.random.default_rng(seed)
    lo, hi, A, b = (numpy.asarray(v, dtype=float) for v in (lo, hi, A, b))
    target = numpy.asarray(target, dtype=float)
    for _ in range(20):
        U = lo + rng.random((4096, len(lo))) * (hi - lo)
        ok = numpy.all(U @ A.T >= b - 1e-9 * numpy.maximum(1.0, numpy.abs(b)), axis=1)
        if ok.any():
            U = U[ok]
            return U[numpy.argmin(numpy.sum((U - target) ** 2, axis=1))].tolist()
    return list(fallback)


# --------------------------------------------------------------------------
# Default numerical back-ends (torch/BoTorch only on the run host)
# --------------------------------------------------------------------------
def sobol_points(n, seed, d=len(NAMES)):
    import warnings
    from scipy.stats import qmc
    if n <= 0:
        return []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return qmc.Sobol(d=d, scramble=True, seed=seed).random(n).tolist()


def propose_bo(points, values, center, lo, hi, A, b, seed):
    """qLogNEI in the trust region ∩ local box (linear constraints); GP on y = -log(penalty).
    None => the caller falls back to a feasible random point."""
    if len(points) < 3:
        return None
    try:
        import torch
        from botorch.acquisition.logei import qLogNoisyExpectedImprovement
        from botorch.fit import fit_gpytorch_mll
        from botorch.models import SingleTaskGP
        from botorch.models.transforms.input import Normalize
        from botorch.models.transforms.outcome import Standardize
        from botorch.optim import optimize_acqf
        from gpytorch.constraints import GreaterThan
        from gpytorch.likelihoods import GaussianLikelihood
        from gpytorch.mlls import ExactMarginalLogLikelihood
        torch.manual_seed(seed)
        dtype = torch.double
        X = torch.tensor(points, dtype=dtype)
        Y = -torch.log(torch.tensor(values, dtype=dtype)).unsqueeze(-1)
        d = len(lo)
        unit = torch.tensor([[0.0] * d, [1.0] * d], dtype=dtype)
        model = SingleTaskGP(X, Y, likelihood=GaussianLikelihood(noise_constraint=GreaterThan(1e-6)),
                             input_transform=Normalize(d=d, bounds=unit),
                             outcome_transform=Standardize(m=1))
        fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
        acqf = qLogNoisyExpectedImprovement(model=model, X_baseline=X, prune_baseline=True)
        index = torch.arange(d)
        constraints = [(index, torch.tensor(row, dtype=dtype), float(rhs)) for row, rhs in zip(A, b)]
        candidate, _ = optimize_acqf(acq_function=acqf, bounds=torch.tensor([lo, hi], dtype=dtype), q=1,
                                     num_restarts=10, raw_samples=2048, inequality_constraints=constraints)
        return [float(v) for v in candidate[0]]
    except Exception as error:
        print(f'[localpca] BO proposal failed ({error!r}); feasible random point in the trust region', flush=True)
        return None


def self_test(box, proposer=propose_bo, n=30, seed=1, options=None):
    """Constrained proposal on a synthetic objective (no AGAMA): the run host's BoTorch must
    return a feasible acquisition point, otherwise the search would degrade to random points.
    `options` = alpha_options(args) checks the reduced 5->4 basis of the free-alpha mode."""
    import random
    rng = random.Random(seed)
    lo, hi = box_x(box)
    target = [a + 0.3 * (c - a) for a, c in zip(lo, hi)]
    records = []
    for _ in range(n):
        x = [rng.uniform(a, c) for a, c in zip(lo, hi)]
        penalty = 1.5 + sum(((v - t) / (c - a)) ** 2 for v, t, a, c in zip(x, target, lo, hi) if c > a)
        records.append(dict(params=from_x(x), status='ok', penalty=penalty))
    config = dict(DEFAULTS, box=box, **(options or {}))
    basis = fit_basis(records, config, 0)
    A, b = box_constraints(basis, box)
    best = min(records, key=lambda r: r['penalty'])
    center = to_u(best['params'], basis)
    tr_lo = [max(0.0, c - 0.3) for c in center]
    tr_hi = [min(1.0, c + 0.3) for c in center]
    u = proposer([to_u(r['params'], basis) for r in records], [r['penalty'] for r in records],
                 center, tr_lo, tr_hi, A, b, seed)
    ok = u is not None and feasible(u, A, b, tr_lo, tr_hi)
    return ok, (None if u is None else clip_to_box(from_x(x_from_u(u, basis)), box))


def library_ic_identical(record, control):
    """True if the library saved by the control evaluation has the ICs of the control's
    reference library; otherwise a description. None when the report names no library."""
    import numpy
    if not control.get('library'):
        return None
    library = record.get('library') or {}
    if not library.get('name') or not library.get('dir'):
        return f"no saved library ({library.get('skipped')})"
    paths = (os.path.join(library['dir'], library['name']), control['library'])
    try:
        mine, reference = (numpy.asarray(numpy.load(p)['ic']) for p in paths)
    except (OSError, KeyError, ValueError) as error:
        return f'unreadable ICs ({error})'
    if mine.shape != reference.shape:
        return f'IC shapes {mine.shape} != {reference.shape}'
    return True if numpy.array_equal(mine, reference) else f'ICs differ (max |d| {float(numpy.abs(mine - reference).max())})'


# --------------------------------------------------------------------------
# Search driver (back-ends injected: tests run it without AGAMA/torch)
# --------------------------------------------------------------------------
class Search:
    def __init__(self, config, state_dir, evaluator, proposer=propose_bo, sobol=sobol_points, log=print,
                 max_failures=5, ic_check=library_ic_identical):
        self.cfg = config
        self.state_dir = state_dir
        self.path = os.path.join(state_dir, STATE_NAME)
        self.table = os.path.join(state_dir, TABLE_NAME)
        self.evaluator = evaluator
        self.proposer = proposer
        self.sobol = sobol
        self.ic_check = ic_check
        self.log = log
        self.max_failures = max_failures
        self.failures = 0
        self.state = None

    # ---- state -----------------------------------------------------------
    def open(self, resume, run_info=None):
        os.makedirs(self.state_dir, exist_ok=True)
        if os.path.exists(self.path):
            if not resume:
                raise ConfigError(f'{self.path} exists: pass --resume or choose another --state-dir')
            with open(self.path) as stream:
                self.state = json.load(stream)
            self._check(self.state['config'])
        else:
            if resume:
                raise ConfigError(f'--resume: no {self.path}')
            self.state = dict(version=1, config=self.cfg, config_hash=rqp.config_hash(self.cfg), created=rqp.now(),
                              status='running', evaluations=[], bases=[], duplicates=0, dup_run=0,
                              tr=dict(length=self.cfg['tr_init'], succ=0, fail=0, restarts=0), runs=[])
            for prior in self.cfg['priors']:
                self._append(dict(prior, kind='prior', seed=None, finished=None))
        if run_info:
            self.state['runs'].append(dict(run_info, started=rqp.now()))
        self.state['status'] = 'running'
        self.save()

    def _check(self, stored):
        mine, theirs = identity(self.cfg), identity(stored)
        differ = sorted(k for k in set(mine) | set(theirs)
                        if json.dumps(mine.get(k), sort_keys=True) != json.dumps(theirs.get(k), sort_keys=True))
        if differ:
            raise ConfigError(f'configuration differs from the state file: {", ".join(differ)}')
        if self.cfg['budget'] < stored['budget']:
            raise ConfigError(f"--budget {self.cfg['budget']} < stored {stored['budget']}: the budget can only grow")
        if self.cfg['budget'] > stored['budget']:
            self.log(f"[localpca] budget extended: {stored['budget']} -> {self.cfg['budget']}")
        self.state['config'], self.state['config_hash'] = self.cfg, rqp.config_hash(self.cfg)

    def save(self):
        self.state['updated'] = rqp.now()
        rqp.atomic_json(self.path, self.state)

    def _append(self, record):
        record['id'] = len(self.state['evaluations'])
        self.state['evaluations'].append(record)
        new = not os.path.exists(self.table)
        columns = table_columns(self.cfg)
        with open(self.table, 'a') as stream:
            if new:
                stream.write('\t'.join(columns) + '\n')
            flat = dict(record, **record['params'])
            flat['library'] = (record.get('library') or {}).get('name') or (record.get('library') or {}).get('skipped')
            stream.write('\t'.join('' if flat.get(k) is None else str(flat.get(k)) for k in columns) + '\n')
        return record

    # ---- queries ---------------------------------------------------------
    def new_records(self):
        return [r for r in self.state['evaluations'] if r['kind'] != 'prior']

    def best(self):
        ok = [r for r in self.state['evaluations'] if r['status'] == 'ok']
        return min(ok, key=lambda r: r['penalty']) if ok else None

    def gp_records(self):
        return [r for r in self.state['evaluations'] if r['status'] in ('ok', 'rejected')]

    # ---- evaluation ------------------------------------------------------
    def evaluate(self, params, kind, extra=None):
        meta = dict(id=len(self.state['evaluations']), branch=None, kind=kind)
        self.log(f'[localpca] eval {meta["id"]}: {kind} '
                 + ' '.join(f'{k}={params[k]:.6g}' for k in names_of(params)))
        result = self.evaluator(params['Q'], dict(params), self.cfg['opt_seed'], meta)
        record = dict(params=dict(params), kind=kind, seed=self.cfg['opt_seed'],
                      status=result.get('status', 'failed'), penalty=result.get('penalty'),
                      upsilon=result.get('upsilon'), wall_s=result.get('wall_s'), orbit_s=result.get('orbit_s'),
                      library=result.get('library'), error=result.get('error'), source=prefix_of(self.cfg),
                      finished=rqp.now(), **(extra or {}))
        if record['status'] == 'ok' and not (record['penalty'] and record['penalty'] > 0):
            record['status'] = 'failed'
        if record['status'] == 'rejected' and not rqp.is_rejected_value(record['penalty']):
            record['status'] = 'failed'
        self.failures = 0 if record['status'] in ('ok', 'rejected') else self.failures + 1
        return record

    def _record(self, record):
        self._append(record)
        self.save()
        self.log(f'[localpca]   → status={record["status"]} penalty={record["penalty"]} '
                 f'upsilon={record["upsilon"]} library={record.get("library")}')
        if self.failures >= self.max_failures:
            raise RunFailed(f'{self.failures} consecutive failed evaluations')
        return record

    # ---- schedule --------------------------------------------------------
    def check_control(self):
        """Initial point 0 must reproduce the control report (penalty exactly, Upsilon to
        CONTROL_UPSILON_TOL, identical ICs); otherwise the run stops with the state kept."""
        control = self.cfg.get('control')
        if not control or (self.state.get('control') or {}).get('status') == 'ok':
            return
        record = next((r for r in self.state['evaluations']
                       if r['kind'] == 'initial' and r.get('initial_index') == 0), None)
        if record is None:
            return
        problems = []
        if record['status'] != 'ok' or record['penalty'] != control['penalty']:
            problems.append(f"penalty {record['penalty']!r} ({record['status']}) != {control['penalty']!r}")
        if record['upsilon'] is None or abs(record['upsilon'] - control['upsilon']) > CONTROL_UPSILON_TOL:
            problems.append(f"Upsilon {record['upsilon']!r} != {control['upsilon']!r}")
        ic = self.ic_check(record, control) if record['status'] == 'ok' else None
        if ic is not None and ic is not True:
            problems.append(f'ICs: {ic}')
        self.state['control'] = dict(status='failed' if problems else 'ok', record_id=record['id'],
                                     ic_identical=ic, problems=problems, checked=rqp.now())
        self.save()
        self.log(f"[localpca] control {control['point']} ({control['mode']}): "
                 + ('; '.join(problems) if problems else f"ok, P={record['penalty']!r}, ICs {ic}"))
        if problems:
            raise RunFailed('control failed: ' + '; '.join(problems))

    def run(self):
        self.check_control()
        self.initial_stage()
        self.sobol_stage()
        while len(self.new_records()) < self.cfg['budget']:
            if self.state['dup_run'] >= self.cfg['max_dup_run']:
                self.state['status'] = 'stalled'
                self.save()
                self.log(f"[localpca] {self.state['dup_run']} duplicate proposals in a row: stopped")
                return
            self.step()
        self.state['status'] = 'done'
        self.save()

    def initial_stage(self):
        for j, params in enumerate(self.cfg.get('initial_points', [])):
            if len(self.new_records()) >= self.cfg['budget']:
                return
            if any(r['kind'] == 'initial' and r.get('initial_index') == j for r in self.state['evaluations']):
                continue
            self._record(self.evaluate(params, 'initial', extra=dict(initial_index=j)))
            if j == 0:
                self.check_control()

    def sobol_stage(self):
        lo, hi = box_x(self.cfg['box'])
        free = free_index(self.cfg['box'])
        for j, s in enumerate(self.sobol(self.cfg['n_sobol'], self.cfg['sobol_seed'], len(free))):
            if len(self.new_records()) >= self.cfg['budget']:
                return
            if any(r['kind'] == 'sobol' and r.get('sobol_index') == j for r in self.state['evaluations']):
                continue
            x = list(lo)
            for i, t in zip(free, s):
                x[i] = lo[i] + t * (hi[i] - lo[i])
            params = clip_to_box(from_x(x), self.cfg['box'])
            self._record(self.evaluate(params, 'sobol', extra=dict(sobol_index=j)))

    def basis(self):
        current = self.state['bases'][-1] if self.state['bases'] else None
        n_new = len(self.new_records())
        if current is None or n_new - current['at'] >= self.cfg['refit_every']:
            current = fit_basis(self.state['evaluations'], self.cfg, n_new)
            self.state['bases'].append(current)
            self.save()
            self.log(f"[localpca] PCA basis {len(self.state['bases']) - 1} at {n_new} new evaluations: "
                     f"{current['n_good']} good points, explained "
                     + ', '.join(f'{v:.3f}' for v in current['explained'])
                     + _fmt_reduced(current))
        return current

    def step(self):
        best = self.best()
        if best is None:
            raise RunFailed('no successful evaluation to centre the trust region')
        basis = self.basis()
        box, tr = self.cfg['box'], self.state['tr']
        A, b = box_constraints(basis, box)
        records = self.gp_records()
        center = to_u(best['params'], basis)
        lo = [max(0.0, c - tr['length'] / 2) for c in center]
        hi = [min(1.0, c + tr['length'] / 2) for c in center]
        n_new = len(self.new_records())
        seed = (self.cfg['sobol_seed'] + 17 * n_new + self.state['duplicates']) % (2 ** 31)
        u = self.proposer([to_u(r['params'], basis) for r in records],
                          [min(r['penalty'], rsm.FAILED_PENALTY) for r in records], center, lo, hi, A, b, seed)
        proposal = 'acquisition'
        if u is None or not feasible(u, A, b, lo, hi):
            proposal = 'fallback' if u is None else 'projected'
            u = feasible_point(center if u is None else u, A, b, lo, hi, seed, center)
        params = clip_to_box(from_x(x_from_u(u, basis)), box)
        if any(box_distance(params, r['params'], box) < self.cfg['dup_tol'] for r in self.state['evaluations']):
            self.state['duplicates'] += 1
            self.state['dup_run'] += 1
            self.update_tr(False)
            self.save()
            return
        self.state['dup_run'] = 0
        record = self._record(self.evaluate(params, 'bo', extra=dict(tr_length=tr['length'], proposal=proposal,
                                                                      basis=len(self.state['bases']) - 1)))
        self.update_tr(record['status'] == 'ok'
                       and record['penalty'] < best['penalty'] * (1 - self.cfg['improve_rel']))
        self.save()

    def update_tr(self, improved):
        tr = self.state['tr']
        if improved:
            tr['succ'], tr['fail'] = tr['succ'] + 1, 0
        else:
            tr['succ'], tr['fail'] = 0, tr['fail'] + 1
        if tr['succ'] >= self.cfg['success_tol']:
            tr['length'], tr['succ'] = min(2 * tr['length'], self.cfg['tr_max']), 0
        if tr['fail'] >= self.cfg['failure_tol']:
            tr['length'], tr['fail'] = tr['length'] / 2, 0
        if tr['length'] < self.cfg['tr_min']:
            tr['length'], tr['restarts'] = self.cfg['tr_init'], tr['restarts'] + 1
            self.log(f"[localpca] trust region collapsed: restart {tr['restarts']} around the best point")


# --------------------------------------------------------------------------
# Summary (standard library only)
# --------------------------------------------------------------------------
REDUCED_KEYS = ('n_components', 'anchor_id', 'dropped_explained', 'drop_residual_rms', 'alpha_loading')


def _fmt_reduced(basis):
    if 'n_components' not in basis:
        return ''
    text = (f"; kept {basis['n_components']} of {len(basis['explained'])} components, dropped explained "
            f"{basis['dropped_explained']:.3f} pinned at id {basis['anchor_id']}, residual rms "
            f"{basis['drop_residual_rms']:.3g}")
    if 'alpha_loading' in basis:
        text += f", alpha loading {basis['alpha_loading']:.3f}"
    return text


def _edges(params, limits, rel=1e-3):
    hits = []
    for k in names_of(params):
        if k not in limits:
            continue
        lo, hi = limits[k]
        if hi <= lo:
            continue
        if k in LOG_NAMES:
            lo, hi, value = math.log10(lo), math.log10(hi), math.log10(params[k])
        else:
            value = params[k]
        width = hi - lo
        if value <= lo + rel * width:
            hits.append(f'{k}=lo')
        elif value >= hi - rel * width:
            hits.append(f'{k}=hi')
    return hits


def _point(record, cfg):
    if record is None:
        return None
    upsilon = record.get('upsilon')
    return dict(id=record['id'], kind=record['kind'], source=record.get('source'), penalty=record['penalty'],
                upsilon=upsilon, params=record['params'],
                rho0_upsilon=record['params']['rho0'] * upsilon if upsilon else None,
                box_edges=_edges(record['params'], cfg['box']), bounds_edges=_edges(record['params'], cfg['bounds']))


def summarize(state):
    cfg, evaluations = state['config'], state['evaluations']
    ok = sorted((r for r in evaluations if r['status'] == 'ok'), key=lambda r: r['penalty'])
    new = [r for r in evaluations if r['kind'] != 'prior']
    best = ok[0] if ok else None
    best_prior = next((r for r in ok if r['kind'] == 'prior'), None)
    best_new = next((r for r in ok if r['kind'] != 'prior'), None)
    near = {}
    for delta in (0.25, 0.5):
        rows = [r for r in ok if best and r['penalty'] <= best['penalty'] + delta]
        counts = {}
        for r in rows:
            for edge in _edges(r['params'], cfg['box']):
                counts[edge] = counts.get(edge, 0) + 1
        near[str(delta)] = dict(n=len(rows), box_edges=counts)
    extra = {}
    if cfg.get('fit_alpha'):
        alphas = [r['params'][ALPHA] for r in new if r['status'] == 'ok']
        extra['alpha_explored'] = dict(n=len(alphas), min=min(alphas, default=None), max=max(alphas, default=None))
        extra['pca'] = f"{searched_components(cfg)} of {len(free_names(cfg['box']))} components"
    if cfg.get('scheme'):
        extra['scheme'] = {k: v for k, v in cfg['scheme'].items() if k != 'harness_args'}
        extra['weight_temp'] = cfg['weight_temp']
    if cfg.get('control'):
        extra['control'] = dict(state.get('control') or dict(status='pending'), point=cfg['control']['point'],
                                penalty=cfg['control']['penalty'], upsilon=cfg['control']['upsilon'])
    return dict(status=state.get('status'), updated=state.get('updated'), opt_seed=cfg['opt_seed'], box=cfg['box'],
                fixed=fixed_params(cfg['box']), budget=cfg['budget'], n_new=len(new), n_priors=len(evaluations) - len(new),
                evaluation_kinds={k: sum(r['kind'] == k for r in new) for k in ('initial', 'sobol', 'bo')},
                n_failed=sum(1 for r in new if r['status'] == 'failed'),
                n_rejected=sum(1 for r in new if r['status'] == 'rejected'),
                libraries_saved=sum(1 for r in new if (r.get('library') or {}).get('name')),
                duplicates=state.get('duplicates', 0), tr=state.get('tr'),
                proposals={k: sum(1 for r in new if r.get('proposal') == k)
                           for k in ('acquisition', 'projected', 'fallback')},
                best=_point(best, cfg), best_prior=_point(best_prior, cfg), best_new=_point(best_new, cfg),
                improvement=(best_prior['penalty'] - best_new['penalty']) if best_prior and best_new else None,
                near_best=near, top=[_point(r, cfg) for r in ok[:10]],
                bases=[dict(at=b['at'], n_good=b['n_good'], cutoff=b['cutoff'], explained=b['explained'],
                            components=b['components'], **{k: b[k] for k in REDUCED_KEYS + ('dropped',) if k in b})
                       for b in state.get('bases', [])],
                note='one IC realisation (seed %d); penalty is not chi^2; differences between distant '
                     'parameters carry the realisation scatter of two independent evaluations' % cfg['opt_seed']
                     + ('; free alpha: the search covers the visited %s-dimensional planes of the PCA, '
                        'not a proven %s-dimensional minimum' % (searched_components(cfg), len(free_names(cfg['box'])))
                        if cfg.get('fit_alpha') and searched_components(cfg) < len(free_names(cfg['box'])) else ''),
                **extra)


def _fmt_point(label, point):
    if not point:
        return [f'  {label}: -']
    p = point['params']
    return [f"  {label}: P={point['penalty']:.6f} ({point['kind']}, id {point['id']}, {point['source']}) "
            f"Q={p['Q']:.6g} gh={p['gh']:.6g} rh={p['rh']:.6g} rho0={p['rho0']:.6g} "
            + (f"alpha={p[ALPHA]:.6g} " if ALPHA in p else '')
            + f"Upsilon={point['upsilon']} rho0*Ups={point['rho0_upsilon']}",
            f"    box edges: {','.join(point['box_edges']) or '-'}; bounds_original edges: "
            f"{','.join(point['bounds_edges']) or '-'}"]


def _fmt_fixed(box):
    fixed = fixed_params(box)
    return ''.join(f', fixed {k}={v:g}' for k, v in fixed.items())


def format_summary(summary):
    tr = summary.get('tr') or {}
    lines = [f"Local PCA search: status={summary['status']} new evaluations={summary['n_new']}/{summary['budget']} "
             f"priors={summary['n_priors']} failed={summary['n_failed']} rejected={summary['n_rejected']} "
             f"duplicates={summary['duplicates']} libraries saved={summary['libraries_saved']} "
             f"(seed {summary['opt_seed']}, updated {summary['updated']})",
             '  box: ' + ', '.join(f'{k} {lo:g}..{hi:g}' for k, (lo, hi) in summary['box'].items())
             + _fmt_fixed(summary['box']),
             f"  trust region: length={tr.get('length')} restarts={tr.get('restarts')}; proposals "
             + ', '.join(f'{k}={v}' for k, v in (summary.get('proposals') or {}).items())]
    lines.append('  new evaluations by kind: ' + ' '.join(
        f'{k}={v}' for k, v in summary.get('evaluation_kinds', {}).items()))
    lines += _fmt_point('best', summary['best'])
    lines += _fmt_point('best prior', summary['best_prior'])
    lines += _fmt_point('best new', summary['best_new'])
    if summary['improvement'] is not None:
        lines.append(f"  best prior - best new = {summary['improvement']:+.6f}")
    for delta, row in summary['near_best'].items():
        lines.append(f"  within +{delta}: {row['n']} points; box edges {row['box_edges'] or '-'}")
    for b in summary['bases']:
        lines.append(f"  PCA basis at {b['at']}: n_good={b['n_good']} explained="
                     + ', '.join(f'{v:.3f}' for v in b['explained']) + _fmt_reduced(b))
    if 'alpha_explored' in summary:
        a = summary['alpha_explored']
        lines.append(f"  free alpha ({summary['pca']}): ok new evaluations {a['n']}, alpha range "
                     f"{a['min']}..{a['max']}")
    if 'scheme' in summary:
        lines.append('  scheme: ' + ' '.join(f'{k}={v}' for k, v in summary['scheme'].items())
                     + f" weight_temp={summary['weight_temp']}")
    if 'control' in summary:
        c = summary['control']
        lines.append(f"  control {c['point']}: {c['status']} (P={c['penalty']!r}, Upsilon={c['upsilon']!r}, "
                     f"ICs {c.get('ic_identical')})" + (f": {'; '.join(c['problems'])}" if c.get('problems') else ''))
    lines.append('  top: ' + '; '.join(f"{t['penalty']:.4f}@Q={t['params']['Q']:.4g}" for t in summary['top']))
    lines.append(f"  note: {summary['note']}")
    return '\n'.join(lines) + '\n'


def write_summary(state_dir):
    with open(os.path.join(state_dir, STATE_NAME)) as stream:
        summary = summarize(json.load(stream))
    rqp.atomic_json(os.path.join(state_dir, REPORT_NAME + '.json'), summary)
    text = format_summary(summary)
    with open(os.path.join(state_dir, REPORT_NAME + '.txt'), 'w') as stream:
        stream.write(text)
    return text


def format_dry_run(config):
    priors = config['priors']
    lines = [f"Local PCA search plan: incl={config['incl']} pot={config['pot']} seed={config['opt_seed']} "
             f"(agama.setRandomSeed before every evaluation)",
             '  box: ' + ', '.join(f'{k} {lo:g}..{hi:g}' for k, (lo, hi) in config['box'].items())
             + ' (Upsilon searched internally)',
             f"  PCA: {searched_components(config)} components of ("
             + ', '.join(k if k not in LOG_NAMES else f'log10 {k}' for k in free_names(config['box']))
             + f"){_fmt_fixed(config['box'])}, refit every {config['refit_every']} evaluations"]
    if config.get('fit_alpha'):
        dropped = len(free_names(config['box'])) - searched_components(config)
        lines.append(f"  free alpha in [{ALPHA_BOUNDS[0]:g}, {ALPHA_BOUNDS[1]:g}] (Hayashi et al. 2020, 2023): "
                     + (f"{dropped} dropped component pinned at the best point of every refit"
                        if dropped else 'full PCA of the free parameters (no dropped component)')
                     + f"; priors only from free-alpha states; history {ALPHA_PREFIX}_*")
    scheme = config.get('scheme')
    if scheme:
        lines.append(f"  scheme: harness {' '.join(scheme['harness_args']) or '(legacy flags)'}; intTime "
                     f"{scheme['int_time']:g} Tcirc; velocity errors {scheme['velocity_errors']}; libraries: "
                     + ('every evaluation, written by the harness into --orblib-dir' if scheme['save_all'] else
                        'none (sky-plane: no driver save)' if scheme.get('data_sym', 'legacy') != 'legacy' else
                        'driver --save-below'))
    if scheme or config['weight_temp'] != DEFAULTS['weight_temp']:
        lines.append(f"  PCA weights exp(-(P - Pmin)/{config['weight_temp']:g})")
    control = config.get('control')
    if control:
        lines.append(f"  control: initial 0 must reproduce {control['point']} ({control['mode']}) "
                     f"P={control['penalty']!r} Upsilon={control['upsilon']!r} geom {control['geom_hash']} "
                     f"({control['file']}, sha256 {control['sha256'][:12]}; IC library {control['library']})")
    lines.append(f"  prior states: {len(config['prior_sources'])} "
                 f"({', '.join(s['name'] for s in config['prior_sources']) or '-'})")
    if priors:
        best = min((p for p in priors if p['status'] == 'ok'), key=lambda p: p['penalty'], default=None)
        lines.append(f"  priors in the box: {len(priors)} (rejected {sum(p['status'] == 'rejected' for p in priors)}); "
                     f"outside: {config['prior_outside']}; skipped: {len(config['prior_skipped'])}")
        if best:
            p = best['params']
            lines.append(f"  best prior: P={best['penalty']:.6g} Q={p['Q']:.6g} gh={p['gh']:.6g} rh={p['rh']:.6g} "
                         f"rho0={p['rho0']:.6g} ({best['source']})")
        lines.append(f"  prior context: harness {config['prior_context']['harness_sha256'][:12]}, "
                     f"evaluation_context {config['prior_context']['evaluation_context'][:12]}")
        pc = config.get('prior_control')
        if pc:
            lines.append(f"  prior control: {pc['file']} reproduced {pc['prior']} (P={pc['penalty']!r}) with "
                         f"harness {pc['harness_sha256'][:12]}")
    else:
        lines.append('  priors in the box: 0')
    initial = config.get('initial_points', [])
    if initial:
        source = config['initial_source']
        lines.append(f"  initial points: {len(initial)} ({source['file']}, sha256 {source['sha256'][:12]})")
        for j, params in enumerate(initial):
            lines.append(f'    initial {j}: ' + ' '.join(f'{k}={params[k]:.12g}' for k in names_of(params)))
    n_bo = config['budget'] - len(initial) - config['n_sobol']
    start = f'{len(initial)} initial + ' if initial else ''
    lines.append(f"  evaluations: {config['budget']} ({start}{config['n_sobol']} Sobol + {n_bo} TuRBO), "
                 f"~{config['budget'] * SECONDS_PER_EVAL / 3600:.1f} h at {SECONDS_PER_EVAL:.0f} s/evaluation")
    return '\n'.join(lines) + '\n'


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0], allow_abbrev=False)
    parser.add_argument('--incl', type=float, default=90.0)
    parser.add_argument('--box', default=None,
                        help='Q=lo:hi,gh=lo:hi,rh=lo:hi,rho0=lo:hi inside bounds_original (lo == hi fixes it)')
    parser.add_argument('--budget', type=int, default=None,
                        help=f"New evaluations (default {DEFAULTS['budget']}; on --resume: stored, larger extends)")
    parser.add_argument('--n-sobol', type=int, default=DEFAULTS['n_sobol'])
    parser.add_argument('--initial-points', default=None,
                        help='File of Q gh rh rho0 rows to evaluate before Sobol (counts towards --budget)')
    parser.add_argument('--prior-states', nargs='*', default=[],
                        help='Q-profile state directories (or profile_state.json) whose seed-42 points enter the GP; '
                             'with --fit-alpha: free-alpha local-PCA state directories (warm start)')
    parser.add_argument('--prior-control', default=None,
                        help='With --fit-alpha --prior-states: finished control run of the current code that '
                             'reproduced one of the prior evaluations (needed if the harness changed)')
    parser.add_argument('--fit-alpha', action='store_true',
                        help=f'Free halo alpha in [{ALPHA_BOUNDS[0]:g}, {ALPHA_BOUNDS[1]:g}]: --box needs alpha=lo:hi, '
                             'initial points five columns Q gh rh rho0 alpha; prior states only free-alpha ones')
    parser.add_argument('--pca-components', type=int, default=None,
                        help=f'PCA components with --fit-alpha (only {ALPHA_COMPONENTS}: five parameters -> four)')
    parser.add_argument('--state-dir', default=None)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--suffix', default=None)
    parser.add_argument('--orblib-dir', default=None, help='Isolated store directory of the harness')
    parser.add_argument('--shared-orblib', default=None, help='Shared library directory (saved .npz)')
    parser.add_argument('--n_threads', type=int, default=None)
    parser.add_argument('--save-below', type=float, default=3.5)
    parser.add_argument('--min-free-gb', type=float, default=40.0)
    parser.add_argument('--sobol-seed', type=int, default=DEFAULTS['sobol_seed'])
    parser.add_argument('--subsample-seed', type=int, default=DEFAULTS['subsample_seed'])
    parser.add_argument('--max-failures', type=int, default=5)
    scheme = parser.add_argument_group('new data scheme (passed to the harness; default: legacy, unchanged)')
    scheme.add_argument('--data-sym', choices=('legacy', 'none', 'point', 'bi'), default=None)
    scheme.add_argument('--model-sym', choices=('t', 'a', 'n'), default=None)
    scheme.add_argument('--target-gamma', choices=('posang', 'zero'), default=None)
    scheme.add_argument('--n-apertures', type=int, default=None)
    scheme.add_argument('--rings', choices=('greedy', 'quantile'), default=None)
    scheme.add_argument('--r-max', default=None)
    scheme.add_argument('--velocity-errors', choices=('none', 'mixture'), default=None)
    scheme.add_argument('--int-time', type=float, default=None,
                        help=f'Objective intTime in Tcirc (default {HARNESS_INT_TIME:g}); checked in every history block')
    scheme.add_argument('--save-all-libraries', action='store_true',
                        help='Harness --save-orblib: the library of every evaluation into --orblib-dir '
                             '(no --shared-orblib/--save-below)')
    scheme.add_argument('--weight-temp', type=float, default=None,
                        help=f"PCA weights exp(-(P - Pmin)/T) (default {DEFAULTS['weight_temp']:g})")
    scheme.add_argument('--control-report', default=None,
                        help='report_pair.json: initial point 0 must reproduce its fit (P exact, Upsilon, ICs)')
    scheme.add_argument('--control-point', default=None, help='Point of --control-report (e.g. compact)')
    parser.add_argument('--dry-run', action='store_true', help='Print the plan (standard library only)')
    parser.add_argument('--self-test', action='store_true',
                        help='Check the constrained BoTorch proposal on a synthetic objective (no AGAMA)')
    parser.add_argument('--summarize', default=None, metavar='STATE_DIR',
                        help='Write report_localpca.json/.txt of a state directory (standard library only)')
    args = parser.parse_args(argv)
    if args.summarize is None:
        if not args.box:
            parser.error('--box is required')
        harness_saves = args.save_all_libraries or args.data_sym not in (None, 'legacy')
        if not (args.dry_run or args.self_test) and not (args.state_dir and args.suffix and args.orblib_dir
                                                         and (args.shared_orblib or harness_saves)):
            parser.error('--state-dir, --suffix, --orblib-dir and --shared-orblib are required '
                         '(--shared-orblib not with --save-all-libraries or --data-sym none|point|bi)')
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.summarize is not None:
        print(write_summary(args.summarize), end='')
        return 0
    if args.self_test:
        try:
            options = alpha_options(args)
            box = parse_box(args.box, search_bounds(rsm.script_bounds(), bool(options)))
        except ConfigError as error:
            print(f'ERROR: {error}', file=sys.stderr)
            return 2
        ok, params = self_test(box, options=options)
        print(f"[localpca] self-test of the constrained proposal: {'ok' if ok else 'FAILED'} {params}")
        return 0 if ok else 1
    harness_sha256 = rqp.sha256_file(rsm.EXP_SCRIPT)
    try:
        config = build_config(args, rsm.script_bounds())
        check_prior_context(config, dict(harness_sha256=harness_sha256))
    except ConfigError as error:
        print(f'ERROR: {error}', file=sys.stderr)
        return 2
    if args.dry_run:
        print(format_dry_run(config), end='')
        return 0
    os.makedirs(args.state_dir, exist_ok=True)
    state_path = os.path.join(args.state_dir, STATE_NAME)
    if args.resume and args.budget is None and os.path.exists(state_path):
        with open(state_path) as stream:
            config['budget'] = json.load(stream)['config']['budget']
    stop_marker = os.path.join(args.orblib_dir, '.storage', 'STOP')
    if os.path.exists(stop_marker):
        os.remove(stop_marker)
    if config.get('scheme'):
        args.harness_args = config['scheme']['harness_args']
    try:
        evaluate, mod, _ = rqp.build_evaluator(args, args.state_dir, prefix=prefix_of(config))
    except ConfigError as error:
        print(f'ERROR: {error}', file=sys.stderr)
        return 2
    live = dict(exp_id=mod.EXP_ID, geom_hash=mod.GEOM_HASH, evaluation_context=mod.EVALUATION_CONTEXT,
                harness_sha256=harness_sha256)
    try:
        if config.get('fit_alpha') and tuple(getattr(mod, 'ALPHA_FIT_BOUNDS', ())) != ALPHA_BOUNDS:
            raise ConfigError(f"harness ALPHA_FIT_BOUNDS {getattr(mod, 'ALPHA_FIT_BOUNDS', None)} != {ALPHA_BOUNDS}")
        control = config.get('control')
        if control and control['geom_hash'] != mod.GEOM_HASH:
            raise ConfigError(f"control report geom_hash {control['geom_hash']} != harness GEOM_HASH {mod.GEOM_HASH}")
        check_prior_context(config, live)
    except ConfigError as error:
        print(f'ERROR: {error}', file=sys.stderr)
        return 2
    search = Search(config, args.state_dir, evaluate, max_failures=args.max_failures)
    run_info = dict(host=os.environ.get('HOSTNAME_SUFFIX', socket.gethostname()), suffix=args.suffix,
                    hostname_proc=mod.hostname_proc, driver_sha256=rqp.sha256_file(__file__),
                    omp_threads=getattr(mod, 'AGAMA_ORBIT_THREADS', None), **live)
    try:
        search.open(args.resume, run_info)
    except ConfigError as error:
        print(f'ERROR: {error}', file=sys.stderr)
        return 2
    code = 0
    try:
        search.run()
    except StopRun as error:
        search.state['status'], code = f'stopped: {error}', 75
    except RunFailed as error:
        search.state['status'], code = f'failed: {error}', 1
    except Exception as error:
        traceback.print_exc()
        search.state['status'], code = f'failed: {error!r}', 1
    search.save()
    print(write_summary(args.state_dir), end='', flush=True)
    return code


if __name__ == '__main__':
    sys.exit(main())
