#!/usr/bin/env python3
"""Mock-data calibration of the folded-data penalty (bi data + model 'a'; DECISIONS 2026-11-17).

Truth of a point (compact / nearsph): orbit weights of the fit of the REAL data with its stored
Ba-A25-q library, Upsilon*, and the model LOSVD in the 50 cells of the stored Ba-A50-q library of
the same integration (same ICs, same orbit index). A mock keeps the real stars (positions, prob,
errors); each star draws its folded velocity from the LOSVD of its A50 cell (scaled by Upsilon*),
gets the fold sign sgn(u) and Gaussian measurement noise. The mock is observed with the unchanged
data pipeline of a harness variant (fold, paired bootstrap with seed 42, GH errors) and fitted with
a stored library by the harness 'exp' protocol (25% orbit subsample, bounded Brent in Upsilon,
final full solve; `solve_orbit_library` of the harness).

  E1  mock of p, library of p:         Ba-A12-q / Ba-A25-q / Ba-A50-q (P, Upsilon bias, p-value)
  E2  mock of p, library of the other:  same binnings (D = P_compact - P_nearsph)
  E3  mock of p, point fold + Pa-A25-q and bi + Ba-A25-q of one integration (X = P_Pa - P_Ba)
  E1N (mixture-scored libraries only) the A25 mocks of E1 refitted by the own library with
      'none' scoring: same matrices, data and subsample seed -> paired Upsilon bias of both modes

Libraries keep intrinsic LOSVDs (Target velpsf=0); a mock draws intrinsic velocities and adds one
measurement error per star, the scoring convention ('mixture' or 'none') is applied to the model
prediction only. Every fit row records its mode; resume and the summary key on it.

Steps (run from py/): --dry-run (reports + .npz headers, no AGAMA) -> --prepare (controls C1-C4,
observed penalties, truths) -> --smoke -> --shard i/K (parallel) -> --summarize.
"""
import argparse
import copy
import datetime
import glob
import inspect
import json
import math
import os
import re
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

POINTS = ('compact', 'nearsph')
SCAN_VARIANTS = ('Ba-A12-q', 'Ba-A25-q', 'Ba-A50-q')
TRUTH_VARIANT, CELL_VARIANT = 'Ba-A25-q', 'Ba-A50-q'
E3_VARIANTS = ('Ba-A25-q', 'Pa-A25-q')
EXPERIMENTS = ('E1', 'E2', 'E3')
ALL_EXPERIMENTS = EXPERIMENTS + ('E1N',)   # E1N: paired 'none' refit of the A25 own-library mocks
DSYM_ORDER = (('legacy', 'none', 'point', 'bi'), ('t', 'a', 'n'))
TOL_P_REL, TOL_UPS = 1e-6, 1e-6
GEOM_RE = re.compile(r'_geom([0-9a-f]+)_')
SERSIC_META = dict(ser_id=1, sersic_re_arcmin=20.1)   # harness nominal Sersic (R_e 20.1′, DECISIONS 2026-11-22)


class ConfigError(RuntimeError):
    pass


# --------------------------------------------------------------------------
# Configuration from the comparison reports (no AGAMA)
# --------------------------------------------------------------------------
def dsym_code(variant):
    """DSYM_CODE of a new-mode variant (Target gamma 0), as computed by the harness."""
    return (100 * DSYM_ORDER[0].index(variant['data_sym']) + 10 * DSYM_ORDER[1].index(variant['model_sym'])
            + 10 + int(variant['target_gamma'] == 'zero'))


def read_report(path, source, variants):
    with open(path) as stream:
        report = json.load(stream)
    if report.get('status') != 'ok':
        raise ConfigError(f'{path}: status {report.get("status")!r}')
    libs, points, times = {}, {}, set()
    for point in POINTS:
        entry = report['points'].get(point)
        if entry is None or len(entry.get('runs', {})) != 1:
            raise ConfigError(f'{path}: point {point} missing or not exactly one intTime')
        points[point] = entry['params']
        (key, run), = entry['runs'].items()
        for name in variants:
            result, info = run['results'].get(name), report['variants'].get(name)
            if result is None or info is None or not result.get('library'):
                raise ConfigError(f'{path}: {point} {name}: no saved library')
            times.add(float(result['int_time']))
            mode = info.get('velocity_errors', 'none')
            score = (mode, info.get('score_tag', ''), info.get('kernel_hash'))
            if not (score == ('none', '', None) or
                    (score[:2] == ('mixture', '_vemix1') and re.fullmatch('[0-9a-f]{64}', score[2] or ''))):
                raise ConfigError(f'{path}: invalid velocity-error scoring metadata for {name}')
            libs[(source, point, name)] = dict(
                score=score, history_id=info.get('history_id', ''),
                path=result['library'], n_bin=int(info['n_bin']), geom=info['geom_hash'],
                apertures=int(info['apertures']), cons=int(info['kinem_constraints']), dsym_code=dsym_code(info),
                penalty=float(result['penalty']), upsilon=float(result['upsilon']), int_time=float(result['int_time']))
    if len(times) != 1:
        raise ConfigError(f'{path}: several integration times {sorted(times)}')
    return dict(incl=float(report['incl']), points=points, libs=libs, int_time=times.pop(),
                subsample_seed=report['args'].get('subsample_seed'))


def load_config(args):
    cfg = read_report(args.source_report, 'scan', SCAN_VARIANTS)
    if 'E3' in args.experiments:
        if not args.e3_report:
            raise ConfigError('E3 needs --e3-report (run_datasym_compare with Ba-A25-q,Pa-A25-q --save-orblib)')
        e3 = read_report(args.e3_report, 'e3', E3_VARIANTS)
        if (e3['incl'], e3['int_time'], e3['points']) != (cfg['incl'], cfg['int_time'], cfg['points']):
            raise ConfigError('E3 report differs from the scan in incl, intTime or point parameters')
        cfg['libs'].update(e3['libs'])
    scores = {}
    for (_, _, name), lib in cfg['libs'].items():
        if scores.setdefault(name, lib['score']) != lib['score']:
            raise ConfigError(f'{name}: incompatible scoring contexts')
    if len({s[0] for s in scores.values()}) != 1:
        raise ConfigError('mixed velocity-error conventions across variants')
    cfg['score_mode'] = next(iter(scores.values()))[0]
    if getattr(args, 'require_psf0_mixture', False):
        bad = sorted(key_name(k) for k, lib in cfg['libs'].items()
                     if lib['score'][0] != 'mixture' or '_psf0_' not in lib['history_id'])
        if bad:
            raise ConfigError(f'--require-psf0-mixture: not psf=0 + mixture: {bad}')
    if 'E1N' in args.experiments and cfg['score_mode'] != 'mixture':
        raise ConfigError('E1N (paired none control) needs mixture-scored libraries')
    return cfg


def library_path(lib, base_dir):
    return lib['path'] if os.path.isabs(lib['path']) else os.path.join(base_dir, lib['path'])


def validate_libraries(cfg, base_dir, num_orbits=100000):
    """Headers of every library (lazy npz access); ICs must agree within a point for the truth
    pair (scan A25/A50); the other IC relations are recorded."""
    import hashlib
    import numpy
    ic_hash, info = {}, {}
    for key, lib in sorted(cfg['libs'].items()):
        path = library_path(lib, base_dir)
        if not os.path.isfile(path):
            raise ConfigError(f'{key}: library {path} not found')
        geom = GEOM_RE.search(os.path.basename(path))
        if geom is None or geom.group(1) != lib['geom']:
            raise ConfigError(f'{key}: GEOM_HASH of {path} differs from the report ({lib["geom"]})')
        with numpy.load(path) as npz:
            meta = {k: npz[k].item() for k in ('n_bin', 'dsym_code', 'intTime', 'numOrbits')}
            meta.update({k: npz[k].item() if k in npz.files else None for k in ('ser_id', 'sersic_re_arcmin')})
            ic_hash[key] = hashlib.md5(numpy.ascontiguousarray(npz['ic']).tobytes()).hexdigest()
        expected = dict(n_bin=lib['n_bin'], dsym_code=lib['dsym_code'], intTime=cfg['int_time'], numOrbits=num_orbits,
                        **SERSIC_META)
        if meta != expected:
            raise ConfigError(f'{key}: metadata {meta} != expected {expected}')
        info[key_name(key)] = dict(path=path, size_mb=os.path.getsize(path) / 1e6)
    for point in POINTS:
        if ic_hash[('scan', point, TRUTH_VARIANT)] != ic_hash[('scan', point, CELL_VARIANT)]:
            raise ConfigError(f'{point}: truth library and A50 cell library have different ICs')
    relations = {f'{s}:{p}:{v}': ic_hash[(s, p, v)] == ic_hash[('scan', p, TRUTH_VARIANT)]
                 for (s, p, v) in ic_hash}
    return dict(libraries=info, ic_same_as_truth=relations, ic_md5={key_name(k): h for k, h in ic_hash.items()})


def realizations(variant, source, args):
    return args.realizations if variant == 'Ba-A25-q' or source == 'e3' else args.realizations_other


def plan_jobs(cfg, args, e3_ba_alias=True):
    """Fits ordered library-major: [(lib_key, truth, r, experiment, mode)]; mode is the scoring
    convention of the fit (the libraries' one, or 'none' for the paired E1N control on A25)."""
    jobs = []
    main = cfg.get('score_mode', 'none')
    for key in sorted(cfg['libs']):
        source, point, variant = key
        n = realizations(variant, source, args)
        for truth in POINTS:
            if source == 'scan':
                experiment = 'E1' if truth == point else 'E2'
                if (experiment == 'E1' and 'E1' not in args.experiments and 'E3' in args.experiments
                        and e3_ba_alias and variant == 'Ba-A25-q'):
                    experiment = 'E3'          # the shared Ba-A25-q fit is the bi half of E3
            elif truth == point and (variant == 'Pa-A25-q' or not e3_ba_alias):
                experiment = 'E3'
            else:
                continue
            if experiment not in args.experiments:
                continue
            jobs += [(key, truth, r, experiment, main) for r in range(n)]
        if 'E1N' in args.experiments and source == 'scan' and variant == TRUTH_VARIANT:
            jobs += [(key, point, r, 'E1N', 'none') for r in range(n)]
    return jobs


def job_key(job):
    return key_name(job[0]), job[1], job[2], job[4]


def row_key(row, main):
    return row['library'], row['truth'], row['r'], row.get('mode', main)


def shard_jobs(jobs, index, count):
    return [job for job in jobs if job[2] % count == index]


def parse_shard(text):
    match = re.fullmatch(r'(\d+)/(\d+)', text)
    if not match or not 0 <= int(match.group(1)) < int(match.group(2)):
        raise argparse.ArgumentTypeError(f'--shard i/K with 0 <= i < K, got {text!r}')
    return int(match.group(1)), int(match.group(2))


def parse_experiments(text):
    names = [n.strip() for n in text.split(',') if n.strip()]
    if not names or any(n not in ALL_EXPERIMENTS for n in names) or len(set(names)) != len(names):
        raise argparse.ArgumentTypeError(f'--experiments: distinct names from {ALL_EXPERIMENTS}')
    return names


def mock_seed(base, truth, r):
    return int(base) + 1000 * POINTS.index(truth) + int(r)


# --------------------------------------------------------------------------
# Mock velocities (numpy/scipy only)
# --------------------------------------------------------------------------
def cell_index(uw, partition, mode, q_ap, fold_stars, sector_index):
    """Aperture of every star in a folded partition (0 = central) and its fold sign sgn(u)."""
    import numpy
    folded, sign = fold_stars(uw, mode)
    r = numpy.sqrt(folded[:, 0] ** 2 + folded[:, 1] ** 2 / q_ap ** 2)
    sector = sector_index(folded, mode, q_ap)
    index, offset = numpy.zeros(len(r), dtype=int), 1
    for k, edges in enumerate(partition['bounds']):
        sel = (sector == k) & (r >= partition['central'])
        index[sel] = offset + numpy.clip(numpy.searchsorted(edges, r[sel], side='right') - 1, 0, len(edges) - 2)
        offset += len(edges) - 1
    return index, sign


def losvd_values(ampl, gridv, degree, upsilon, v):
    """Model LOSVD of B-spline amplitudes `ampl` (model units) at observed velocities v:
    grid gridv*sqrt(Upsilon), amplitudes * Upsilon^-1/2 (as KinemDatasetGH.getPenalty)."""
    import numpy
    from scipy.interpolate import BSpline
    grid = numpy.asarray(gridv, dtype=float) * upsilon ** 0.5
    knots = numpy.hstack((numpy.repeat(grid[0], degree), grid, numpy.repeat(grid[-1], degree)))
    return BSpline(knots, numpy.asarray(ampl, dtype=float) * upsilon ** -0.5, degree, extrapolate=False)(v)


def sample_losvd(ampl, gridv, degree, upsilon, u01, num=4001):
    """Inverse-CDF draws (u01 in [0,1)) from the LOSVD; negative B-spline values are clipped."""
    import numpy
    v = numpy.linspace(gridv[0] * upsilon ** 0.5, gridv[-1] * upsilon ** 0.5, num)
    f = numpy.nan_to_num(losvd_values(ampl, gridv, degree, upsilon, v))
    f = numpy.maximum(f, 0.0)
    if not f.max() > 0:
        raise ValueError('LOSVD is not positive anywhere')
    f += 1e-12 * f.max()
    cdf = numpy.concatenate(([0.0], numpy.cumsum(0.5 * (f[1:] + f[:-1]) * numpy.diff(v))))
    return numpy.interp(u01, cdf / cdf[-1], v)


def mock_velocities(losvd, cells, sign, err, gridv, degree, upsilon, rng):
    """Velocities (data units, w.r.t. systemic) of one mock: folded draw * sgn(u) + err * N(0,1)."""
    import numpy
    u01, noise = rng.random(len(cells)), rng.standard_normal(len(cells))
    folded = numpy.empty(len(cells))
    for cell in numpy.unique(cells):
        sel = cells == cell
        folded[sel] = sample_losvd(losvd[cell], gridv, degree, upsilon, u01[sel])
    return sign * folded + err * noise


# --------------------------------------------------------------------------
# Data pipeline and fit (mirror the harness)
# --------------------------------------------------------------------------
def observe(mod, vl):
    """GH values/errors of a catalogue with velocities vl: harness data block (fold, paired
    bootstrap of the measurement errors with numpy seed 42, ghMomentsErrors)."""
    import numpy
    xv = mod.xv_P21.copy()
    xv[:, 4] = -vl * mod.sinbeta
    xv[:, 5] = vl * mod.cosbeta
    n_ap, nboot = len(mod.sectAPP), mod.n_boot
    cube = mod.fold_losvd(mod.target((xv, mod.prob_P21)), n_ap, mod.FOLD_V_SIGNS).reshape(n_ap, -1)
    boot = numpy.vstack([xv] * nboot)
    numpy.random.seed(42)
    dv = mod.bootstrap_velocity_noise(mod.err_P21, mod.xy_a2vleP_P21['src'], mod.xy_a2vleP_P21['sgn'],
                                      nboot, len(mod.P21), mod.PAIRED_BOOT)
    boot[:, 4] += -dv * mod.sinbeta
    boot[:, 5] += dv * mod.cosbeta
    cubes = numpy.zeros((n_ap * nboot, cube.shape[1]), dtype='float64')
    for i in range(nboot):
        cubes[i * n_ap:(i + 1) * n_ap, :] = mod.fold_losvd(
            mod.target((boot[i * len(xv):(i + 1) * len(xv), :], mod.prob_P21)), n_ap, mod.FOLD_V_SIGNS).reshape(n_ap, -1)
    errors = numpy.std(cubes.reshape(nboot, -1), axis=0).reshape(cube.shape)
    return mod.agama.schwarzlib.ghMomentsErrors(degree=mod.degree, gridv=mod.gridv, values=cube,
                                                errors=errors, ghorder=mod.ghorder)


def with_constraints(ds, ghm_val, ghm_err):
    """Copy of a KinemDatasetGH (or the folded subclass) with other observed GH constraints;
    aperture masses and the Target are kept (formulas of KinemDatasetGH.__init__)."""
    import numpy
    if ghm_val.shape != (ds.num_aper, ds.num_cons) or ghm_err.shape != ghm_val.shape:
        raise ValueError(f'GH arrays {ghm_val.shape}/{ghm_err.shape} != ({ds.num_aper}, {ds.num_cons})')
    new = copy.copy(ds)
    norm, mult = numpy.ones(ds.num_aper), 0.5 ** 0.5
    for m in range(4, ds.num_cons + 1, 2):
        mult *= (1 - 1. / m) ** 0.5
        norm += ghm_val[:, m - 1] * mult
    sigma = ghm_val[:, 1]
    new.ghbasis = numpy.column_stack((ds.aperture_mass / norm, ghm_val[:, 0], sigma))
    new.cons_val = numpy.column_stack((numpy.ones(ds.num_aper), ghm_val[:, 0:2] * 0, ghm_val[:, 2:])).reshape(-1)
    tolerance = ds.cons_err.reshape(ds.num_aper, ds.num_cons + 1)[:, 0]
    new.cons_err = numpy.column_stack((tolerance, ghm_err[:, 0:2] / sigma[:, None] / 2 ** 0.5,
                                       ghm_err[:, 2:])).reshape(-1)
    new.ghm_val, new.ghm_err = ghm_val, ghm_err
    return new


def fit(mod, mats, datasets, subsample_seed, details=False):
    """Upsilon search of halo_IC_lib_weights_pca_fixed (protocol 'exp': empty bracket history)."""
    import numpy
    import scipy.optimize
    defaults = inspect.signature(mod.halo_IC_lib_weights_pca_fixed).parameters
    regul = defaults['regul'].default
    lower, upper = defaults['Upsilon_lower'].default, defaults['Upsilon_upper'].default
    num_orbits = len(mats[0])
    num_dof = sum([sum(d.cons_err > 0) for d in datasets])
    mult = num_dof ** 0.5 * 10
    rhs = [d.cons_val / mult for d in datasets]
    with numpy.errstate(divide='ignore'):
        pen_cons = [2 * d.cons_err ** -2 for d in datasets]
    pen_reg = 2. * regul * numpy.ones(num_orbits) * num_orbits
    probes = []

    def penalty(upsilon, matrices, reg):
        try:
            value = mod.solve_orbit_library(upsilon, matrices, datasets, rhs, pen_cons, reg, mult)[0]
        except Exception:
            value = 1e6
        probes.append((float(upsilon), float(value)))
        return value

    frac = mod.UPS_SUBSAMPLE_FRAC
    if 0.0 < frac < 1.0:
        n_sub = min(num_orbits, max(1000, int(num_orbits * frac)))
        sub = numpy.random.default_rng(subsample_seed).choice(num_orbits, size=n_sub, replace=False)
        search, reg_search = [m[sub] for m in mats], 2. * regul * numpy.ones(n_sub) * n_sub
    else:
        search, reg_search = mats, pen_reg
    best = scipy.optimize.minimize_scalar(lambda u: penalty(u, search, reg_search), bounds=(lower, upper),
                                          method='bounded', options={'xatol': mod.UPS_XATOL, 'maxiter': 50})
    upsilon = float(best.x)
    full = mod.solve_orbit_library(upsilon, mats, datasets, rhs, pen_cons, pen_reg, mult, details=True)
    result = dict(penalty=float(full['penalty'] if search is not mats else best.fun), upsilon=upsilon,
                  probes=len(probes))
    if details:
        result['weights'] = full['weights']
        response = getattr(datasets[-1], 'response', None)
        if response is not None:
            result['velocity_diagnostics'] = {k: v.tolist() for k, v in
                response.diagnostics(full['superpositions'][1], upsilon).items()}
    return result


def load_matrices(path):
    """[matrix_dens, matrix_kinem] as float32 (stored float64 copies of float32 matrices; checked)."""
    import numpy
    out = []
    with numpy.load(path) as npz:
        for key in ('matrix_dens', 'matrix_kinem'):
            m64 = npz[key]
            m32 = m64.astype(numpy.float32)
            if not numpy.array_equal(m32.astype(numpy.float64), m64):
                raise ConfigError(f'{path}: {key} is not a lossless float32 matrix')
            del m64
            out.append(m32)
    return out


# --------------------------------------------------------------------------
# Harness modules
# --------------------------------------------------------------------------
def load_modules(cfg, args):
    import types
    import numpy
    import ghid_check as gc
    import run_datasym_compare as dc
    names = list(SCAN_VARIANTS) + (['Pa-A25-q'] if 'E3' in args.experiments else [])
    if needs_none_module(cfg, args):
        names.append(none_module(TRUTH_VARIANT))
    margs = types.SimpleNamespace(incl=cfg['incl'], orblib_dir=os.path.join('orblib_ghcheck', 'mockcal_unused'),
                                  n_threads=args.n_threads)
    mods = {}
    for name in names:
        variant, _, mode = name.partition('@')
        gh_id, extra = dc.variant_config(variant)
        lib = next(v for (s, p, n), v in cfg['libs'].items() if n == variant)
        score = ('none', '', None) if mode == 'none' else lib['score']
        extra = [*extra, '--velocity-errors', score[0]]
        margs.suffix = f'mockcal{variant}{mode}'
        print(f'[mockcal] loading harness variant {name}', flush=True)
        mod = mods[name] = gc.load_harness(margs, gh_id, reuse=False, extra=extra,
                                           name=f'orblib_exp_mockcal_{variant}{mode}')
        if (mod.VELOCITY_ERRORS, mod.SCORE_TAG, getattr(mod.datasets[1], 'kernel_hash', None)) != score:
            raise ConfigError(f'{name}: model velocity-error context differs from report')
        if lib and (mod.GEOM_HASH, mod.N_BIN, mod.DSYM_CODE) != (lib['geom'], lib['n_bin'], lib['dsym_code']):
            raise ConfigError(f'{name}: module geometry {mod.GEOM_HASH}/{mod.N_BIN}/{mod.DSYM_CODE} != library')
    ref = mods[TRUTH_VARIANT].xy_a2vleP_P21
    for name, mod in mods.items():
        if not all(numpy.array_equal(mod.xy_a2vleP_P21[f], ref[f]) for f in ('x', 'y_', 'vl', 'err_v', 'prob')):
            raise ConfigError(f'{name}: star sample differs from {TRUTH_VARIANT}')
    return mods


def none_module(variant):
    return f'{variant}@none'


def needs_none_module(cfg, args):
    """A 'none'-scored copy of the truth variant: E1N control fits and the C5 pair check."""
    return cfg.get('score_mode') == 'mixture' and ('E1N' in args.experiments or getattr(args, 'pair_report', None))


def fit_module(mods, lib, variant, mode):
    return mods[variant] if mode == lib['score'][0] else mods[f'{variant}@{mode}']


def star_cells(mods):
    import numpy
    cellmod = mods[CELL_VARIANT]
    stars = cellmod.xy_a2vleP_P21
    uw = numpy.column_stack((stars['x'], stars['y_']))
    cells, sign = cell_index(uw, cellmod.fold_partition, cellmod.DATA_SYM, cellmod.q_ap,
                             cellmod.fold_stars, cellmod.sector_index)
    weights = numpy.bincount(cells, weights=stars['prob'], minlength=len(cellmod.sectAPP))
    if not numpy.allclose(weights, cellmod.fold_partition['aperture_weights'], rtol=0, atol=1e-9):
        raise ConfigError('star cells do not reproduce the A50 partition weights')
    return cells, sign


def kinem_dataset(mod, ghm_val, ghm_err):
    return with_constraints(mod.datasets[1], ghm_val[:, mod.ind], ghm_err[:, mod.ind])


# --------------------------------------------------------------------------
# Steps
# --------------------------------------------------------------------------
def write_json(path, data):
    with open(path + '.tmp', 'w') as stream:
        json.dump(data, stream, indent=1, sort_keys=True, default=str)
    os.replace(path + '.tmp', path)


def key_name(key):
    return ':'.join(key)


def score_manifest(cfg):
    return {key_name(k): [*v['score'], v['geom'], v['path']] for k, v in cfg['libs'].items()}


def run_manifest(cfg, args, validation):
    """Everything a resumed shard or the summary must share with prepare (JSON-normalised);
    realization counts are excluded (smoke uses fewer), completeness is checked in the summary."""
    return json.loads(json.dumps(dict(
        libs=score_manifest(cfg), points=cfg['points'], incl=cfg['incl'], int_time=cfg['int_time'],
        score_mode=cfg.get('score_mode', 'none'), ic_md5=validation.get('ic_md5'), seed=args.seed,
        subsample_seed=args.subsample_seed, experiments=sorted(args.experiments)), sort_keys=True, default=str))


def check_prepared_context(cfg, prepared, args=None, validation=None):
    if prepared.get('score_manifest') != score_manifest(cfg):
        raise ConfigError('missing or incompatible prepared scoring context; prepare in a fresh state directory')
    if args is not None and prepared.get('run_manifest') != run_manifest(cfg, args, validation):
        raise ConfigError('run manifest (points, ICs, seeds, experiments, libraries) differs from prepare; '
                          'use the arguments of the prepared run or a fresh state directory')


def check_pair_report(cfg, args):
    """report_pair.json of run_velocity_pair.py (JSON only): same points, incl, intTime, subsample seed,
    geometry and kernel fingerprint as the scan Ba-A25-q libraries of this calibration."""
    with open(args.pair_report) as stream:
        pair = json.load(stream)
    lib = cfg['libs'][('scan', POINTS[0], TRUTH_VARIANT)]
    expected = dict(status='ok', variant=TRUTH_VARIANT, psf=0.0, incl=cfg['incl'], int_time=cfg['int_time'],
                    subsample_seed=args.subsample_seed, geom_hash=lib['geom'], kernel_hash=lib['score'][2])
    got = {k: pair.get(k) for k in expected}
    if got != expected:
        raise ConfigError(f'{args.pair_report}: {got} != {expected}')
    for point in POINTS:
        entry = pair['points'].get(point, {})
        if entry.get('params') != cfg['points'][point] or set(entry.get('fits', {})) != {'none', 'mixture'}:
            raise ConfigError(f'{args.pair_report}: {point} parameters or fits differ from the calibration')
    return pair


def pair_control(entry, mats, fits):
    """C5: the scan Ba-A25-q matrices are bitwise those of the pair library, and both scoring modes
    reproduce the pair P and Upsilon (same matrices, data and subsample seed)."""
    import numpy
    other = load_matrices(entry['library'])
    same = all(numpy.array_equal(a, b) for a, b in zip(mats, other))
    del other
    result = dict(matrices_identical=same, library=entry['library'])
    ok = same
    for mode, res in fits.items():
        ref = entry['fits'][mode]
        dp, du = res['penalty'] - ref['penalty'], res['upsilon'] - ref['upsilon']
        result[mode] = dict(d_penalty=dp, d_upsilon=du)
        ok = ok and abs(dp) <= TOL_P_REL * abs(ref['penalty']) and abs(du) <= TOL_UPS
    result['ok'] = bool(ok)
    return result


def prepare(cfg, args, validation):
    import numpy
    if glob.glob(os.path.join(args.state_dir, 'fits_*.jsonl')):
        raise ConfigError('state already contains fits; use fresh directory for preparation')
    pair = check_pair_report(cfg, args) if getattr(args, 'pair_report', None) else None
    mods = load_modules(cfg, args)
    controls, observed, failed = dict(C2={}, C3={}, C1={}), {}, []
    for name, mod in mods.items():
        val, err = observe(mod, mod.xy_a2vleP_P21['vl'])
        same = bool(numpy.array_equal(val, mod.ghm_val_P21) and numpy.array_equal(err, mod.ghm_err_P21))
        controls['C2'][name] = same
        ds, new = mod.datasets[1], kinem_dataset(mod, mod.ghm_val_P21, mod.ghm_err_P21)
        c3 = dict(cons_val=bool(numpy.array_equal(new.cons_val, ds.cons_val)),
                  cons_err=bool(numpy.array_equal(new.cons_err, ds.cons_err)),
                  ghbasis_rel=float(numpy.max(numpy.abs(new.ghbasis - ds.ghbasis)
                                              / numpy.maximum(numpy.abs(ds.ghbasis), 1e-300))))
        controls['C3'][name] = c3
        if not same or not (c3['cons_val'] and c3['cons_err'] and c3['ghbasis_rel'] < 1e-14):
            failed.append(f'C2/C3 {name}')
    truths, cells_ok = {}, None
    cells, sign = star_cells(mods)
    cells_ok = dict(cells=int(cells.max()) + 1, stars=len(cells))
    for key in sorted(cfg['libs']):
        source, point, variant = key
        lib, mod = cfg['libs'][key], mods[variant]
        started = time.perf_counter()
        mats = load_matrices(library_path(lib, args.base_dir))
        res = fit(mod, mats, mod.datasets, args.subsample_seed, details=(source, variant) == ('scan', TRUTH_VARIANT))
        dp, du = res['penalty'] - lib['penalty'], res['upsilon'] - lib['upsilon']
        ok = abs(dp) <= TOL_P_REL * lib['penalty'] and abs(du) <= TOL_UPS
        controls['C1'][key_name(key)] = dict(penalty=res['penalty'], upsilon=res['upsilon'], report_penalty=lib['penalty'],
                                            report_upsilon=lib['upsilon'], d_penalty=dp, d_upsilon=du, ok=ok,
                                            seconds=time.perf_counter() - started)
        observed[key_name(key)] = dict(penalty=res['penalty'], upsilon=res['upsilon'], cons=lib['cons'])
        if not ok:
            failed.append(f'C1 {key_name(key)}')
        if 'weights' in res:
            truths[point] = dict(weights=res['weights'], upsilon=res['upsilon'])
            if 'velocity_diagnostics' in res:
                controls['C1'][key_name(key)]['velocity_diagnostics'] = res['velocity_diagnostics']
        print(f'[mockcal] C1 {key_name(key)}: P={res["penalty"]:.9f} (report {lib["penalty"]:.9f}) '
              f'Ups={res["upsilon"]:.6f} ok={ok}', flush=True)
        if (source, variant) == ('scan', TRUTH_VARIANT) and none_module(variant) in mods:
            plain = mods[none_module(variant)]
            ref = fit(plain, mats, plain.datasets, args.subsample_seed)
            observed[key_name(key) + '@none'] = dict(penalty=ref['penalty'], upsilon=ref['upsilon'], cons=lib['cons'])
            print(f'[mockcal] C1 {key_name(key)}@none: P={ref["penalty"]:.9f} Ups={ref["upsilon"]:.6f}', flush=True)
            if pair is not None:
                c5 = pair_control(pair['points'][point], mats, dict(mixture=res, none=ref))
                controls.setdefault('C5', {})[point] = c5
                if not c5['ok']:
                    failed.append(f'C5 {point}')
                print(f'[mockcal] C5 {point}: {c5}', flush=True)
        del mats
    cellmod = mods[CELL_VARIANT]
    nbs = cellmod.datasets[1].num_bsplines
    controls['C4'] = {}
    for point, truth in truths.items():
        kinem = load_matrices(library_path(cfg['libs'][('scan', point, CELL_VARIANT)], args.base_dir))[1]
        losvd = (truth['weights'] @ kinem).reshape(len(cellmod.sectAPP), nbs)
        del kinem
        v = numpy.linspace(cellmod.gridv[0], cellmod.gridv[-1], 501) * truth['upsilon'] ** 0.5 * 0.999
        ours = numpy.array([losvd_values(row, cellmod.gridv, cellmod.degree, truth['upsilon'], v) for row in losvd])
        ref = numpy.array([cellmod.agama.bsplineInterp(cellmod.degree, cellmod.gridv * truth['upsilon'] ** 0.5,
                                                       row * truth['upsilon'] ** -0.5, v) for row in losvd])
        c4 = float(numpy.max(numpy.abs(ours - ref)) / numpy.max(numpy.abs(ref)))
        controls['C4'][point] = c4
        if not c4 < 1e-10:
            failed.append(f'C4 {point}')
        numpy.savez(os.path.join(args.state_dir, f'truth_{point}.npz'), weights=truth['weights'],
                    upsilon=truth['upsilon'], losvd=losvd, gridv=cellmod.gridv, degree=cellmod.degree)
    alias = None
    if 'E3' in args.experiments:
        a = load_matrices(library_path(cfg['libs'][('e3', POINTS[0], 'Ba-A25-q')], args.base_dir))
        b = load_matrices(library_path(cfg['libs'][('scan', POINTS[0], 'Ba-A25-q')], args.base_dir))
        alias = all(numpy.array_equal(x, y) for x, y in zip(a, b))
        if alias:
            b = load_matrices(library_path(cfg['libs'][('scan', POINTS[1], 'Ba-A25-q')], args.base_dir))
            a = load_matrices(library_path(cfg['libs'][('e3', POINTS[1], 'Ba-A25-q')], args.base_dir))
            alias = all(numpy.array_equal(x, y) for x, y in zip(a, b))
        del a, b
    prepared = dict(status='failed' if failed else 'ok', failed=failed, controls=controls, observed=observed,
                    score_manifest=score_manifest(cfg), run_manifest=run_manifest(cfg, args, validation),
                    score_mode=cfg.get('score_mode', 'none'), pair_report=getattr(args, 'pair_report', None),
                    truth_upsilon={p: t['upsilon'] for p, t in truths.items()}, cells=cells_ok,
                    e3_ba_alias=alias, validation=validation, args=vars(args), int_time=cfg['int_time'],
                    finished=datetime.datetime.now().isoformat(timespec='seconds'))
    write_json(os.path.join(args.state_dir, 'prepared.json'), prepared)
    print(f'[mockcal] prepare status={prepared["status"]} failed={failed} e3_ba_alias={alias}', flush=True)
    return 0 if not failed else 1


def done_keys(path, main='none'):
    """(library, truth, r, mode) of rows already written; rows without 'mode' are the run's mode."""
    keys = set()
    if os.path.exists(path):
        with open(path) as stream:
            for line in stream:
                if line.strip():
                    keys.add(row_key(json.loads(line), main))
    return keys


def run_shard(cfg, args, tag, index, count, validation):
    import numpy
    prepared_path = os.path.join(args.state_dir, 'prepared.json')
    with open(prepared_path) as stream:
        prepared = json.load(stream)
    check_prepared_context(cfg, prepared, args, validation)
    if prepared['status'] != 'ok':
        raise ConfigError(f'{prepared_path}: status {prepared["status"]} ({prepared["failed"]})')
    jobs = shard_jobs(plan_jobs(cfg, args, prepared.get('e3_ba_alias') is not False), index, count)
    out = os.path.join(args.state_dir, f'fits_{tag}.jsonl')
    done = done_keys(out, cfg.get('score_mode', 'none'))
    jobs = [j for j in jobs if job_key(j) not in done]
    print(f'[mockcal] shard {tag}: {len(jobs)} fits to do ({len(done)} already in {out})', flush=True)
    if not jobs:
        return 0
    mods = load_modules(cfg, args)
    cells, sign = star_cells(mods)
    truths = {}
    for point in POINTS:
        with numpy.load(os.path.join(args.state_dir, f'truth_{point}.npz')) as npz:
            truths[point] = dict(losvd=npz['losvd'], upsilon=float(npz['upsilon']))
    ref = mods[TRUTH_VARIANT]
    err = ref.err_P21
    cache, current, mats = {}, None, None
    with open(out, 'a') as stream:
        for key, truth, r, experiment, mode in jobs:
            source, point, variant = key
            lib, mod = cfg['libs'][key], mods[variant]
            fitter = fit_module(mods, lib, variant, mode)
            if key != current:
                mats, current = None, key
                mats = load_matrices(library_path(lib, args.base_dir))
            seed = mock_seed(args.seed, truth, r)
            if (truth, r, variant) not in cache:
                t = truths[truth]
                vl = mock_velocities(t['losvd'], cells, sign, err, ref.gridv, ref.degree, t['upsilon'],
                                     numpy.random.default_rng(seed))
                cache[(truth, r, variant)] = observe(mod, vl)
            started = time.perf_counter()
            row = dict(library=key_name(key), source=source, point=point, variant=variant, truth=truth, r=r,
                       seed=seed, experiment=experiment, mode=mode, cons=lib['cons'])
            try:
                ghm_val, ghm_err = cache[(truth, r, variant)]
                res = fit(fitter, mats, [fitter.datasets[0], kinem_dataset(fitter, ghm_val, ghm_err)],
                          args.subsample_seed)
                row.update(status='ok', penalty=res['penalty'], upsilon=res['upsilon'], probes=res['probes'],
                           p_per_cons=res['penalty'] / lib['cons'])
            except Exception as error:
                traceback.print_exc()
                row.update(status='failed', error=repr(error))
            row['seconds'] = time.perf_counter() - started
            stream.write(json.dumps(row) + '\n')
            stream.flush()
            print(f'[mockcal] {row["library"]} {mode} truth={truth} r={r} {row["status"]} '
                  f'P={row.get("penalty", float("nan")):.4f} Ups={row.get("upsilon", float("nan")):.4f} '
                  f'{row["seconds"]:.1f}s', flush=True)
    return 0


# --------------------------------------------------------------------------
# Summary
# --------------------------------------------------------------------------
def stats(values):
    import numpy
    values = numpy.asarray(values, dtype=float)
    if not len(values):
        return dict(n=0)
    q = numpy.percentile(values, [2.5, 16, 50, 84, 97.5])
    std = float(values.std(ddof=1)) if len(values) > 1 else None
    return dict(n=int(len(values)), mean=float(values.mean()), std=std,
                sem=std / len(values) ** 0.5 if std is not None else None,
                p2_5=float(q[0]), p16=float(q[1]), median=float(q[2]), p84=float(q[3]), p97_5=float(q[4]))


def tail_counts(values, threshold, upper=True):
    """Raw count of mocks at least as extreme as the observation, their number and the +1 fraction."""
    import numpy
    values = numpy.asarray(values, dtype=float)
    hits = int(numpy.sum(values >= threshold) if upper else numpy.sum(values <= threshold))
    return dict(hits=hits, n=int(len(values)), fraction=float((hits + 1) / (len(values) + 1)) if len(values) else None)


def tail_fraction(values, threshold, upper=True):
    """Fraction of mocks at least as extreme as the observation, with the +1 correction."""
    return tail_counts(values, threshold, upper)['fraction']


def read_fits(state_dir):
    rows = []
    for path in sorted(glob.glob(os.path.join(state_dir, 'fits_[0-9]*.jsonl'))):
        with open(path) as stream:
            rows += [json.loads(line) for line in stream if line.strip()]
    return rows


def completeness(rows, expected_keys, main):
    """Expected (library, truth, r, mode) fits against the rows: missing, failed, duplicated, unexpected."""
    from collections import Counter
    counts = Counter(row_key(r, main) for r in rows)
    ok = {row_key(r, main) for r in rows if r['status'] == 'ok'}
    expected = set(expected_keys)
    result = dict(expected=len(expected), ok=len(ok & expected), missing=len(expected - ok),
                  failed=sum(r['status'] != 'ok' for r in rows), duplicated=sum(c > 1 for c in counts.values()),
                  unexpected=len(set(counts) - expected))
    result['complete'] = result['missing'] == result['failed'] == result['duplicated'] == result['unexpected'] == 0
    return result


def summarize_rows(rows, prepared, expected_keys=None):
    obs = prepared['observed']
    ups_true = prepared['truth_upsilon']
    alias = prepared.get('e3_ba_alias')
    main = prepared.get('score_mode', 'none')
    ok_all = list({row_key(r, main): r for r in rows if r['status'] == 'ok'}.values())   # duplicates once
    ok = [r for r in ok_all if r.get('mode', main) == main]
    by = {}
    for r in ok:
        by[(r['library'], r['truth'], r['r'])] = r
    summary = dict(failed=sum(r['status'] != 'ok' for r in rows), fits=len(rows), score_mode=main,
                   E1={}, E1_pairs={}, E1N={}, E2={}, E3={})
    if expected_keys is not None:
        summary['completeness'] = completeness(rows, expected_keys, main)
    for variant in SCAN_VARIANTS:
        for truth in POINTS:
            lib = f'scan:{truth}:{variant}'
            own = [r for r in ok if r['library'] == lib and r['truth'] == truth]
            if own:
                p_obs = obs[lib]['penalty']
                tail = tail_counts([r['penalty'] for r in own], p_obs)
                summary['E1'][f'{truth}:{variant}'] = dict(
                    penalty=stats([r['penalty'] for r in own]), p_per_cons=stats([r['p_per_cons'] for r in own]),
                    upsilon_bias=stats([r['upsilon'] - ups_true[truth] for r in own]),
                    observed=p_obs, observed_upsilon=obs[lib]['upsilon'], cons=own[0]['cons'],
                    p_value=tail['fraction'], p_hits=tail['hits'], n=tail['n'])
            pairs = [(by.get((f'scan:compact:{variant}', truth, k)), by.get((f'scan:nearsph:{variant}', truth, k)))
                     for k in sorted({r['r'] for r in ok if r['truth'] == truth})]
            d = [c['penalty'] - n['penalty'] for c, n in pairs if c and n]
            if d:
                d_obs = obs[f'scan:compact:{variant}']['penalty'] - obs[f'scan:nearsph:{variant}']['penalty']
                le, ge = tail_counts(d, d_obs, upper=False), tail_counts(d, d_obs)
                summary['E2'][f'{truth}:{variant}'] = dict(
                    d=stats(d), observed=d_obs, frac_le_observed=le['fraction'], frac_ge_observed=ge['fraction'],
                    le_hits=le['hits'], ge_hits=ge['hits'], n=le['n'],
                    frac_compact_better=float(sum(x < 0 for x in d) / len(d)))
    for truth in POINTS:                     # 12/50 vs 25 apertures on the common (first) realizations
        base = f'scan:{truth}:{TRUTH_VARIANT}'
        for variant in SCAN_VARIANTS:
            lib = f'scan:{truth}:{variant}'
            common = sorted(k for (l, t, k) in by if l == lib and t == truth and (base, truth, k) in by)
            if variant != TRUTH_VARIANT and common:
                summary['E1_pairs'][f'{truth}:{variant}-{TRUTH_VARIANT}'] = dict(
                    upsilon=stats([by[(lib, truth, k)]['upsilon'] - by[(base, truth, k)]['upsilon'] for k in common]),
                    p_per_cons=stats([by[(lib, truth, k)]['p_per_cons'] - by[(base, truth, k)]['p_per_cons']
                                      for k in common]))
        plain = {r['r']: r for r in ok_all if r['library'] == base and r['truth'] == truth and r.get('mode') == 'none'
                 and main != 'none'}
        common = sorted(k for k in plain if (base, truth, k) in by)
        if common:
            summary['E1N'][truth] = dict(
                upsilon_bias_main=stats([by[(base, truth, k)]['upsilon'] - ups_true[truth] for k in common]),
                upsilon_bias_none=stats([plain[k]['upsilon'] - ups_true[truth] for k in common]),
                upsilon_main_minus_none=stats([by[(base, truth, k)]['upsilon'] - plain[k]['upsilon'] for k in common]),
                penalty_none=stats([plain[k]['penalty'] for k in common]),
                observed_none=obs.get(base + '@none'))
    for truth in POINTS:
        ba_lib = f'scan:{truth}:Ba-A25-q' if alias else f'e3:{truth}:Ba-A25-q'
        pa_lib = f'e3:{truth}:Pa-A25-q'
        x = [by[(pa_lib, truth, k)]['penalty'] - by[(ba_lib, truth, k)]['penalty']
             for (lib, t, k) in by if lib == pa_lib and t == truth and (ba_lib, truth, k) in by]
        if x:
            x_obs = obs[pa_lib]['penalty'] - obs[ba_lib]['penalty']
            tail = tail_counts(x, x_obs)
            summary['E3'][truth] = dict(x=stats(x), observed=x_obs, p_value=tail['fraction'], p_hits=tail['hits'],
                                        n=tail['n'], ba_library=ba_lib)
    return summary


def format_summary(summary, prepared):
    lines = [f"mockcal summary: fits={summary['fits']} failed={summary['failed']} intTime={prepared['int_time']} "
             f"score={summary.get('score_mode', 'none')} truth Upsilon={prepared['truth_upsilon']} "
             f"e3_ba_alias={prepared.get('e3_ba_alias')}"]
    if 'completeness' in summary:
        c = summary['completeness']
        lines.append(f"completeness: {'COMPLETE' if c['complete'] else 'INCOMPLETE'} ok={c['ok']}/{c['expected']} "
                     f"missing={c['missing']} failed={c['failed']} duplicated={c['duplicated']} unexpected={c['unexpected']}")
    lines.append('E1 (own library): P mock mean±std [16,84] | observed | #(P>=obs)/n p | P/cons | '
                 'Ups_fit-Ups*: mean±sem (std)')
    for key, e in summary['E1'].items():
        p, b = e['penalty'], e['upsilon_bias']
        lines.append(f"  {key:18s} {p['mean']:9.3f}±{p['std'] or 0:7.3f} [{p['p16']:.2f},{p['p84']:.2f}] | "
                     f"{e['observed']:9.3f} | {e.get('p_hits', '-')}/{e.get('n', p['n'])} {e['p_value']:.3f} | "
                     f"{e['p_per_cons']['mean']:.4f} (cons {e['cons']}) | "
                     f"{b['mean']:+.4f}±{b.get('sem') or 0:.4f} ({b['std'] or 0:.4f})")
    if summary.get('E1_pairs'):
        lines.append('E1 paired vs 25 apertures (common realizations): dUps mean±sem | dP/cons mean±sem | n')
        for key, e in summary['E1_pairs'].items():
            u, q = e['upsilon'], e['p_per_cons']
            lines.append(f"  {key:28s} {u['mean']:+.4f}±{u.get('sem') or 0:.4f} | {q['mean']:+.4f}±{q.get('sem') or 0:.4f}"
                         f" | {u['n']}")
    if summary.get('E1N'):
        lines.append(f"E1N (A25, same mocks): Ups bias {summary.get('score_mode')} | Ups bias none | "
                     f"{summary.get('score_mode')}-none (mean±sem) | n")
        for key, e in summary['E1N'].items():
            m, n, d = e['upsilon_bias_main'], e['upsilon_bias_none'], e['upsilon_main_minus_none']
            lines.append(f"  truth {key:8s} {m['mean']:+.4f}±{m.get('sem') or 0:.4f} | {n['mean']:+.4f}±{n.get('sem') or 0:.4f}"
                         f" | {d['mean']:+.4f}±{d.get('sem') or 0:.4f} | {d['n']}")
    lines.append('E2 (D = P_compact - P_nearsph): mock mean±std | observed | #(D<=obs) | #(D>=obs) | n | frac compact better')
    for key, e in summary['E2'].items():
        d = e['d']
        lines.append(f"  truth {key:18s} {d['mean']:+8.3f}±{d['std'] or 0:6.3f} | {e['observed']:+8.3f} | "
                     f"{e.get('le_hits', '-')} ({e['frac_le_observed']:.3f}) | {e.get('ge_hits', '-')} "
                     f"({e['frac_ge_observed']:.3f}) | {e.get('n', d['n'])} | {e['frac_compact_better']:.2f}")
    lines.append('E3 (X = P_Pa - P_Ba, A25-q): mock mean±std | observed | #(X>=obs)/n p')
    for key, e in summary['E3'].items():
        x = e['x']
        lines.append(f"  truth {key:8s} {x['mean']:+8.3f}±{x['std'] or 0:6.3f} | {e['observed']:+8.3f} | "
                     f"{e.get('p_hits', '-')}/{e.get('n', x['n'])} {e['p_value']:.3f}")
    return '\n'.join(lines) + '\n'


def plot_summary(rows, prepared, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    main = prepared.get('score_mode', 'none')
    ok = [r for r in rows if r['status'] == 'ok' and r.get('mode', main) == main]
    obs = prepared['observed']
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, variant in zip(axes[0], SCAN_VARIANTS):
        for truth, color in zip(POINTS, ('C0', 'C1')):
            values = [r['penalty'] for r in ok if r['experiment'] == 'E1' and r['variant'] == variant and r['truth'] == truth]
            if values:
                ax.hist(values, bins=20, alpha=0.5, color=color, label=f'mock {truth}')
            ax.axvline(obs[f'scan:{truth}:{variant}']['penalty'], color=color, ls='--')
        ax.set(title=f'E1 {variant}', xlabel='penalty')
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8)
    by = {(r['library'], r['truth'], r['r']): r for r in ok}
    for ax, variant in zip(axes[1], SCAN_VARIANTS):
        d_obs = obs[f'scan:compact:{variant}']['penalty'] - obs[f'scan:nearsph:{variant}']['penalty']
        for truth, color in zip(POINTS, ('C0', 'C1')):
            d = [by[(f'scan:compact:{variant}', truth, k)]['penalty'] - by[(f'scan:nearsph:{variant}', truth, k)]['penalty']
                 for (lib, t, k) in by if lib == f'scan:compact:{variant}' and t == truth
                 and (f'scan:nearsph:{variant}', truth, k) in by]
            if d:
                ax.hist(d, bins=20, alpha=0.5, color=color, label=f'truth {truth}')
        ax.axvline(d_obs, color='k', ls='--', label='observed')
        ax.set(title=f'E2 {variant}', xlabel='P_compact - P_nearsph')
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def summarize(args, cfg=None, validation=None):
    with open(os.path.join(args.state_dir, 'prepared.json')) as stream:
        prepared = json.load(stream)
    expected = None
    if cfg is not None:
        if 'run_manifest' in prepared:
            check_prepared_context(cfg, prepared, args, validation)
        expected = [job_key(j) for j in plan_jobs(cfg, args, prepared.get('e3_ba_alias') is not False)]
    rows = read_fits(args.state_dir)
    summary = summarize_rows(rows, prepared, expected)
    write_json(os.path.join(args.state_dir, 'report_mockcal.json'), dict(summary=summary, prepared=prepared))
    text = format_summary(summary, prepared)
    with open(os.path.join(args.state_dir, 'report_mockcal.txt'), 'w') as stream:
        stream.write(text)
    plot_summary(rows, prepared, os.path.join(args.state_dir, 'mockcal.png'))
    print(text, end='')
    return 0


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0], allow_abbrev=False)
    parser.add_argument('--source-report', required=True, help='report_dscmp.json of the aperture scan (saved libraries)')
    parser.add_argument('--e3-report', default=None, help='report_dscmp.json of the Ba-A25-q,Pa-A25-q run (E3)')
    parser.add_argument('--experiments', type=parse_experiments, default=list(EXPERIMENTS))
    parser.add_argument('--realizations', type=int, default=100, help='mocks per truth for 25 apertures and E3')
    parser.add_argument('--realizations-other', type=int, default=50, help='mocks per truth for 12 and 50 apertures')
    parser.add_argument('--state-dir', required=True)
    parser.add_argument('--base-dir', default=HERE, help='directory the report library paths are relative to')
    parser.add_argument('--n_threads', type=int, default=None)
    parser.add_argument('--seed', type=int, default=20261117, help='mock seed base (+1000*truth + r)')
    parser.add_argument('--subsample-seed', type=int, default=20261001)
    parser.add_argument('--require-psf0-mixture', action='store_true',
                        help='refuse libraries whose report is not spatial psf=0 with mixture scoring')
    parser.add_argument('--pair-report', default=None,
                        help='report_pair.json of run_velocity_pair.py: prepare check C5 (same matrices, both modes)')
    step = parser.add_mutually_exclusive_group(required=True)
    step.add_argument('--dry-run', action='store_true')
    step.add_argument('--prepare', action='store_true')
    step.add_argument('--smoke', action='store_true', help='2 mocks per truth, 25 apertures only (fits_smoke.jsonl)')
    step.add_argument('--shard', type=parse_shard, default=None, metavar='i/K')
    step.add_argument('--summarize', action='store_true')
    args = parser.parse_args(argv)
    if args.realizations < 1 or args.realizations_other < 1 or args.realizations_other > args.realizations:
        parser.error('1 <= --realizations-other <= --realizations')
    return args


def main(argv=None):
    args = parse_args(argv)
    os.makedirs(args.state_dir, exist_ok=True)
    try:
        cfg = load_config(args)
        if args.subsample_seed != cfg['subsample_seed']:
            raise ConfigError(f'--subsample-seed {args.subsample_seed} != scan {cfg["subsample_seed"]}')
        validation = validate_libraries(cfg, args.base_dir)
        if args.summarize:
            return summarize(args, cfg, validation)
        if args.pair_report:
            check_pair_report(cfg, args)
        jobs = plan_jobs(cfg, args)
        print(f"[mockcal] incl={cfg['incl']:g} intTime={cfg['int_time']:g} libraries={len(cfg['libs'])} "
              f"score={cfg['score_mode']} experiments={args.experiments} fits={len(jobs)} "
              f"({', '.join(f'{e}:{sum(j[3] == e for j in jobs)}' for e in args.experiments)})", flush=True)
        for name, same in sorted(validation['ic_same_as_truth'].items()):
            print(f'  ic {name}: {"same as" if same else "DIFFERENT from"} the truth library', flush=True)
        if args.dry_run:
            return 0
        if args.prepare:
            return prepare(cfg, args, validation)
        if args.smoke:
            smoke = smoke_args(args)
            smoke.realizations = 2
            return run_shard(cfg, smoke, 'smoke', 0, 1, validation)
        return run_shard(cfg, args, str(args.shard[0]), *args.shard, validation)
    except ConfigError as error:
        print(f'ERROR: {error}', file=sys.stderr)
        return 2


def smoke_args(args):
    """Smoke: E1/E2/E3 (and E1N) on 25 apertures only (scan Ba-A12-q / Ba-A50-q get 0 mocks)."""
    smoke = copy.copy(args)
    smoke.realizations_other = 0
    return smoke


if __name__ == '__main__':
    sys.exit(main())
