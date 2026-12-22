#!/usr/bin/env python3
"""Checks of the gh_id definitions of the observed GH data on two finalists (not production).

gh_id of Fornax_P21_PCA_w3Sersic_orblib_exp.py (Q34/Q35, DECISIONS 2026-11-12):
  0  nominal: the observed stars are binned by the model Target (symmetry 't'); the doubled
     copy (-X,-Y,-vl) gets bootstrap noise independent of the original;
  1  observational Target symmetry 'n'; the doubled copy gets the negative of the original's
     deviate; model Targets (KinemDatasetGH) keep 't' -> stored gh_id=0 libraries stay valid;
  2  as 1, and the model Targets are 'n' too -> new matrices, integrated afresh, never stored;
  3  as 0 (data 't'), but with the paired noise of the doubled copy (Q35 alone; libraries valid);
  4  data as 3, model Targets 'a' (azimuth-randomised, the symmetry of the axisymmetric potential;
     Q36) -> new matrices, integrated afresh, never stored.

run_ghid1_reuse.py   (mode reuse, gh_id=1) and run_ghid3_reuse.py (mode reuse, gh_id=3): load
    the existing libraries of both points and never integrate (agama.orbit is blocked); a
    gh_id=0 control runs on the same library.
run_ghid2_rebuild.py (mode rebuild, gh_id=2) and run_ghid4_rebuild.py (gh_id=4): integrate both
    points afresh with
    agama.setRandomSeed(<seed of the selected row>) first, i.e. the IC stream of the stored
    library, and compares the sampled ICs with a local copy of that library if there is one.
    `--int-times 100,300,1000` repeats it per integration time (Tcirc; the ICs do not depend on
    it), `--with-t-model` adds the 't' model with the same data (gh_id=1 for 2, 3 for 4) on the
    same ICs, `--family` restricts points.

Points: the best near-spherical (Q >= --nearsph-q-min, any alpha) and the best compact
(Q <= --compact-q-max) row with the IC seed --seed and frozen beta=3 of the isolated search
tables (search.tsv, l24 runs). History: ghcheck_<hostname_proc>.txt in the state directory;
hostname_proc carries d1_nb250_gh<N>_l24n184_ser0, and the file matches no pool glob (rows
with an explicit alpha must not enter an alpha=2 pool). Report: report_ghcheck.json/.txt.
`--dry-run` (standard library only) prints the points and where their libraries are.
"""
import argparse
import csv
import datetime
import glob
import json
import os
import re
import socket
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_single_model as rsm  # noqa: E402

# gh_ids per mode: reuse needs model Targets 't' (stored gh_id=0 libraries), rebuild model 'n'/'a'.
MODES = {'reuse': (1, 3), 'rebuild': (2, 4)}
# rebuild gh_id -> the 't' model with the same observed data (optional companion on the same ICs).
T_COMPANION = {2: 1, 4: 3}
SOURCE_TAG = 'd1_nb250_gh0_l24n184_ser0'
DEFAULT_SEARCH = ('../results/logs/*/*_i{incl:.1f}_*/search.tsv',
                  '../results/logs/*/*_i{incl:.1f}_*/*/search.tsv')
DEFAULT_LIBRARY_DIRS = ('orblib', 'orblib_tycho')
FROZEN_BETA = 3.0
GH_COLUMNS = ('v', 'sigma', 'h3', 'h4', 'h5', 'h6')
GEOM_RE = re.compile(r'_geom[0-9a-f]{8}_')


class ConfigError(RuntimeError):
    pass


# --------------------------------------------------------------------------
# Point selection and library lookup (standard library only)
# --------------------------------------------------------------------------
def _optional(value):
    return None if value in (None, '') else float(value)


def read_search_rows(paths):
    rows = []
    for path in sorted(set(paths)):
        if SOURCE_TAG not in path:
            continue
        with open(path, newline='') as stream:
            for record in csv.DictReader(stream, delimiter='\t'):
                if record.get('status') != 'ok' or record.get('kind') == 'prior' or not record.get('seed'):
                    continue
                try:
                    row = {key: float(record[key]) for key in ('Q', 'gh', 'rh', 'rho0', 'penalty', 'upsilon')}
                    row.update(seed=int(record['seed']), alpha=_optional(record.get('alpha')),
                               beta=_optional(record.get('beta')))
                except (KeyError, TypeError, ValueError):
                    continue
                row.update(library=record.get('library') or '',
                           source=f"{os.path.basename(os.path.dirname(path))}/search.tsv:id{record.get('id')}")
                rows.append(row)
    return rows


def select_points(rows, seed, nearsph_q_min, compact_q_max):
    usable = [r for r in rows if r['seed'] == seed and r['beta'] in (None, FROZEN_BETA)]
    families = dict(nearsph=lambda r: r['Q'] >= nearsph_q_min, compact=lambda r: r['Q'] <= compact_q_max)
    points = {}
    for family, member in families.items():
        candidates = sorted((r for r in usable if member(r)), key=lambda r: r['penalty'])
        if not candidates:
            raise ConfigError(f'no {family} row with seed={seed} and beta in (none, {FROZEN_BETA})')
        points[family] = dict(candidates[0], family=family)
    return points


def point_params(point):
    params = {key: point[key] for key in rsm.PARAM_KEYS}
    params.update({key: point[key] for key in ('alpha', 'beta') if point[key] is not None})
    return params


def strip_geom(name):
    return GEOM_RE.sub('_geom*_', name)


def find_library(name, directories):
    """Exact name first, then the same physics key with any GEOM_HASH (another host)."""
    if not name.startswith('orblib_') or not name.endswith('.npz'):
        return None
    for exact in (True, False):
        for directory in directories:
            pattern = os.path.join(directory, name if exact else strip_geom(name))
            found = sorted(glob.glob(pattern))
            if found:
                return found[0]
    return None


def plan(args):
    patterns = args.search or [p.format(incl=args.incl) for p in DEFAULT_SEARCH]
    rows = read_search_rows(p for pattern in patterns for p in glob.glob(pattern))
    points = select_points(rows, args.seed, args.nearsph_q_min, args.compact_q_max)
    family = getattr(args, 'family', 'both')
    points = {f: p for f, p in points.items() if family in (f, 'both')}
    for point in points.values():
        point['library_path'] = find_library(point['library'], args.library_dir)
    config = dict(mode=args.mode, gh_id=args.gh_id, search=patterns, rows=len(rows), points=points)
    if args.mode == 'rebuild':
        config.update(int_times=list(args.int_times),
                      models=[f'gh{args.gh_id}'] + ([f'gh{T_COMPANION[args.gh_id]}'] if args.with_t_model else []))
    return config


def format_plan(config):
    lines = [f"ghcheck {config['mode']} gh_id={config['gh_id']}: {config['rows']} rows"]
    if config['mode'] == 'rebuild':
        count = len(config['points']) * len(config['int_times']) * len(config['models'])
        lines.append(f"  integrations: {count} = points x intTime {config['int_times']} (Tcirc) "
                     f"x models {config['models']}; cost ~ intTime")
    for family, p in config['points'].items():
        shape = ''.join(f' {k}={p[k]!r}' for k in ('alpha', 'beta') if p[k] is not None)
        lines.append(f"  {family:8s} P={p['penalty']:.9f} Ups={p['upsilon']:.6f} Q={p['Q']!r} gh={p['gh']!r} "
                     f"rh={p['rh']!r} rho0={p['rho0']!r}{shape} seed={p['seed']} ({p['source']})")
        lines.append(f"           library {p['library'] or '-'}: {p['library_path'] or 'NOT FOUND'}")
    return '\n'.join(lines) + '\n'


# --------------------------------------------------------------------------
# Harness, guards, checks
# --------------------------------------------------------------------------
class OrbitGuard:
    """Proxy for the harness's `agama`: blocks orbit integration (reuse) or keeps the ICs."""

    def __init__(self, agama, allow):
        self._agama, self._allow, self.ic = agama, allow, None

    def __getattr__(self, name):
        return getattr(self._agama, name)

    def orbit(self, *args, **kwargs):
        if not self._allow:
            raise RuntimeError('ghcheck reuse: orbit integration is blocked, the library must be reused')
        self.ic = kwargs.get('ic')
        return self._agama.orbit(*args, **kwargs)


def load_harness(args, gh_id, reuse, extra=(), name=None, save=False, path=None):
    """Import the harness once more with --gh-id and optional extra CLI (e.g. --data-sym bi
    --model-sym a); `name` keeps several imports apart in sys.modules; `save` adds --save-orblib;
    `path` selects another harness file (default: the experimental harness)."""
    import importlib.util
    path = path or rsm.EXP_SCRIPT
    argv = sys.argv[:]
    sys.argv = [path, '--incl', repr(float(args.incl)), '--suffix', args.suffix,
                '--orblib-dir', args.orblib_dir, '--no-resume', '--l24', '--gh-id', str(gh_id)]
    if reuse:
        sys.argv.append('--reuse-orblib')
    if save:
        sys.argv.append('--save-orblib')
    if args.n_threads is not None:
        sys.argv += ['--n_threads', str(args.n_threads)]
    sys.argv += list(extra)
    # A second harness import in this process: torch allows set_num_interop_threads only
    # once, and the first import already set it to the harness value 1.
    torch = sys.modules.get('torch')
    interop = None
    if torch is not None and torch.get_num_interop_threads() == 1:
        interop, torch.set_num_interop_threads = torch.set_num_interop_threads, lambda n: None
    try:
        name = name or f'orblib_exp_gh{gh_id}'
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    finally:
        sys.argv = argv
        if interop is not None:
            torch.set_num_interop_threads = interop
    if mod.GH_ID != gh_id or mod.SAVE_ORBLIB != save or mod.REUSE_ORBLIB != reuse or mod.POT_TAG != '_l24n184':
        raise ConfigError(f'harness gh_id={gh_id} did not load with the expected settings')
    data, model, _ = mod.GH_VARIANTS[gh_id] if getattr(mod, 'DATA_SYM', 'legacy') == 'legacy' else ('n', mod.MODEL_SYMMETRY, True)
    if (mod.DATA_SYMMETRY, mod.kinemParams2['symmetry'],
            mod.datasets[1].target_params['symmetry']) != (data, model, model):
        raise ConfigError(f'gh_id={gh_id}: Target symmetries differ from GH_VARIANTS')
    return mod


def pairs_complete(mod):
    """Every star of the doubled sample appears exactly as +1 and -1 copy (both or none cut)."""
    import numpy
    stars = mod.xy_a2vleP_P21
    plus = numpy.bincount(stars['src'][stars['sgn'] > 0], minlength=len(mod.P21))
    minus = numpy.bincount(stars['src'][stars['sgn'] < 0], minlength=len(mod.P21))
    return bool(((plus == minus) & (plus <= 1)).all()) if mod.DOUBLE else bool((plus <= 1).all())


def data_summary(mod, reference=None):
    v, e = mod.ghm_val_P21[:, list(mod.ind)], mod.ghm_err_P21[:, list(mod.ind)]
    summary = dict(gh_id=mod.GH_ID, data_symmetry=mod.DATA_SYMMETRY, model_symmetry=mod.MODEL_SYMMETRY,
                   paired_bootstrap=bool(mod.PAIRED_BOOT), pairs_complete=pairs_complete(mod),
                   mean_sigma_kms=float(v[:, 1].mean() * mod.vscale), num_dof=int(sum(
                       int((d.cons_err > 0).sum()) for d in mod.datasets)))
    if reference is not None:
        rv, re_ = (reference.ghm_val_P21[:, list(reference.ind)], reference.ghm_err_P21[:, list(reference.ind)])
        ratio = e / re_
        summary.update(shift_vs_gh0=float((((v - rv) / re_) ** 2).sum()),
                       err_ratio_vs_gh0=dict(mean=float(ratio.mean()), min=float(ratio.min()),
                                             max=float(ratio.max()),
                                             **{c: float(x) for c, x in zip(GH_COLUMNS, ratio.mean(axis=0))}))
    return summary


def expected_metadata(mod, params):
    import hashlib
    expected = dict(params, incl=float(mod.incl), double=int(mod.DOUBLE), n_bin=mod.N_BIN,
                    ser_id=mod.SER_ID, numOrbits=int(mod.numOrbits), intTime=float(mod.intTime),
                    degree=mod.degree, ghorder=mod.ghorder,
                    gridv_md5=hashlib.md5(mod.gridv.tobytes()).hexdigest(), gridv_dtype=mod.gridv.dtype.str)
    return expected


def library_shapes(path):
    import zipfile
    import orblib_storage
    with zipfile.ZipFile(path) as archive:
        result = {}
        for member in ('matrix_dens', 'matrix_kinem'):
            with archive.open(member + '.npy') as stream:
                result[member] = tuple(orblib_storage.npy_header(stream)['shape'])
    return result


def link_library(mod, args, point, params):
    """Validate the source library and expose it under the local name in the isolated store."""
    import orblib_storage
    local_name, local_path = mod.orblib_key(*(params[k] for k in rsm.PARAM_KEYS),
                                            **{k: params[k] for k in ('alpha', 'beta') if k in params})
    source = point['library_path']
    info = dict(local_name=local_name, source=source, source_name=point['library'])
    if source is None:
        raise ConfigError(f"library {point['library'] or '(none recorded)'} not found in {args.library_dir}")
    if strip_geom(os.path.basename(source)) != strip_geom(local_name):
        raise ConfigError(f'{source}: physics key differs from the local key {local_name}')
    info['foreign_geometry'] = os.path.basename(source) != local_name
    if info['foreign_geometry'] and not args.allow_foreign_geometry:
        raise ConfigError(f'{source} was built with another GEOM_HASH (another host) than {local_name}; '
                          'pass --allow-foreign-geometry to use it')
    metadata = orblib_storage.metadata(source, deep=False)
    if not orblib_storage.compatible_metadata(metadata, expected_metadata(mod, params)):
        raise ConfigError(f'{source}: metadata differ from the evaluation')
    shapes = library_shapes(source)
    wanted = dict(matrix_dens=(int(mod.numOrbits), len(mod.datasets[0].target)),
                  matrix_kinem=(int(mod.numOrbits), len(mod.datasets[1].target)))
    if shapes != wanted:
        raise ConfigError(f'{source}: matrix shapes {shapes} differ from the targets {wanted}')
    if os.path.lexists(local_path):
        if os.path.realpath(local_path) != os.path.realpath(source):
            raise ConfigError(f'{local_path} exists and is not {source}')
    else:
        os.symlink(os.path.abspath(source), local_path)
    return info


def compare_ic(ic, path):
    import numpy
    if ic is None or path is None:
        return dict(ic_identical=None)
    with numpy.load(path) as npz:
        stored = numpy.asarray(npz['ic'])
    if stored.shape != numpy.shape(ic):
        return dict(ic_identical=False, ic_library=path, ic_shape=list(stored.shape))
    return dict(ic_identical=bool(numpy.array_equal(stored, ic)), ic_library=path,
                ic_max_abs_diff=float(numpy.abs(stored - ic).max()))


def evaluate(mod, params, history, args, ic_seed=None, int_time=None):
    """One evaluation; int_time (in Tcirc) is passed to the objective as `intTime` and must be
    the value the harness records in the history block."""
    import functools
    import numpy
    objective = mod.halo_IC_lib_weights_pca_fixed
    if int_time is not None:
        mod.halo_IC_lib_weights_pca_fixed = functools.partial(objective, intTime=float(int_time))
    try:
        run = rsm.run_protocol(mod, 'exp', params, dict(pool=history, side=history),
                               args.subsample_seed, numpy.random.default_rng, ic_seed=ic_seed)
    finally:
        mod.halo_IC_lib_weights_pca_fixed = objective
    result = {key: run.get(key) for key in ('penalty', 'upsilon', 'probes', 'wall_s', 'orbit_s',
                                            'sample_s', 'load_s', 'solveopt_total_s', 'peak_rss_mb',
                                            'reused', 'saved', 'save_s', 'size_mb', 'omp_threads')}
    if int_time is not None:
        recorded = ((rsm.parse_last_block(history, mod.hostname_proc) or {}).get('orbitlib') or {}).get('intTime')
        if recorded != float(int_time):
            raise ConfigError(f'history block records intTime={recorded!r}, requested {int_time!r}')
        result['int_time'] = float(int_time)
    return result


# --------------------------------------------------------------------------
# Driver and report
# --------------------------------------------------------------------------
def write_report(report, state_dir):
    report['updated'] = datetime.datetime.now().isoformat(timespec='seconds')
    path = os.path.join(state_dir, 'report_ghcheck.json')
    with open(path + '.tmp', 'w') as stream:
        json.dump(report, stream, indent=1, sort_keys=True, default=str)
    os.replace(path + '.tmp', path)
    with open(os.path.join(state_dir, 'report_ghcheck.txt'), 'w') as stream:
        stream.write(format_report(report))


def format_report(report):
    lines = [f"ghcheck {report['mode']} gh_id={report['gh_id']} status={report['status']} "
             f"host={report['host']} GEOM_HASH={report.get('geom_hash')}"]
    for name, data in report.get('data', {}).items():
        lines.append(f"  data {name}: " + ' '.join(f'{k}={v}' for k, v in sorted(data.items())))
    for family, entry in report['points'].items():
        lines.append(f"  {family}: ref P={entry['reference_penalty']:.9f} ({entry['source']})")
        for name, result in entry.get('results', {}).items():
            lines.append(f"    {name:8s} P={result['penalty']:.9f} Ups={result['upsilon']:.6f} "
                         f"reused={result['reused']} orbit_s={result['orbit_s']} wall_s={result['wall_s']:.1f}")
        for key, value in entry.get('deltas', {}).items():
            lines.append(f'    {key} = {value:+.9f}')
        if entry.get('library'):
            lines.append('    library: ' + ' '.join(f'{k}={v}' for k, v in sorted(entry['library'].items())))
        for name, ic in (entry.get('ic') or {}).items():
            lines.append(f'    ic {name}: ' + ' '.join(f'{k}={v}' for k, v in sorted(ic.items())))
        if entry.get('error'):
            lines.append(f"    error: {entry['error']}")
    return '\n'.join(lines) + '\n'


def run(args, config):
    import orblib_storage
    mode, gh_id = args.mode, config['gh_id']
    os.makedirs(args.state_dir, exist_ok=True)
    os.makedirs(args.orblib_dir, exist_ok=True)
    mods = {f'gh{gh_id}': load_harness(args, gh_id, reuse=(mode == 'reuse'))}
    if mode == 'reuse' and not args.no_control:
        mods['gh0'] = load_harness(args, 0, reuse=True)
    if mode == 'rebuild' and args.with_t_model:
        companion = T_COMPANION[gh_id]                       # model 't' on the same ICs, not stored
        mods[f'gh{companion}'] = load_harness(args, companion, reuse=False)
    main = mods[f'gh{gh_id}']
    store = orblib_storage.Store(main.ORBLIB_DIR, int(os.environ.get('ORBLIB_RESERVE_BYTES', '2000000000')),
                                 save_slots=int(os.environ.get('ORBLIB_SAVE_SLOTS', '2')))
    guards = {}
    for mod in mods.values():
        rsm.prepare_module(mod, store)
        guards[mod.GH_ID] = mod.agama = OrbitGuard(mod.agama, allow=(mode == 'rebuild'))
    report = dict(mode=mode, gh_id=gh_id, status='started', host=os.environ.get('HOSTNAME_SUFFIX', socket.gethostname()),
                  started=datetime.datetime.now().isoformat(timespec='seconds'), args=vars(args),
                  geom_hash=main.GEOM_HASH, hostname_proc={k: m.hostname_proc for k, m in mods.items()},
                  evaluation_context={k: m.EVALUATION_CONTEXT for k, m in mods.items()},
                  data={k: data_summary(m, mods.get('gh0') if k != 'gh0' else None) for k, m in mods.items()},
                  points={})
    histories = {k: os.path.join(args.state_dir, f'ghcheck_{m.hostname_proc}.txt') for k, m in mods.items()}
    report['history'] = histories
    failed = 0
    for family, point in config['points'].items():
        params = point_params(point)
        entry = report['points'][family] = dict(params=params, reference_penalty=point['penalty'],
                                                reference_upsilon=point['upsilon'], source=point['source'],
                                                seed=point['seed'], results={}, deltas={})
        try:
            if mode == 'reuse':
                keys = {m.orblib_key(*(params[k] for k in rsm.PARAM_KEYS),
                                     **{k: params[k] for k in ('alpha', 'beta') if k in params})
                        for m in mods.values()}
                if len(keys) != 1:
                    raise ConfigError(f'gh_id=0 and gh_id={gh_id} expect different libraries: {sorted(keys)}')
                entry['library'] = link_library(main, args, point, params)
                for name in [k for k in ('gh0',) if k in mods] + [f'gh{gh_id}']:
                    print(f'[ghcheck] {family} {name} (library reuse)', flush=True)
                    result = entry['results'][name] = evaluate(mods[name], dict(params), histories[name], args)
                    if not result['reused']:
                        raise ConfigError(f'{name}: library was not reused')
                    write_report(report, args.state_dir)
            else:
                entry['ic'] = {}
                for int_time in args.int_times:
                    for name in config['models']:
                        mod, key = mods[name], f'{name}_T{int_time:g}'
                        print(f'[ghcheck] {family} {key} (fresh integration, ic_seed={point["seed"]}, '
                              f'intTime={int_time:g} Tcirc)', flush=True)
                        guards[mod.GH_ID].ic = None
                        entry['results'][key] = evaluate(mod, dict(params), histories[name], args,
                                                         ic_seed=point['seed'], int_time=int_time)
                        entry['ic'][key] = compare_ic(guards[mod.GH_ID].ic, point['library_path'])
                        guards[mod.GH_ID].ic = None
                        write_report(report, args.state_dir)
                    for name in config['models'][1:]:
                        entry['deltas'][f'gh{gh_id}_minus_{name}_T{int_time:g}'] = (
                            entry['results'][f'gh{gh_id}_T{int_time:g}']['penalty']
                            - entry['results'][f'{name}_T{int_time:g}']['penalty'])
            results = entry['results']
            for name, result in results.items():
                entry['deltas'][f'{name}_minus_ref'] = result['penalty'] - point['penalty']
            if 'gh0' in results:
                entry['deltas'][f'gh{gh_id}_minus_gh0'] = results[f'gh{gh_id}']['penalty'] - results['gh0']['penalty']
        except orblib_storage.StorageStop:
            raise
        except Exception as error:
            traceback.print_exc()
            entry['error'], failed = repr(error), failed + 1
        write_report(report, args.state_dir)
    report['status'] = 'failed' if failed else 'ok'
    write_report(report, args.state_dir)
    print(format_report(report), end='', flush=True)
    return 1 if failed else 0


def parse_int_times(spec):
    try:
        values = [float(item) for item in spec.split(',') if item.strip()]
    except ValueError:
        values = []
    if not values or len(set(values)) != len(values) or not all(0 < v <= 10000 for v in values):
        raise argparse.ArgumentTypeError(f'bad --int-times {spec!r}: distinct values in (0, 10000] Tcirc')
    return values


def parse_args(argv, mode, gh_id=None):
    gh_id = MODES[mode][0] if gh_id is None else gh_id
    if gh_id not in MODES[mode]:
        raise ValueError(f'gh_id={gh_id} is not a {mode} variant {MODES[mode]}')
    stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0], allow_abbrev=False)
    parser.add_argument('--incl', type=float, default=90.0)
    parser.add_argument('--search', action='append', default=None, metavar='GLOB',
                        help='search.tsv files (default: isolated l24 runs under ../results/logs)')
    parser.add_argument('--seed', type=int, default=42, help='IC seed of the selected rows')
    parser.add_argument('--nearsph-q-min', type=float, default=0.8)
    parser.add_argument('--compact-q-max', type=float, default=0.5)
    parser.add_argument('--library-dir', action='append', default=None, metavar='DIR',
                        help=f'where existing libraries are looked up (default: {", ".join(DEFAULT_LIBRARY_DIRS)})')
    parser.add_argument('--orblib-dir', default=None, help='isolated harness store (symlinks, store state)')
    parser.add_argument('--state-dir', default=None)
    parser.add_argument('--suffix', default=f'ghcheck{gh_id}')
    parser.add_argument('--n_threads', type=int, default=None)
    parser.add_argument('--subsample-seed', type=int, default=20261001)
    parser.add_argument('--dry-run', action='store_true')
    if mode == 'reuse':
        parser.add_argument('--allow-foreign-geometry', action='store_true',
                            help='accept a library built on another host (other GEOM_HASH, same physics key)')
        parser.add_argument('--no-control', action='store_true', help='skip the gh_id=0 control')
    else:
        parser.add_argument('--int-times', type=parse_int_times, default=[100.0], metavar='T1,T2,...',
                            help='integration times in Tcirc (default 100 = the stored libraries)')
        parser.add_argument('--family', choices=('nearsph', 'compact', 'both'), default='both')
        parser.add_argument('--with-t-model', '--with-gh1', dest='with_t_model', action='store_true',
                            help="also the 't' model with the same data and ICs (gh_id=1 for 2, 3 for 4) "
                                 'at every intTime')
    args = parser.parse_args(argv)
    args.mode, args.gh_id = mode, gh_id
    args.library_dir = args.library_dir or list(DEFAULT_LIBRARY_DIRS)
    args.orblib_dir = args.orblib_dir or os.path.join('orblib_ghcheck', f'{mode}_gh{gh_id}_{stamp}')
    args.state_dir = args.state_dir or os.path.join('..', 'results', 'logs', 'ghcheck', f'{mode}_gh{gh_id}_{stamp}')
    return args


def main(mode, argv=None, gh_id=None):
    args = parse_args(argv, mode, gh_id)
    try:
        config = plan(args)
    except ConfigError as error:
        print(f'ERROR: {error}', file=sys.stderr)
        return 2
    print(format_plan(config), end='', flush=True)
    missing = [f for f, p in config['points'].items() if p['library_path'] is None]
    if args.dry_run:
        return 0
    if mode == 'reuse' and missing:
        print(f'ERROR: no library for {missing}; copy it into one of {args.library_dir}', file=sys.stderr)
        return 2
    started = time.perf_counter()
    code = run(args, config)
    print(f'[ghcheck] wall {time.perf_counter() - started:.0f} s, report in {args.state_dir}', flush=True)
    return code
