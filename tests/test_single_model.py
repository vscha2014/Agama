"""Single-model check: run_single_model.py and launch_single_model.sh.

No AGAMA, docker or cloud: the runner is driven against the real objective
function of the experimental script (extracted through ast) with fake AGAMA
objects, and the orchestrator against stubbed external commands.
"""
import argparse
import ast
import contextlib
import datetime
import fcntl
import glob
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import zipfile
from types import SimpleNamespace

import numpy
import pytest
from scipy.optimize import minimize_scalar


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'py/Fornax_P21_PCA_w3Sersic_orblib_exp.py'
RUNNER_PATH = ROOT / 'py/run_single_model.py'
LAUNCHER = ROOT / 'py/launch_single_model.sh'
TREE = ast.parse(SCRIPT.read_text())


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


runner = load('run_single_model', RUNNER_PATH)
storage = load('orblib_storage', ROOT / 'py/orblib_storage.py')


class ModuleView:
    """Attribute view of an exec namespace, so the runner patches the very
    globals the extracted functions read."""

    def __init__(self, namespace):
        object.__setattr__(self, '_ns', namespace)

    def __getattr__(self, name):
        try:
            return self._ns[name]
        except KeyError:
            raise AttributeError(name)

    def __setattr__(self, name, value):
        self._ns[name] = value


HISTORY_ROW = '90.000 0.3 0.1 2.5 80.0 0.6 1.30 2026-06-16 19:18:09.9\n'


def write_history(directory):
    """Synthetic production history (made-up numbers) for the default reference."""
    (directory / '4UpsBoTorch_PCA_Sersic_test_p0.txt').write_text('# Server: test\n' + HISTORY_ROW)


def args_for(tmp_path, **overrides):
    argv = ['--suffix', 'singleTr0', '--orblib-dir', str(tmp_path / 'orblib_single/T_r0'),
            '--report', str(tmp_path / 'report.json')]
    for key, value in overrides.items():
        argv += [f"--{key.replace('_', '-')}", str(value)]
    return runner.parse_args(argv)


# --------------------------------------------------------------------------
# Reference rows
# --------------------------------------------------------------------------
def test_reference_rows_in_all_layouts(tmp_path):
    (tmp_path / '4Ups_a.txt').write_text(
        '# header\n'
        '90.000 0.3 0.0 2.4 90.0 0.65 1.30 2026-06-16 19:18:09.9\n'
        '90.000 0.3 0.0 2.4 90.0 0.65 -1.0 2026-06-16 19:18:09.9\n'      # negative penalty
        '90.000 0.3 0.0 2.4 90.0 0.65 nan 2026-06-16 19:18:09.9\n'       # non-finite
        '85.000 0.3 0.0 2.4 90.0 0.65 0.50 2026-06-16 19:18:09.9\n'      # other incl
        'Error with parameters\n')
    (tmp_path / 'J_factor_x_theta0.5.txt').write_text(
        '90.0 0.27 0.0 2.41 90.4 0.66 59.6 1.25 3e18 18.5\n')
    (tmp_path / 'Jcomputed_from_raw_theta0.5.txt').write_text(
        '90.0 0.26 0.0 2.42 91.0 0.64 58.0 1.24 3e18 18.6 2\n'
        '90.0 0.26 0.0 2.42 91.0 0.0 58.0 1.00 3e18 18.6 2\n')           # Upsilon 0
    best = runner.best_reference(glob.glob(str(tmp_path / '*.txt')), 90.0)
    assert best['penalty'] == 1.24 and best['upsilon'] == 0.64 and best['Q'] == 0.26
    assert best['source'].startswith('Jcomputed_from_raw_theta0.5.txt:1')
    assert runner.best_reference([str(tmp_path / '4Ups_a.txt')], 85.0)['penalty'] == 0.5
    assert runner.best_reference([str(tmp_path / '4Ups_a.txt')], 70.0) is None


def test_default_reference_comes_from_the_production_history(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit):                       # no history, no explicit point
        runner.resolve_reference(args_for(tmp_path))
    write_history(tmp_path)
    (tmp_path / '4UpsBoTorch_PCA_Sersic_other_p3.txt').write_text(
        '90.000 0.5 0.2 3.0 70.0 0.7 1.90 2026-06-17 10:00:00.0\n'
        '85.000 0.5 0.2 3.0 70.0 0.7 0.90 2026-06-17 10:00:00.0\n')
    ref = runner.resolve_reference(args_for(tmp_path))
    assert (ref['Q'], ref['penalty'], ref['upsilon']) == (0.3, 1.3, 0.6)
    assert ref['source'] == '4UpsBoTorch_PCA_Sersic_test_p0.txt:2'
    partial = runner.resolve_reference(args_for(tmp_path, rh=3.0, ref_penalty=2.0))
    assert partial['rh'] == 3.0 and partial['penalty'] == 2.0 and partial['Q'] == 0.3
    assert partial['source'].endswith('(overridden: rh)')
    explicit = runner.resolve_reference(args_for(tmp_path, Q=1.0, gh=0.1, rh=2.0, rho0=50.0))
    assert explicit['source'] == 'command line' and explicit['penalty'] is None
    assert runner.resolve_reference(args_for(tmp_path, incl=85.0))['penalty'] == 0.9


# --------------------------------------------------------------------------
# Configuration handed to the experimental script
# --------------------------------------------------------------------------
def script_configuration(monkeypatch, argv):
    monkeypatch.setattr(sys, 'argv', argv)
    start = next(i for i, node in enumerate(TREE.body)
                 if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == 'parser')
    end = next(i for i, node in enumerate(TREE.body)
               if isinstance(node, ast.Import) and node.names[0].name == 'agama')
    namespace = dict(argparse=argparse, numpy=numpy, os=os, socket=socket, hashlib=hashlib)
    exec(compile(ast.Module(body=TREE.body[start:end], type_ignores=[]), str(SCRIPT), 'exec'),
         namespace)
    return namespace


def test_runner_gives_the_script_the_free_q_d1_configuration(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('HOSTNAME_SUFFIX', 'testhost')
    args = runner.parse_args(['--suffix', 'single20261001_101500r2', '--orblib-dir',
                              'orblib_single/x_r2', '--n_threads', '8'])
    argv = runner.module_argv(args)
    assert '--stream-orblib' not in argv and '--Q1' not in argv and '--no-double' not in argv
    config = script_configuration(monkeypatch, argv)
    assert config['DOUBLE'] is True and config['Q1'] is False and config['N_BIN'] == 250
    assert config['SAVE_ORBLIB'] and config['REUSE_ORBLIB'] and not config['args'].stream_orblib
    assert config['ORBLIB_DIR'] == 'orblib_single/x_r2'
    assert config['EXP_ID'] == 'd1_nb250_gh0_ser0'
    pool = config['UpsFile']
    assert pool == 'out_testhost_d1_nb250_gh0_ser0_single20261001_101500r2.txt'
    patterns = config['storage_patterns'] + config['host_patterns']
    import fnmatch
    assert any(fnmatch.fnmatch(pool, p) for p in config['storage_patterns'])
    side = f"single_{config['hostname_proc']}.txt"
    assert not any(fnmatch.fnmatch(side, p) for p in patterns)
    assert args.report == 'report_single20261001_101500r2.json'


def test_protocol_list_validation(tmp_path):
    assert args_for(tmp_path).protocols == ['exp', 'reuse', 'prod']
    for bad in ('reuse,exp', 'exp,exp', 'exp,foo', ''):
        with pytest.raises(SystemExit):
            args_for(tmp_path, protocols=bad)
    with pytest.raises(SystemExit):
        runner.parse_args(['--suffix', 'x'])


def test_every_name_the_runner_relies_on_exists_in_the_script():
    defined = set()
    for node in TREE.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            defined.add(node.name)
        elif isinstance(node, ast.Assign):
            defined.update(t.id for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, ast.If):    # e.g. the legacy / --data-sym aperture branches
            defined.update(t.id for n in node.body + node.orelse if isinstance(n, ast.Assign)
                           for t in n.targets if isinstance(t, ast.Name))
    needed = {'orblib_store', 'completed_point', 'checkpoint_for_stop', 'save_initial_checkpoint',
              'UpsFile', 'UPS_XATOL', 'UPS_SUBSAMPLE_FRAC', '_ups_recent', 'proc_rng',
              '_params_to_dummy_pc', 'halo_IC_lib_weights_pca_fixed', 'bounds_original',
              'densityStars', 'datasets', 'alphah', 'betah', 'hostname_proc', 'gridx_max',
              'gridy_max', 'bound_circR', 'gridx_min', 'gridy_min', 'q_ap', 'EXP_ID', 'GEOM_HASH',
              'EVALUATION_CONTEXT', 'sectAPP', 'DOUBLE', 'N_BIN', 'ORBLIB_DIR', 'orblib_key'}
    assert needed <= defined, sorted(needed - defined)
    halo = next(n for n in TREE.body if isinstance(n, ast.FunctionDef)
                and n.name == 'halo_IC_lib_weights_pca_fixed')
    declared = {name for n in ast.walk(halo) if isinstance(n, ast.Global) for name in n.names}
    assert {'best_overall_target', 'best_overall_Upsilon', 'number_of_h_IC_lw',
            'number_of_find_w_U', 'UpsFile', '_ups_recent'} <= declared
    flags = {n.args[0].value for n in ast.walk(TREE) if isinstance(n, ast.Call)
             and ast.unparse(n.func) == 'parser.add_argument'}
    assert {'--incl', '--suffix', '--save-orblib', '--reuse-orblib', '--orblib-dir',
            '--no-resume', '--n_threads'} <= flags


def test_prod_formula_grid_comparison():
    mod = SimpleNamespace(gridx_max=2.0 + 0.01, gridy_max=1.38 + 0.02, bound_circR=[[0.1], [2.0], [0], [2.0]],
                          gridx_min=0.01, gridy_min=0.02, q_ap=0.69, EXP_ID='d1', hostname_proc='h',
                          GEOM_HASH='g', EVALUATION_CONTEXT='c', sectAPP=[0] * 25, DOUBLE=True, N_BIN=250,
                          datasets=[SimpleNamespace(cons_err=numpy.array([1.0, 0.0])),
                                    SimpleNamespace(cons_err=numpy.array([1.0, 2.0]))])
    context, grid = runner.static_context(mod)
    assert grid['identical'] and context['num_dof'] == 3 and context['n_apertures'] == 25
    mod.gridx_max = 2.2
    assert not runner.static_context(mod)[1]['identical']


# --------------------------------------------------------------------------
# End to end against the real objective function (fake AGAMA)
# --------------------------------------------------------------------------
N_ORBITS = 8000   # sub-sample = max(1000, 25 %) = exactly a quarter


def real_halo_module(tmp_path, store):
    names = ['halo_IC_lib_weights_pca_fixed', 'solve_orbit_library', 'orblib_key', 'write_orblib_npz', 'log_mem',
             'note_archived_rebuild', '_params_to_dummy_pc', 'FunctionLogger', 'OrblibBusyError',
             'save_initial_checkpoint']
    nodes = [n for n in TREE.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    assert {n.name for n in nodes} == set(names)
    calls = SimpleNamespace(orbit=0, subsamples=[])

    def orbit(**kwargs):
        assert 'trajsize' not in kwargs
        calls.orbit += 1
        rows = numpy.arange(N_ORBITS, dtype=numpy.float32)[:, None]
        return [numpy.hstack([rows, rows + 1]), numpy.hstack([rows * 0.5, rows, rows + 2])]

    class Dataset:
        cons_val = numpy.ones(4)
        cons_err = numpy.ones(4)
        target = [0, 1, 2]

        def getOrbitMatrix(self, matrix, upsilon):
            calls.subsamples.append(len(matrix))
            return matrix

        def getPenalty(self, superposition, upsilon):
            return (float(upsilon) - 0.62) ** 2 * 10 + 1.25

    ns = dict(numpy=numpy, os=os, time=time, datetime=datetime, contextlib=contextlib,
              zipfile=zipfile, hashlib=hashlib, minimize_scalar=minimize_scalar,
              HashingWriter=storage.HashingWriter, StorageStop=storage.StorageStop,
              LibraryBusy=storage.LibraryBusy, _NPZ_BLOCK_BYTES=4096, TRAJSIZE_STORED=0,
              Q1=False, DOUBLE=True, N_BIN=250, SER_ID=0, GEOM_HASH='abcdef12', incl=90.0,
              ORBLIB_DIR=str(tmp_path / 'orblib_single/T_r0'), SAVE_ORBLIB=True, REUSE_ORBLIB=True,
              hostname_proc='testhost_d1_nb250_gh0_ser0_singleTr0',
              UpsFile='out_testhost_d1_nb250_gh0_ser0_singleTr0.txt',
              EXP_ID='d1_nb250_gh0_ser0', EVALUATION_CONTEXT='ctx',
              _ORBLIB_BUILD_TTL_SEC=7200, _claim_file=lambda *a: True,
              release_reservation=lambda *a: None, orblib_counter=0, orblib_archived_rebuilds=0,
              gridv=numpy.linspace(-25, 25, 51), degree=2, ghorder=6, AGAMA_ORBIT_THREADS=8,
              UPS_XATOL=5e-3, UPS_BRACKET_DELTA=0.1, UPS_BRACKET_NMED=8, UPS_SUBSAMPLE_FRAC=0.25,
              _ups_recent=[0.3], proc_rng=numpy.random.default_rng(1),
              completed_point=lambda params: pytest.fail('completed_point must be neutralised'),
              bounds_original=dict(Q=(0.05, 2.5), gh=(0.0, 1.6), rh=(0.5, 30.0), rho0=(10.0, 120.0)),
              densityStars=SimpleNamespace(sample=lambda n, potential: [numpy.zeros((n, 6))]),
              datasets=[Dataset(), Dataset()], alphah=2.0, betah=3,
              agama=SimpleNamespace(
                  Density=lambda *a, **kw: None, orbit=orbit,
                  setNumThreads=lambda n: contextlib.nullcontext(),
                  Potential=lambda **kw: SimpleNamespace(Tcirc=lambda ic: numpy.ones(len(ic))),
                  solveOpt=lambda matrix, **kw: numpy.ones(matrix[0].shape[1])))
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SCRIPT), 'exec'), ns)
    ns['checkpoint_for_stop'] = ns['save_initial_checkpoint']
    # The objective's default numOrbits is 100000; keep the test small.
    halo = ns['halo_IC_lib_weights_pca_fixed']
    ns['halo_IC_lib_weights_pca_fixed'] = lambda *a, **kw: halo(*a, numOrbits=N_ORBITS, **kw)
    mod = ModuleView(ns)
    runner.prepare_module(mod, store)
    return mod, calls


def test_protocols_on_one_integration_with_the_real_objective(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write_history(tmp_path)
    args = args_for(tmp_path)
    store = storage.Store(args.orblib_dir, 0, save_slots=2)
    mod, calls = real_halo_module(tmp_path, store)
    report = runner.base_report(args, runner.resolve_reference(args))
    name, path = mod.orblib_key(*(report['params'][k] for k in ('Q', 'gh', 'rh', 'rho0')))
    report['orblib'] = dict(name=name, path=path)
    code = runner.execute(mod, args, report, store, numpy.random.default_rng, storage)
    assert code == 0, report
    assert calls.orbit == 1                                 # one integration for three protocols
    saved = json.loads(Path(args.report).read_text())
    assert saved['status'] == 'ok'
    exp, reuse, prod = (saved['protocols'][p] for p in ('exp', 'reuse', 'prod'))
    assert exp['saved'] and not exp['reused'] and reuse['reused'] and prod['reused']
    assert exp['settings'] == dict(xatol=5e-3, subsample=0.25) == reuse['settings']
    assert prod['settings'] == dict(xatol=1e-3, subsample=0.0)
    for result in (exp, reuse, prod):
        assert result['penalty'] == pytest.approx(1.25, abs=1e-3)
        assert result['upsilon'] == pytest.approx(0.62, abs=0.01)
    assert saved['deltas']['reuse_minus_exp'] == pytest.approx(0.0, abs=1e-12)
    assert set(saved['deltas']) >= {'exp_minus_ref', 'prod_minus_ref', 'prod_minus_exp'}
    # Cleared before every protocol (the stale 0.3 is gone), then one Upsilon* appended.
    assert len(mod._ups_recent) == 1 and mod._ups_recent[0] == pytest.approx(0.62, abs=0.01)
    # exp and reuse use the 25 % sub-sample, prod the full library.
    assert N_ORBITS // 4 in calls.subsamples and N_ORBITS in calls.subsamples
    pool = (tmp_path / mod.UpsFile).read_text()
    side = (tmp_path / 'single_testhost_d1_nb250_gh0_ser0_singleTr0.txt').read_text()
    data = lambda text: [l for l in text.splitlines() if l and not l.startswith('#')]
    assert len(data(pool)) == 1 and '# orblib saved:' in pool and '# storage-context ctx' in pool
    assert len(data(side)) == 2 and side.count('# orblib reused:') == 2
    library = saved['orblib']
    assert library['metadata_ok'] and library['store_consistent'] and library['store_state'] == 'ready'
    assert library['metadata']['trajsize'] == 0 and library['metadata']['numOrbits'] == N_ORBITS
    assert not list(tmp_path.glob('checkpoint_*'))          # no search checkpoint written
    assert mod.UPS_XATOL == 5e-3 and mod.UPS_SUBSAMPLE_FRAC == 0.25 and mod.UpsFile.startswith('out_')
    assert (tmp_path / 'report.txt').read_text().startswith('single-model check singleTr0 status=ok')


# --------------------------------------------------------------------------
# Explicit alpha (run_local_pca.py --fit-alpha) through the real objective
# --------------------------------------------------------------------------
ALPHA_FIT_BOUNDS = next(ast.literal_eval(n.value) for n in TREE.body if isinstance(n, ast.Assign)
                        and any(getattr(t, 'id', None) == 'ALPHA_FIT_BOUNDS' for t in n.targets))
BETA_PROFILE_BOUNDS = next(ast.literal_eval(n.value) for n in TREE.body if isinstance(n, ast.Assign)
                           and any(getattr(t, 'id', None) == 'BETA_PROFILE_BOUNDS' for t in n.targets))
ALPHA_PARAMS = dict(Q=0.95, gh=0.0, rh=20.0, rho0=30.0)


def alpha_module(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    store = storage.Store(str(tmp_path / 'orblib_single/T_r0'), 0, save_slots=2)
    mod, calls = real_halo_module(tmp_path, store)
    mod.ALPHA_FIT_BOUNDS = ALPHA_FIT_BOUNDS
    mod.BETA_PROFILE_BOUNDS = BETA_PROFILE_BOUNDS
    calls.density = []
    mod.agama.Density = lambda *a, **kw: calls.density.append(kw) if kw else None
    files = dict(pool=str(tmp_path / mod.UpsFile), side=str(tmp_path / 'side.txt'))
    return mod, calls, files


def test_harness_alpha_bounds_are_hayashis_prior_range():
    assert ALPHA_FIT_BOUNDS == (0.5, 3.0)
    assert next(ast.literal_eval(n.value) for n in TREE.body if isinstance(n, ast.Assign)
                and any(getattr(t, 'id', None) == 'alphah' for t in n.targets)) == 2.0


@pytest.mark.parametrize('alpha', [0.5, 1.0, 2.0, 3.0])
def test_explicit_alpha_reaches_the_halo_density_and_the_library(tmp_path, monkeypatch, alpha):
    mod, calls, files = alpha_module(tmp_path, monkeypatch)
    result = runner.run_protocol(mod, 'exp', dict(ALPHA_PARAMS, alpha=alpha), files, 1, numpy.random.default_rng,
                                 ic_seed=None)
    assert [kw['alpha'] for kw in calls.density] == [alpha] and calls.density[0]['beta'] == 3
    assert mod.alphah == 2.0                                   # module default untouched
    assert result['saved'] and result['penalty'] == pytest.approx(1.25, abs=1e-3)
    assert f'# halo alpha: alpha={alpha!r}' in Path(files['pool']).read_text()
    name, path = mod.orblib_key(*ALPHA_PARAMS.values(), alpha=alpha)
    legacy, _ = mod.orblib_key(*ALPHA_PARAMS.values())
    assert name != legacy and os.path.exists(path) and storage.NAME_RE.fullmatch(name)
    meta = storage.metadata(path)
    assert meta['alpha'] == alpha and meta['Q'] == 0.95
    assert not storage.compatible_metadata(storage.metadata(path), dict(alpha=alpha + 0.5))


def test_without_alpha_the_objective_and_key_are_unchanged(tmp_path, monkeypatch):
    mod, calls, files = alpha_module(tmp_path, monkeypatch)
    runner.run_protocol(mod, 'exp', dict(ALPHA_PARAMS), files, 1, numpy.random.default_rng)
    assert [kw['alpha'] for kw in calls.density] == [2.0]
    assert '# halo alpha:' not in Path(files['pool']).read_text()
    name, path = mod.orblib_key(*ALPHA_PARAMS.values())
    assert name == mod.orblib_key(*ALPHA_PARAMS.values(), alpha=None)[0] and os.path.exists(path)
    assert 'alpha' not in storage.metadata(path)
    # explicit alpha=2 is a namespace of its own; alpha enters at full precision
    assert len({mod.orblib_key(*ALPHA_PARAMS.values(), alpha=a)[0] for a in (2.0, 2.0 + 1e-9, 1.0)} | {name}) == 4


@pytest.mark.parametrize('alpha', [0.0, 0.49, 3.01, float('nan'), float('inf')])
def test_invalid_explicit_alpha_fails_before_any_work(tmp_path, monkeypatch, alpha):
    mod, calls, files = alpha_module(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match='explicit alpha'):
        runner.run_protocol(mod, 'exp', dict(ALPHA_PARAMS, alpha=alpha), files, 1, numpy.random.default_rng)
    assert calls.orbit == 0 and not calls.density and not os.path.exists(files['pool'])


def test_explicit_alpha_must_match_the_alphah_argument(tmp_path, monkeypatch):
    mod, calls, files = alpha_module(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match='differs from the alphah argument'):
        mod.halo_IC_lib_weights_pca_fixed(None, None, mod.bounds_original, mod.densityStars, mod.datasets,
                                          2.0, 3, direct_params=dict(ALPHA_PARAMS, alpha=1.0))
    assert calls.orbit == 0


@pytest.mark.parametrize('beta', [3.0, 4.0, 7.0, 10.0])
def test_profile_beta_reaches_density_history_and_library(tmp_path, monkeypatch, beta):
    mod, calls, files = alpha_module(tmp_path, monkeypatch)
    result = runner.run_protocol(mod, 'exp', dict(ALPHA_PARAMS, alpha=2.75, beta=beta),
                                 files, 1, numpy.random.default_rng)
    assert result['saved'] and calls.density[0]['beta'] == beta
    assert calls.density[0]['alpha'] == 2.75 and mod.betah == 3 and mod.alphah == 2.0
    assert f'# halo beta: beta={beta!r}' in Path(files['pool']).read_text()
    name, path = mod.orblib_key(*ALPHA_PARAMS.values(), alpha=2.75, beta=beta)
    assert name != mod.orblib_key(*ALPHA_PARAMS.values(), alpha=2.75)[0]
    assert storage.metadata(path)['beta'] == beta
    assert storage.compatible_metadata(storage.metadata(path), dict(alpha=2.75, beta=beta))
    assert not storage.compatible_metadata(storage.metadata(path), dict(beta=beta + 0.1))
    assert len({mod.orblib_key(*ALPHA_PARAMS.values(), alpha=2.75, beta=b)[0]
                for b in (3.0, 4.0, 7.0, 10.0)}) == 4


@pytest.mark.parametrize('beta', [2.9, 10.1, float('nan'), float('inf')])
def test_invalid_profile_beta_fails_before_density_or_orbits(tmp_path, monkeypatch, beta):
    mod, calls, files = alpha_module(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match='explicit beta'):
        runner.run_protocol(mod, 'exp', dict(ALPHA_PARAMS, beta=beta), files, 1, numpy.random.default_rng)
    assert calls.orbit == 0 and not calls.density and not os.path.exists(files['pool'])


def test_explicit_beta_must_match_argument_and_default_stays_frozen(tmp_path, monkeypatch):
    mod, calls, _ = alpha_module(tmp_path, monkeypatch)
    assert BETA_PROFILE_BOUNDS == (3.0, 10.0)
    assert next(ast.literal_eval(n.value) for n in TREE.body if isinstance(n, ast.Assign)
                and any(getattr(t, 'id', None) == 'betah' for t in n.targets)) == 3
    with pytest.raises(ValueError, match='differs from the betah argument'):
        mod.halo_IC_lib_weights_pca_fixed(None, None, mod.bounds_original, mod.densityStars, mod.datasets,
                                          2.0, 3, direct_params=dict(ALPHA_PARAMS, beta=4.0))
    assert calls.orbit == 0


@pytest.mark.parametrize('recorded', [None, 3.0])
def test_profile_protocol_refuses_missing_or_wrong_beta_provenance(tmp_path, monkeypatch, recorded):
    mod, _, files = alpha_module(tmp_path, monkeypatch)
    parse = runner.parse_last_block

    def stale_history(*args):
        block = parse(*args)
        block['halo_beta'] = {} if recorded is None else dict(beta=recorded)
        return block

    monkeypatch.setattr(runner, 'parse_last_block', stale_history)
    with pytest.raises(runner.ProtocolError, match='history block does not record beta'):
        runner.run_protocol(mod, 'exp', dict(ALPHA_PARAMS, alpha=2., beta=7.),
                            files, 1, numpy.random.default_rng)


def test_metadata_reads_optional_alpha_and_rejects_a_legacy_library_for_explicit_alpha(tmp_path):
    def write(path, **extra):
        with zipfile.ZipFile(path, 'w') as archive:
            for name, value in dict(Q=1.0, gh=0.0, rh=2.0, rho0=50.0, incl=90.0, double=1, n_bin=250, ser_id=0,
                                    numOrbits=2, trajsize=0, intTime=100.0, degree=2, ghorder=6, **extra).items():
                with archive.open(name + '.npy', 'w') as member:
                    numpy.lib.format.write_array(member, numpy.asarray(value))
            for name in ('gridv', 'matrix_dens', 'matrix_kinem', 'ic', 'inttime'):
                with archive.open(name + '.npy', 'w') as member:
                    numpy.lib.format.write_array(member, numpy.zeros((2, 3)))
    write(tmp_path / 'legacy.npz')
    write(tmp_path / 'alpha.npz', alpha=1.25)
    write(tmp_path / 'beta.npz', alpha=1.25, beta=7.0)
    legacy, alpha = storage.metadata(tmp_path / 'legacy.npz'), storage.metadata(tmp_path / 'alpha.npz')
    assert 'alpha' not in legacy and alpha['alpha'] == 1.25
    assert storage.compatible_metadata(legacy, dict(Q=1.0)) and not storage.compatible_metadata(legacy, dict(alpha=2.0))
    assert storage.compatible_metadata(alpha, dict(alpha=1.25)) and not storage.compatible_metadata(alpha, dict(alpha=2.0))
    assert 'beta' not in legacy and not storage.compatible_metadata(legacy, dict(beta=3.0))
    assert not storage.compatible_metadata(alpha, dict(beta=3.0))
    assert storage.compatible_metadata(storage.metadata(tmp_path / 'beta.npz'), dict(alpha=1.25, beta=7.0))


# --------------------------------------------------------------------------
# Driver failure paths (stub objective)
# --------------------------------------------------------------------------
def stub_module(tmp_path, behaviour):
    ns = dict(UPS_XATOL=5e-3, UPS_SUBSAMPLE_FRAC=0.25, UpsFile='out_h_d1_nb250_gh0_ser0_s.txt',
              _ups_recent=[0.5], proc_rng=None, hostname_proc='h_d1_nb250_gh0_ser0_s',
              bounds_original={}, densityStars=None, datasets=None, alphah=2, betah=3,
              _params_to_dummy_pc=lambda params, model, bounds: numpy.zeros(4))
    mod = ModuleView(ns)
    seen = []

    def halo(pc, model, bounds, *rest, direct_params=None):
        assert pc is not None and model is None
        seen.append(dict(file=mod.UpsFile, xatol=mod.UPS_XATOL, sub=mod.UPS_SUBSAMPLE_FRAC,
                         recent=list(mod._ups_recent), rng=mod.proc_rng))
        direct_params['Q'] = -1                       # the objective clips in place
        return behaviour(len(seen), mod)

    ns['halo_IC_lib_weights_pca_fixed'] = halo
    return mod, seen


def write_block(mod, penalty, reused):
    with open(mod.UpsFile, 'a') as stream:
        stream.write(f'# Server: {mod.hostname_proc}\n90.000 0.2 0 2 90 0.6 {penalty} 2026-10-01 10:00:00\n'
                     f"# orbitlib times (s): sample_s=1.0 orbit_s=2.0 total_s=3.0 (numOrbits=10\n"
                     + (f'# orblib reused: lib.npz load_s=0.5\n' if reused else
                        f'# orblib saved: lib.npz size_MB=1.000 save_s=0.300\n')
                     + '# End of history\n\n')
    mod.number_of_find_w_U += 3
    return -penalty


class FakeStore:
    def __init__(self):
        self.stop = False

    def stopped(self):
        return self.stop

    def row(self, name):
        return None


@pytest.mark.parametrize('scenario', ['ok', 'failed_eval', 'not_reused', 'stop'])
def test_driver_routes_rows_and_reports_failures(tmp_path, monkeypatch, scenario):
    monkeypatch.chdir(tmp_path)
    write_history(tmp_path)
    store = FakeStore()

    def behaviour(call, mod):
        if scenario == 'failed_eval' and call == 2:
            return -1e6
        if scenario == 'stop' and call == 1:
            store.stop = True
        return write_block(mod, 1.2 + call * 0.01, reused=call > 1 and scenario != 'not_reused')

    mod, seen = stub_module(tmp_path, behaviour)
    runner.prepare_module(mod, store)
    args = args_for(tmp_path, subsample_seed=7)
    (tmp_path / 'lib.npz').write_bytes(b'x')
    report = runner.base_report(args, runner.resolve_reference(args))
    report['orblib'] = dict(name='lib.npz', path=str(tmp_path / 'lib.npz'))
    checks = SimpleNamespace(StorageStop=storage.StorageStop, file_hash=lambda path: 'md5',
                             metadata=lambda path, deep: dict(numOrbits=10))
    code = runner.execute(mod, args, report, store, lambda seed: ('rng', seed), checks)
    saved = json.loads(Path(args.report).read_text())
    expected = dict(ok=(0, 'ok', 3), failed_eval=(1, 'failed', 1), not_reused=(1, 'failed', 1),
                    stop=(75, 'stopped', 1))[scenario]
    assert (code, saved['status'], len(saved['protocols'])) == expected
    assert 'exp' in saved['protocols'] and saved['protocols']['exp']['probes'] == 3
    assert seen[0]['file'].startswith('out_') and all(s['file'].startswith('single_') for s in seen[1:])
    assert all(s['recent'] == [] and s['rng'] == ('rng', 7) for s in seen)
    assert [s['xatol'] for s in seen][:3] == [5e-3, 5e-3, 1e-3][:len(seen)]
    assert report['params']['Q'] == 0.3                       # never clipped through
    assert mod.UpsFile.startswith('out_') and mod.UPS_XATOL == 5e-3
    assert mod.number_of_h_IC_lw == 0 and mod.best_overall_target == -float('inf')


def test_protocol_error_carries_the_penalty_only_with_a_history_block(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    mod, _ = stub_module(tmp_path, lambda call, mod: write_block(mod, 3.9e7, reused=False) if call == 1 else -2e8)
    runner.prepare_module(mod, FakeStore())
    params = dict(Q=0.3, gh=0.0, rh=2.0, rho0=90.0)
    with pytest.raises(runner.ProtocolError) as caught:
        runner.run_protocol(mod, 'exp', params, dict(pool='out_h_a.txt', side='single_a.txt'), 7, lambda s: s)
    assert caught.value.penalty == pytest.approx(3.9e7) and 'penalty=39000000.0' in str(caught.value)
    with pytest.raises(runner.ProtocolError) as caught:
        runner.run_protocol(mod, 'exp', params, dict(pool='out_h_b.txt', side='single_b.txt'), 7, lambda s: s)
    assert caught.value.penalty is None


class RowStore(FakeStore):
    def __init__(self, row):
        super().__init__()
        self._row = row

    def row(self, name):
        return self._row


PLACEHOLDER = dict(state='building', size=None, md5=None)


@pytest.mark.parametrize('scenario, row, exp_reused, require, expected', [
    ('existing_unregistered', PLACEHOLDER, True, False, (0, 'ok', None)),
    ('registered_match', dict(state='ready', size=1, md5='md5'), True, False, (0, 'ok', None)),
    ('real_mismatch', dict(state='ready', size=1, md5='other'), True, False,
     (1, 'failed', 'size/MD5 differ')),
    ('saved_unregistered', PLACEHOLDER, False, False, (1, 'failed', 'not registered')),
    ('require_integrated', PLACEHOLDER, False, True, (1, 'failed', 'integrated, not reused')),
])
def test_library_check_accepts_unregistered_reuse_and_keeps_real_failures(
        tmp_path, monkeypatch, scenario, row, exp_reused, require, expected):
    monkeypatch.chdir(tmp_path)
    write_history(tmp_path)
    store = RowStore(row)
    mod, _ = stub_module(tmp_path, lambda call, mod: write_block(
        mod, 1.2 + call * 0.01, reused=exp_reused or call > 1))
    runner.prepare_module(mod, store)
    argv = ['--suffix', 'singleTr0', '--orblib-dir', str(tmp_path / 'o'),
            '--report', str(tmp_path / 'report.json')] + (['--require-library'] if require else [])
    args = runner.parse_args(argv)
    (tmp_path / 'lib.npz').write_bytes(b'x')
    report = runner.base_report(args, runner.resolve_reference(args))
    report['orblib'] = dict(name='lib.npz', path=str(tmp_path / 'lib.npz'))
    checks = SimpleNamespace(StorageStop=storage.StorageStop, file_hash=lambda path: 'md5',
                             metadata=lambda path, deep: dict(numOrbits=10))
    code = runner.execute(mod, args, report, store, lambda seed: ('rng', seed), checks)
    saved = json.loads(Path(args.report).read_text())
    assert (code, saved['status']) == expected[:2], saved
    if expected[2] is None:
        assert saved['error'] is None
    else:
        assert expected[2] in saved['error']
    library = saved['orblib']
    assert library['store_registered'] is (row['size'] is not None)
    if row is PLACEHOLDER:
        assert library['store_consistent'] is None and library['store_state'] == 'building'


def test_require_library_stops_before_any_work_and_reports_provenance(tmp_path, monkeypatch):
    lib_dir = tmp_path / 'orblib'
    lib_dir.mkdir()
    script = tmp_path / 'script.py'
    script.write_text(
        "import os\n"
        "bounds_original = dict(Q=(0.05, 2.5), gh=(0.0, 1.6), rh=(0.5, 30.0), rho0=(10.0, 120.0))\n"
        f"ORBLIB_DIR = {str(lib_dir)!r}\n"
        "POT_LMAX, POT_NGRID, POT_TAG = 24, 184, '_l24n184'\n"
        "gridx_max, gridy_max, gridx_min, gridy_min, q_ap = 2.0, 1.4, 0.01, 0.02, 0.69\n"
        "bound_circR = [[0.0], [1.99], [0.0], [2.0]]\n"
        "EXP_ID, hostname_proc, GEOM_HASH, EVALUATION_CONTEXT = 'd1_nb250_gh0_l24n184_ser0', 'h', 'abcdef12', 'c'\n"
        "sectAPP, DOUBLE, N_BIN, datasets = [0] * 25, True, 250, []\n"
        "def orblib_key(Q, gh, rh, rho0):\n"
        "    tag = '' if Q == 1.0 else POT_TAG\n"
        "    name = f'orblib_i90.0_d1_nb250_ser0{tag}_geomabcdef12_0123456789.npz'\n"
        "    return name, os.path.join(ORBLIB_DIR, name)\n")
    monkeypatch.setattr(runner, 'EXP_SCRIPT', str(script))
    monkeypatch.setattr(sys, 'argv', list(sys.argv))
    monkeypatch.syspath_prepend(str(ROOT / 'py'))
    monkeypatch.chdir(tmp_path)
    args = runner.parse_args(['--suffix', 's', '--orblib-dir', str(lib_dir), '--report',
                              str(tmp_path / 'report.json'), '--Q', '1.0', '--gh', '0', '--rh', '28.0',
                              '--rho0', '43.45', '--ref-penalty', '1.53', '--require-library'])
    assert runner.run(args) == 2
    report = json.loads((tmp_path / 'report.json').read_text())
    assert report['status'] == 'failed' and '--require-library' in report['error']
    assert report['orblib']['potential_provenance'] == 'unknown_shared_q1_key'
    assert report['orblib']['requested_potential'] == 'l24n184'
    assert not (lib_dir / '.storage').exists()
    assert 'library provenance=unknown_shared_q1_key' in (tmp_path / 'report.txt').read_text()
    with pytest.raises(SystemExit):
        runner.parse_args(['--suffix', 's', '--orblib-dir', 'o', '--ic-seeds', '1-3', '--require-library'])
    assert runner.potential_provenance(SimpleNamespace(POT_LMAX=24, POT_NGRID=184, POT_TAG='_l24n184'),
                                       'orblib_x_l24n184_geom_y.npz')['potential_provenance'] == 'matches_requested'
    assert runner.potential_provenance(SimpleNamespace(), 'orblib_x.npz')['potential_provenance'] == 'baseline'


def test_summary_does_not_turn_model_differences_into_scatter(tmp_path):
    paths = []
    for i, (q, rh) in enumerate(((0.27, 2.4), (1.0, 28.0))):
        path = fake_report(tmp_path / f'r{i}.json', f'm{i}', 1.44 + 0.09 * i, 1.44 + 0.09 * i, 3400)
        data = json.loads(path.read_text())
        data.update(incl=90.0, params=dict(Q=q, gh=0.0, rh=rh, rho0=50.0))
        path.write_text(json.dumps(data))
        paths.append(path)
    reports, summary = runner.summarize(paths)
    assert summary['distinct_models'] == 2 and summary.get('prod_minus_ref_in_scatter') is None
    assert 'distinct_models: 2' in runner.format_summary(reports, summary)


def test_block_parser_reads_the_last_block_of_the_server(tmp_path):
    path = tmp_path / 'out.txt'
    path.write_text('# Server: other\n90 1 0 2 9 0.5 9.9 d t\n# End of history\n'
                    '# storage-context abc\n# Server: me\n90 1 0 2 9 0.5 1.5 d t\n'
                    '# orblib reused: orblib_x.npz load_s=2.500\n# End of history\n'
                    '# Server: me\n90 1 0 2 9 0.7 1.4 d t\n# solveOpt summary: n=5 total_s=10.0\n'
                    '# orblib saved: orblib_x.npz size_MB=590.000 save_s=40.000\n# End of history\n')
    block = runner.parse_last_block(path, 'me')
    assert block['row'][5:7] == [0.7, 1.4]
    assert block['saved'] == dict(name='orblib_x.npz', size_MB=590.0, save_s=40.0)
    assert block['solveopt']['total_s'] == 10.0 and 'reused' not in block
    assert runner.parse_last_block(path, 'nobody') is None
    assert runner.parse_last_block(tmp_path / 'missing.txt', 'me') is None


# --------------------------------------------------------------------------
# Host-side summary
# --------------------------------------------------------------------------
def fake_report(path, suffix, exp, prod, peak, status='ok'):
    report = dict(status=status, suffix=suffix, reference=dict(penalty=1.25),
                  grid=dict(identical=True), orblib=dict(name='orblib_x.npz'),
                  protocols=dict(exp=dict(penalty=exp, peak_rss_mb=peak, save_s=30.0),
                                 reuse=dict(penalty=exp, peak_rss_mb=peak),
                                 prod=dict(penalty=prod, peak_rss_mb=peak + 500)),
                  deltas=dict(reuse_minus_exp=0.0, prod_minus_exp=prod - exp, prod_minus_ref=prod - 1.25))
    path.write_text(json.dumps(report))
    return path


def test_summary_statistics_and_verdict(tmp_path):
    paths = [fake_report(tmp_path / f'r{i}.json', f'r{i}', 1.26 + 0.01 * i, 1.25 + 0.01 * i, 1500)
             for i in range(4)]
    reports, summary = runner.summarize(paths)
    assert summary['prod']['mean'] == pytest.approx(1.265)
    assert summary['prod_minus_ref_in_scatter'] == pytest.approx(0.015 / summary['prod']['std'])
    assert summary['peak_rss_mb']['max'] == 2000 and summary['memory_verdict'] == 'within expected'
    assert summary['grid_identical'] == [True] and summary['orblib_names'] == ['orblib_x.npz']
    assert 'r3: status=ok exp=1.290000' in runner.format_summary(reports, summary)
    fake_report(tmp_path / 'r9.json', 'r9', 1.3, 1.3, 3000, status='failed')
    assert runner.main(['--summarize', *map(str, paths)]) == 0
    assert runner.main(['--summarize', str(tmp_path / 'r9.json'),
                        '--summary-json', str(tmp_path / 's.json')]) == 1
    assert 'above expected' in json.loads((tmp_path / 's.json').read_text())['memory_verdict']


def test_summary_needs_only_the_standard_library(tmp_path):
    path = fake_report(tmp_path / 'r0.json', 'r0', 1.26, 1.25, 1500)
    code = ('import sys; sys.path.insert(0, sys.argv[1]); import run_single_model as r; '
            'r.main(["--summarize", sys.argv[2]]); print("numpy" in sys.modules)')
    result = subprocess.run([sys.executable, '-c', code, str(ROOT / 'py'), str(path)],
                            capture_output=True, text=True, timeout=30, cwd=tmp_path)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().endswith('False')


# --------------------------------------------------------------------------
# Orchestrator with stubbed external commands
# --------------------------------------------------------------------------
PREFIX = r'''
hostname() { printf 'testhost'; }
nproc() { printf '8'; }
curl() { printf 'notify %s\n' "$*" >> "$HOME/events"; return 0; }
swapon() { return 0; }
sudo() {
    if [ "$1" = shutdown ]; then printf 'shutdown %s\n' "$3" >> "$HOME/events"; return "${SHUTDOWN_RC:-0}"; fi
    return 0
}
rclone() {
    printf 'rclone %s\n' "$*" >> "$HOME/events"
    if [ "$1" = lsf ] && [ -n "${RECEIPT_EXISTS:-}" ]; then printf '%s\n' "$RECEIPT_EXISTS"; fi
    return 0
}
python3() {
    case "$1" in
        */orblib_storage.py)
            printf 'storage %s\n' "$*" >> "$HOME/events"
            if [ -n "${STORAGE_CONFLICT:-}" ] && [ "$2" = prepare ]; then
                printf 'Conflicting library metadata: %s\n' "$STORAGE_CONFLICT"; return 75
            fi
            return 0 ;;
    esac
    command python3 "$@"
}
docker() {
    case "$1" in
        image|info|stats|kill) return 0 ;;
        stop) printf 'docker_stop %s\n' "$*" >> "$HOME/events"; touch "$HOME/stopped"; return 0 ;;
    esac
    printf 'run %s\n' "$*" >> "$HOME/events"
    local prev='' sfx='' dir='' report='' side=''
    for a in "$@"; do
        case "$prev" in
            --suffix) sfx="$a" ;; --orblib-dir) dir="${a#/workspace/}" ;;
            --report) report="${a#/workspace/}" ;; --side-file) side="$a" ;;
        esac
        prev="$a"
    done
    if [ -n "${HANG:-}" ]; then
        while [ ! -f "$HOME/stopped" ]; do sleep 0.05; done
        return 143
    fi
    mkdir -p "$WORK_DIR/$dir"
    printf 'lib\n' > "$WORK_DIR/$dir/orblib_i90.0_d1_nb250_ser0_geomabcdef12_0123456789.npz"
    printf '90.000 0.267 0 2.41 90.4 0.66 1.25 d t\n' > "$WORK_DIR/out_testhost_d1_nb250_gh0_ser0_${sfx}.txt"
    printf '90.000 0.267 0 2.41 90.4 0.66 1.26 d t\n' > "$WORK_DIR/$side"
    printf '{"status": "%s", "suffix": "%s", "reference": {"penalty": 1.24}, "grid": {"identical": true}, "orblib": {"name": "orblib_i90.0_d1_nb250_ser0_geomabcdef12_0123456789.npz"}, "protocols": {"exp": {"penalty": 1.25, "peak_rss_mb": 1500}}, "deltas": {}}\n' \
        "${RUN_STATUS:-ok}" "$sfx" > "$WORK_DIR/$report"
    [ "${RUN_STATUS:-ok}" = ok ] && return 0 || return 1
}
source "$0" "$@"
'''


def launcher_workdir(tmp_path, avail_mb=8000, history=True):
    launcher = tmp_path / LAUNCHER.name
    launcher.write_text(LAUNCHER.read_text())
    (tmp_path / 'run_single_model.py').write_text(RUNNER_PATH.read_text())
    for name in ('table3.dat', 'orblib_storage.py'):
        (tmp_path / name).touch()
    (tmp_path / SCRIPT.name).write_text(f'bounds_original = {runner.script_bounds(str(SCRIPT))!r}\n')
    if history:
        write_history(tmp_path)
    config = tmp_path / '.config/rclone'
    config.mkdir(parents=True)
    (config / 'rclone.conf').touch()
    (tmp_path / 'meminfo').write_text(
        f'MemTotal:       32000000 kB\nMemAvailable:   {avail_mb * 1024} kB\n')
    (tmp_path / 'psi').write_text('some avg10=0.00 avg60=0.00 avg300=0.00 total=1\n')
    return launcher


def run_launcher(tmp_path, *args, avail_mb=8000, history=True, prefix=PREFIX, **env):
    launcher = launcher_workdir(tmp_path, avail_mb, history)
    environment = dict(os.environ, HOME=str(tmp_path), ORBLIB_SWAPFILE='0',
                       ORBLIB_MEMINFO=str(tmp_path / 'meminfo'), ORBLIB_PSI_PATH=str(tmp_path / 'psi'),
                       ORBLIB_WATCH_INTERVAL='1', ORBLIB_STOP_GRACE='1', ORBLIB_MONITOR_INTERVAL='60',
                       SINGLE_BYTES_PER_REPEAT='0', ORBLIB_RESERVE_BYTES='0', **env)
    result = subprocess.run(['bash', '-c', prefix, str(launcher), *args], cwd=tmp_path, text=True,
                            capture_output=True, timeout=90, env=environment)
    events_file = tmp_path / 'events'
    events = events_file.read_text().splitlines() if events_file.exists() else []
    return result, events


def test_launcher_runs_four_isolated_realisations_and_delivers_r0(tmp_path):
    result, events = run_launcher(tmp_path)
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
    runs = [e.split() for e in events if e.startswith('run ')]
    assert len(runs) == 4
    suffixes = {r[r.index('--suffix') + 1] for r in runs}
    dirs = {r[r.index('--orblib-dir') + 1] for r in runs}
    assert len(suffixes) == 4 and len(dirs) == 4
    for run in runs:
        limit = next(p for p in run if p.startswith('--memory='))
        assert f"--memory-swap={limit.split('=')[1]}" in run
        assert not any('rclone' in p for p in run)
        assert '--stream-orblib' not in run and '--Q1' not in run and '--preflight' not in run
    uploads = [e for e in events if e.startswith('rclone copyto')]
    pool = [e for e in uploads if ' yandex:galAgama/out_testhost_d1_nb250_gh0_ser0_single' in e]
    assert len(pool) == 4
    assert any('galAgama/single_model/single_d1_nb250_gh0_ser0_i90.0_' in e and 'summary_single_' in e
               for e in uploads)
    storage_calls = [e for e in events if e.startswith('storage ')]
    assert len(storage_calls) == 2
    assert ' prepare --resume ' in storage_calls[0] and ' check ' in storage_calls[1]
    for call in storage_calls:
        root = call.split('--root ')[1].split()[0]
        assert root.endswith('_r0') and '/orblib_single/' in root
        assert '--remote yandex:galAgama/orblib ' in call
    shutdown = events.index(next(e for e in events if e.startswith('shutdown')))
    assert shutdown > max(i for i, e in enumerate(events) if e.startswith('rclone copyto'))
    assert events[shutdown] == 'shutdown +1'
    for i in (1, 2, 3):
        assert list(tmp_path.glob(f'orblib_single/*_r{i}/*.npz'))   # r1..r3 stay on the VM
    log = next(tmp_path.glob('launch_single_*.log')).read_text()
    assert 'single-model summary: 4 reports' in log and 'Оставлена на VM' in log


def test_launcher_keeps_library_when_name_is_already_archived(tmp_path):
    result, events = run_launcher(
        tmp_path, '--repeats=1',
        RECEIPT_EXISTS='orblib_i90.0_d1_nb250_ser0_geomabcdef12_0123456789.npz.json')
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
    assert not any(e.startswith('storage ') for e in events)
    assert list(tmp_path.glob('orblib_single/*_r0/*.npz'))
    assert 'уже в каталоге' in next(tmp_path.glob('launch_single_*.log')).read_text()


@pytest.mark.parametrize('conflict, code, message', [
    ('orblib_i90.0_d1_nb250_ser0_geomabcdef12_0123456789.npz', 0, 'индекс tar-архива'),
    ('orblib_other.npz', 1, 'не завершена')])
def test_launcher_treats_a_tar_indexed_name_as_archived(tmp_path, conflict, code, message):
    result, events = run_launcher(tmp_path, '--repeats=1', STORAGE_CONFLICT=conflict)
    assert result.returncode == code, result.stdout[-4000:] + result.stderr[-4000:]
    storage_calls = [e for e in events if e.startswith('storage ')]
    assert len(storage_calls) == 1 and ' prepare --resume ' in storage_calls[0]
    assert list(tmp_path.glob('orblib_single/*_r0/*.npz'))
    log = next(tmp_path.glob('launch_single_*.log')).read_text()
    assert message in log and f'Conflicting library metadata: {conflict}' in log


def test_launcher_no_upload_no_shutdown_and_failure_code(tmp_path):
    result, events = run_launcher(tmp_path, '--repeats=2', '--no-upload', '--no-shutdown',
                                  RUN_STATUS='failed')
    assert result.returncode == 1, result.stdout[-4000:] + result.stderr[-4000:]
    assert not any(e.startswith('storage ') or e.startswith('shutdown') for e in events)
    assert sum(e.startswith('run ') for e in events) == 2


def test_launcher_preflight_is_one_container_without_side_effects(tmp_path):
    result, events = run_launcher(tmp_path, '--preflight', '--rh=3.0')
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
    runs = [e.split() for e in events if e.startswith('run ')]
    assert len(runs) == 1 and '--preflight' in runs[0] and '--rh=3.0' in runs[0]
    assert not any(e.startswith(('storage ', 'shutdown')) for e in events)
    assert not any(' yandex:galAgama/out_' in e for e in events)


def test_launcher_reports_failed_shutdown(tmp_path):
    result, events = run_launcher(tmp_path, '--repeats=1', SHUTDOWN_RC='1')
    assert result.returncode == 0
    assert 'НЕ УДАЛОСЬ запланировать выключение' in next(tmp_path.glob('launch_single_*.log')).read_text()
    assert any(e.startswith('notify ') and 'Priority: urgent' in e and 'shutdown' in e for e in events)


def test_launcher_watchdog_stops_containers_and_uploads_before_shutdown(tmp_path):
    result, events = run_launcher(tmp_path, '--repeats=2', avail_mb=500,
                                  ORBLIB_MIN_AVAIL_MB='2048', HANG='1')
    assert result.returncode == 75, result.stdout[-4000:] + result.stderr[-4000:]
    stop = events.index(next(e for e in events if e.startswith('docker_stop')))
    emergency = max(i for i, e in enumerate(events) if 'galaxy_results_emergency' in e)
    assert stop < emergency < events.index('shutdown +1')
    assert not any(e.startswith('storage ') for e in events)
    assert 'СРАБОТАЛ ВАТЧДОГ' in next(tmp_path.glob('launch_single_*.log')).read_text()


def test_launcher_requires_a_parameter_source(tmp_path):
    result, events = run_launcher(tmp_path, '--repeats=1', '--rh=3.0', history=False)
    assert result.returncode == 1
    assert not any(e.startswith('run ') for e in events)
    assert 'нет 4UpsBoTorch_PCA_Sersic_' in next(tmp_path.glob('launch_single_*.log')).read_text()


def test_launcher_accepts_an_explicit_point_without_history(tmp_path):
    result, events = run_launcher(tmp_path, '--repeats=1', '--no-upload', '--no-shutdown',
                                  '--Q=1.0', '--gh=0.1', '--rh=2.0', '--rho0=50.0', history=False)
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
    run = next(e for e in events if e.startswith('run ')).split()
    assert {'--Q=1.0', '--gh=0.1', '--rh=2.0', '--rho0=50.0'} <= set(run)


def test_launcher_refuses_while_the_search_launcher_runs(tmp_path):
    (tmp_path / 'orblib').mkdir()
    with open(tmp_path / 'orblib/.launcher.lock', 'a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        result, events = run_launcher(tmp_path)
    assert result.returncode == 1
    assert not any(e.startswith(('run ', 'shutdown')) for e in events)


def test_launcher_help_and_bad_arguments_are_side_effect_free(tmp_path):
    launcher = tmp_path / LAUNCHER.name
    launcher.write_text(LAUNCHER.read_text())
    before = sorted(p.name for p in tmp_path.iterdir())
    result = subprocess.run(['bash', str(launcher), '--help'], capture_output=True, text=True,
                            timeout=15, cwd=tmp_path, env=dict(os.environ, PATH='/usr/bin:/bin'))
    assert result.returncode == 0 and '--repeats' in result.stdout
    bad = subprocess.run(['bash', str(launcher), '--stream-orblib'], capture_output=True, text=True,
                         timeout=15, cwd=tmp_path)
    assert bad.returncode == 2
    assert sorted(p.name for p in tmp_path.iterdir()) == before


# --------------------------------------------------------------------------
# Several different models in parallel (launch_multi_model.sh)
# --------------------------------------------------------------------------
MULTI_LAUNCHER = ROOT / 'py/launch_multi_model.sh'
# Made-up numbers in the three layouts; the last row carries a label.
MODELS_TEXT = (
    '# models\n'
    '89.5000 0.27 0.0 2.46 92.3 0.637 58.8 1.241 3e18 18.58 1\n'
    '89.5000 0.26 0.0 2.41 90.3 0.660 59.6 1.245 3e18 18.57 1\n'
    '90.000 0.28 0.01 2.50 94.0 0.617 1.250 2026-06-16 19:18:09.9\n'
    '88.5 0.29 0.0 2.30 85.0 0.70 59.5 1.260 3e18 18.50   # src.txt:7\n')


def test_models_file_rows_labels_and_duplicates(tmp_path):
    models = tmp_path / 'models.txt'
    models.write_text(MODELS_TEXT + 'garbage line\n')
    rows = runner.read_models(str(models))
    assert [r['incl'] for r in rows] == [89.5, 89.5, 90.0, 88.5]
    assert [r['penalty'] for r in rows] == [1.241, 1.245, 1.25, 1.26]
    assert rows[0]['source'] == 'models.txt:2' and rows[3]['source'] == 'src.txt:7'
    printed = subprocess.run([sys.executable, str(RUNNER_PATH), '--list-models', str(models)],
                             capture_output=True, text=True, timeout=30, check=True)
    lines = [line.split('\t') for line in printed.stdout.splitlines()]
    assert len(lines) == 4 and all(len(cells) == 8 for cells in lines)
    assert lines[2][:7] == ['90.0', '0.28', '0.01', '2.5', '94.0', '1.25', '0.617']
    models.write_text(MODELS_TEXT + '89.5 0.27 0.0 2.46 92.3 0.6 58.8 1.3 3e18 18.58 1\n')
    with pytest.raises(SystemExit):
        runner.read_models(str(models))
    (tmp_path / 'empty.txt').write_text('# nothing\n')
    assert subprocess.run([sys.executable, str(RUNNER_PATH), '--list-models',
                           str(tmp_path / 'empty.txt')], capture_output=True).returncode == 1


def test_models_outside_script_bounds_are_refused(tmp_path):
    bounds = runner.script_bounds()
    assert bounds['rh'] == (0.5, 30.0) and bounds == runner.script_bounds(str(SCRIPT))
    inside = '90.000 1.0 0.0 25.0 33.57 0.6 2.3 2026-10-06 00:00:00  # rh25\n'
    models = tmp_path / 'models.txt'
    models.write_text(inside)
    assert runner.read_models(str(models))[0]['rh'] == 25.0
    models.write_text(inside + '90.000 1.0 0.0 40.0 33.5 0.6 2.3 2026-10-06 00:00:00  # rh40\n')
    with pytest.raises(SystemExit, match=r'rh40: rh=40\.0 outside \[0\.5, 30\.0\]'):
        runner.read_models(str(models))
    printed = subprocess.run([sys.executable, str(RUNNER_PATH), '--list-models', str(models)],
                             capture_output=True, text=True, timeout=30)
    assert printed.returncode != 0 and not printed.stdout and 'rh=40.0 outside' in printed.stderr
    assert runner.bounds_violations(dict(Q=1.0, gh=-0.1, rh=0.5, rho0=120.0), bounds) == [
        'gh=-0.1 outside [0.0, 1.6]']


def test_runner_refuses_a_point_outside_bounds_before_any_work(tmp_path, monkeypatch):
    script = tmp_path / 'script.py'
    script.write_text("bounds_original = dict(Q=(0.05, 2.5), gh=(0.0, 1.6), rh=(0.5, 30.0), "
                      "rho0=(10.0, 120.0))\n")
    monkeypatch.setattr(runner, 'EXP_SCRIPT', str(script))
    monkeypatch.setattr(sys, 'argv', list(sys.argv))
    monkeypatch.chdir(tmp_path)
    args = args_for(tmp_path, Q=1.0, gh=0.0, rh=40.0, rho0=33.5, ref_penalty=2.3)
    assert runner.run(args) == 2
    report = json.loads((tmp_path / 'report.json').read_text())
    assert report['status'] == 'failed' and 'rh=40.0 outside [0.5, 30.0]' in report['error']
    assert not (tmp_path / 'orblib_single').exists()


def test_reference_source_label_overrides_command_line(tmp_path):
    ref = runner.resolve_reference(args_for(tmp_path, Q=1.0, gh=0.1, rh=2.0, rho0=50.0,
                                            ref_penalty=1.5, ref_source='J.txt:12'))
    assert ref['source'] == 'J.txt:12' and ref['penalty'] == 1.5


MULTI_PREFIX = PREFIX.replace(
    """printf '90.000 0.267 0 2.41 90.4 0.66 1.26 d t\\n' > "$WORK_DIR/$side\"""",
    """[ -z "$side" ] || exit 9""")


def run_multi(tmp_path, *args, models=MODELS_TEXT, **env):
    tmp_path.mkdir(exist_ok=True)
    launcher = tmp_path / MULTI_LAUNCHER.name
    launcher.write_text(MULTI_LAUNCHER.read_text())
    launcher_workdir(tmp_path, history=False)
    if models is not None:
        (tmp_path / 'models.txt').write_text(models)
    environment = dict(os.environ, HOME=str(tmp_path), ORBLIB_SWAPFILE='0',
                       ORBLIB_MEMINFO=str(tmp_path / 'meminfo'), ORBLIB_PSI_PATH=str(tmp_path / 'psi'),
                       ORBLIB_WATCH_INTERVAL='1', ORBLIB_STOP_GRACE='1', ORBLIB_MONITOR_INTERVAL='60',
                       SINGLE_BYTES_PER_REPEAT='0', ORBLIB_RESERVE_BYTES='0', **env)
    result = subprocess.run(['bash', '-c', MULTI_PREFIX, str(launcher), *args], cwd=tmp_path,
                            text=True, capture_output=True, timeout=90, env=environment)
    events_file = tmp_path / 'events'
    events = events_file.read_text().splitlines() if events_file.exists() else []
    return result, events


def test_multi_launcher_runs_each_model_once_and_delivers_every_library(tmp_path):
    assert MULTI_PREFIX != PREFIX
    result, events = run_multi(tmp_path, '--models=models.txt')
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
    runs = [e.split() for e in events if e.startswith('run ')]
    assert len(runs) == 4

    def value(run, flag):
        return run[run.index(flag) + 1]
    assert sorted(value(r, '--incl') for r in runs) == ['88.5', '89.5', '89.5', '90.0']
    assert {(value(r, '--Q'), value(r, '--rho0'), value(r, '--ref-penalty')) for r in runs} == {
        ('0.27', '92.3', '1.241'), ('0.26', '90.3', '1.245'), ('0.28', '94.0', '1.25'),
        ('0.29', '85.0', '1.26')}
    assert len({value(r, '--suffix') for r in runs}) == 4
    assert len({value(r, '--orblib-dir') for r in runs}) == 4
    assert {value(r, '--ref-source') for r in runs} >= {'src.txt:7', 'models.txt:2'}
    for run in runs:
        assert value(run, '--protocols') == 'exp' and value(run, '--n_threads') == '2'
        limit = next(p for p in run if p.startswith('--memory='))
        assert f"--memory-swap={limit.split('=')[1]}" in run
        assert '--side-file' not in run and '--preflight' not in run and '--stream-orblib' not in run
    uploads = [e for e in events if e.startswith('rclone copyto')]
    assert sum(' yandex:galAgama/out_testhost_d1_nb250_gh0_ser0_multi' in e for e in uploads) == 4
    assert any('galAgama/single_model/multi_d1_nb250_gh0_ser0_n4_' in e and 'models.txt' in e
               for e in uploads)
    storage_calls = [e for e in events if e.startswith('storage ')]
    assert len(storage_calls) == 8
    roots = sorted({call.split('--root ')[1].split()[0][-3:] for call in storage_calls})
    assert roots == ['_m0', '_m1', '_m2', '_m3']
    shutdown = events.index(next(e for e in events if e.startswith('shutdown')))
    assert shutdown > max(i for i, e in enumerate(events) if e.startswith(('rclone ', 'storage ')))
    assert events[shutdown] == 'shutdown +1'
    log = next(tmp_path.glob('launch_multi_*.log')).read_text()
    assert 'multi-model summary: 4 models' in log and '(src.txt:7)' in log


def test_multi_launcher_preflight_runs_all_models_without_side_effects(tmp_path):
    result, events = run_multi(tmp_path, '--models=models.txt', '--preflight')
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
    runs = [e.split() for e in events if e.startswith('run ')]
    assert len(runs) == 4 and all('--preflight' in r for r in runs)
    assert not any(e.startswith(('storage ', 'shutdown')) for e in events)
    assert not any(' yandex:galAgama/out_' in e for e in events)


def test_multi_launcher_skips_archived_and_reports_failures(tmp_path):
    result, events = run_multi(
        tmp_path / 'a', '--models=models.txt', '--no-shutdown',
        RECEIPT_EXISTS='orblib_i90.0_d1_nb250_ser0_geomabcdef12_0123456789.npz.json')
    assert result.returncode == 0
    assert not any(e.startswith(('storage ', 'shutdown')) for e in events)
    result, events = run_multi(tmp_path / 'b', '--models=models.txt', '--no-shutdown',
                               RUN_STATUS='failed')
    assert result.returncode == 1
    assert not any(e.startswith('storage ') for e in events)


def test_multi_launcher_treats_a_tar_indexed_name_as_archived(tmp_path):
    name = 'orblib_i90.0_d1_nb250_ser0_geomabcdef12_0123456789.npz'
    result, events = run_multi(tmp_path, '--models=models.txt', '--no-shutdown', STORAGE_CONFLICT=name)
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
    storage_calls = [e for e in events if e.startswith('storage ')]
    assert len(storage_calls) == 4 and all(' prepare --resume ' in e for e in storage_calls)
    log = next(tmp_path.glob('launch_multi_*.log')).read_text()
    assert log.count('индекс tar-архива, archive-first-wins') == 4
    assert len(list(tmp_path.glob('orblib_single/*_m*/*.npz'))) == 4


def test_multi_launcher_rejects_bad_models_without_side_effects(tmp_path):
    for args, models in (((), MODELS_TEXT), (('--models=missing.txt',), None),
                         (('--models=models.txt',), '# only a comment\n'),
                         (('--models=models.txt',), MODELS_TEXT + MODELS_TEXT.splitlines()[1] + '\n'),
                         (('--models=models.txt',), MODELS_TEXT + '90.0 1.0 0.0 40.0 33.5 0.6 2.3 d t\n'),
                         (('--models=models.txt', '--repeats=2'), MODELS_TEXT)):
        work = tmp_path / f'case{len(list(tmp_path.iterdir()))}'
        result, events = run_multi(work, *args, models=models)
        assert result.returncode == 2, (args, result.stdout + result.stderr)
        assert not events and not list(work.glob('launch_multi_*.log'))
    help_run = subprocess.run(['bash', str(MULTI_LAUNCHER), '--help'], capture_output=True,
                              text=True, timeout=15, cwd=tmp_path)
    assert help_run.returncode == 0 and '--models=FILE' in help_run.stdout


# --------------------------------------------------------------------------
# IC-seed scan (--ic-seeds)
# --------------------------------------------------------------------------
def test_seed_list_parsing_and_round_robin_split():
    assert runner.parse_seed_list('1-100') == list(range(1, 101))
    assert runner.parse_seed_list(' 1,5, 9-12 ') == [1, 5, 9, 10, 11, 12]
    for bad in ('0', '0-3', '-5', '5-3', '1,1', '1-3,2', '', ',', 'a', '1.5', str(2**31)):
        with pytest.raises(ValueError):
            runner.parse_seed_list(bad)
    chunks = runner.split_seeds(list(range(1, 101)), 4)
    assert [len(c) for c in chunks] == [25] * 4 and chunks[0][:3] == [1, 5, 9]
    assert sorted(s for c in chunks for s in c) == list(range(1, 101))
    assert any(42 in c for c in chunks)
    with pytest.raises(ValueError):
        runner.split_seeds([1, 2], 3)


def test_seed_mode_keeps_no_library_and_writes_outside_the_pool(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('HOSTNAME_SUFFIX', 'testhost')
    args = runner.parse_args(['--suffix', 'single20261004_101500r1', '--orblib-dir', 'orblib_single/x_r1',
                              '--ic-seeds', '2,6,10'])
    assert args.ic_seeds == [2, 6, 10] and args.protocols == ['exp']
    argv = runner.module_argv(args)
    assert '--save-orblib' not in argv and '--reuse-orblib' not in argv
    config = script_configuration(monkeypatch, argv)
    assert not config['SAVE_ORBLIB'] and not config['REUSE_ORBLIB'] and config['EXP_ID'] == 'd1_nb250_gh0_ser0'
    import fnmatch
    seed_file = f"seeds_{config['hostname_proc']}.txt"
    patterns = config['storage_patterns'] + config['host_patterns']
    assert not any(fnmatch.fnmatch(name, p) for name in (seed_file, runner.seed_table_path(seed_file))
                   for p in patterns)
    for bad in (['--ic-seeds', '0'], ['--ic-seeds', '1', '--protocols', 'exp,prod']):
        with pytest.raises(SystemExit):
            runner.parse_args(['--suffix', 's', '--orblib-dir', 'o', *bad])


def test_the_script_never_reseeds_and_samples_the_ics_once():
    calls = [ast.unparse(n.func) for n in ast.walk(TREE) if isinstance(n, ast.Call)]
    assert not any(c.endswith('setRandomSeed') for c in calls)
    assert calls.count('densityStars.sample') == 1
    assert any(isinstance(n, ast.Import) and n.names[0].name == 'agama' for n in TREE.body)


class SeedStore(FakeStore):
    def check_stop(self):
        if self.stop:
            raise storage.StorageStop('stop requested')


def seed_module(tmp_path, fail_seeds=(), stop_after=None, store=None):
    calls = []
    mod, seen = stub_module(tmp_path, None)
    mod.agama = SimpleNamespace(setRandomSeed=lambda k: calls.append(('seed', k)))

    def halo(pc, model, bounds, *rest, direct_params=None):
        seed = calls[-1][1]
        calls.append(('halo', seed, mod.UpsFile, list(mod._ups_recent)))
        mod._ups_recent.append(0.6)
        if stop_after is not None and seed == stop_after:
            store.stop = True
        if seed in fail_seeds:
            return -1e6
        penalty = 1.3 + seed * 1e-3
        with open(mod.UpsFile, 'a') as stream:
            stream.write(f'# storage-context ctx\n# Server: {mod.hostname_proc}\n'
                         f'90.000 0.2 0 2 90 0.6{seed} {penalty} 2026-10-04 10:00:00\n'
                         '# orbitlib times (s): sample_s=0.5 orbit_s=600.0 total_s=600.5 '
                         '(numOrbits=10 trajsize_stored=0 intTime=100.0 omp_threads=8)\n'
                         '# End of history\n\n')
        mod.number_of_find_w_U += 4
        return -penalty

    mod.halo_IC_lib_weights_pca_fixed = halo
    return mod, calls


def seed_args(tmp_path, seeds):
    return args_for(tmp_path, ic_seeds=seeds, seed_file=str(tmp_path / 'seeds_h_r0.txt'))


def run_seed_scan(tmp_path, seeds, **behaviour):
    store = SeedStore()
    mod, calls = seed_module(tmp_path, store=store, **behaviour)
    runner.prepare_module(mod, store)
    args = seed_args(tmp_path, seeds)
    report = runner.base_report(args, runner.resolve_reference(args))
    code = runner.execute_seeds(mod, args, report, store, lambda seed: ('rng', seed), storage)
    return code, json.loads(Path(args.report).read_text()), calls


def test_seed_scan_seeds_each_evaluation_and_records_the_seed(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write_history(tmp_path)
    code, report, calls = run_seed_scan(tmp_path, '3,7,42', fail_seeds=(7,))
    assert code == 1 and report['status'] == 'failed' and '7' in report['error']
    assert [c[:2] for c in calls] == [('seed', 3), ('halo', 3), ('seed', 7), ('halo', 7),
                                      ('seed', 42), ('halo', 42)]
    assert all(c[2].endswith('seeds_h_r0.txt') and c[3] == [] for c in calls if c[0] == 'halo')
    results = report['ic_seeds']['results']
    assert results['3']['status'] == 'ok' and results['7']['status'] == 'failed'
    assert results['42']['penalty'] == pytest.approx(1.342) and results['42']['omp_threads'] == 8
    assert results['42']['ic_seed'] == 42 and results['42']['orbit_s'] == 600.0
    text = (tmp_path / 'seeds_h_r0.txt').read_text().splitlines()
    marks = [i for i, line in enumerate(text) if line.startswith('# ic_seed:')]
    assert [text[i].split()[2] for i in marks] == ['3', '7', '42']
    assert text[marks[0] + 2] == '# Server: h_d1_nb250_gh0_ser0_s'      # seed line precedes the block
    assert set(runner.read_seed_history(tmp_path / 'seeds_h_r0.txt')) == {3, 42}
    table = (tmp_path / 'seeds_h_r0.tsv').read_text().splitlines()
    assert table[0].split('\t') == list(runner.SEED_TABLE_COLUMNS)
    assert [row.split('\t')[:2] for row in table[1:]] == [['3', 'ok'], ['7', 'failed'], ['42', 'ok']]
    assert 'seed     42 ok' in runner.format_report(report)

    # Resume: only the failed seed is evaluated again; the others come from the history.
    code, report, calls = run_seed_scan(tmp_path, '3,7,42')
    assert code == 0 and report['status'] == 'ok'
    assert [c[:2] for c in calls] == [('seed', 7), ('halo', 7)]
    assert report['ic_seeds']['results']['3']['resumed'] is True
    assert set(runner.read_seed_history(tmp_path / 'seeds_h_r0.txt')) == {3, 7, 42}


def test_seed_scan_stops_between_seeds(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write_history(tmp_path)
    code, report, calls = run_seed_scan(tmp_path, '1-4', stop_after=2)
    assert code == 75 and report['status'] == 'stopped'
    assert [c[1] for c in calls if c[0] == 'halo'] == [1, 2]
    assert sorted(report['ic_seeds']['results']) == ['1', '2']


def test_seed_history_parser_ignores_incomplete_and_failed_blocks(tmp_path):
    path = tmp_path / 'seeds.txt'
    path.write_text('# ic_seed: 1\n# Server: h\n90 1 0 2 9 0.5 1.31 d t\n# End of history\n\n'
                    '# ic_seed: 2\n# Server: h\n90 1 0 2 9 0.5 1.32 d t\n'                # no end
                    '#Error with parameters ... Error: x'                               # no newline
                    )
    runner.mark_seed(path, 3)
    with open(path, 'a') as stream:
        stream.write('# Server: h\n90 1 0 2 9 0.5 1000000.0 d t\n# End of history\n\n'
                     '# Server: h\n90 1 0 2 9 0.5 1.20 d t\n# End of history\n')   # no seed line
    runner.mark_seed(path, 4)
    with open(path, 'a') as stream:
        stream.write('# Server: h\n90 1 0 2 9 0.7 1.34 d t\n# End of history\n')
    assert '\n# ic_seed: 3 ' in path.read_text()
    assert runner.read_seed_history(path) == {1: dict(upsilon=0.5, penalty=1.31),
                                              4: dict(upsilon=0.7, penalty=1.34)}
    assert runner.read_seed_history(tmp_path / 'missing.txt') == {}


def seed_report(path, suffix, results, requested, started, updated, status='ok'):
    path.write_text(json.dumps(dict(
        status=status, suffix=suffix, reference=dict(penalty=1.30), grid=dict(identical=True),
        orblib=dict(name='orblib_x.npz', stored=False), protocols={}, deltas={},
        started=started, updated=updated,
        ic_seeds=dict(requested=requested, results={
            str(s): dict(status='ok', penalty=p, upsilon=0.66, orbit_s=600.0, wall_s=630.0,
                         peak_rss_mb=2400.0, omp_threads=8, resumed=s == 1) if p is not None
            else dict(status='failed', error='x') for s, p in results.items()}))))
    return path


def test_seed_scan_summary(tmp_path):
    paths = [seed_report(tmp_path / 'r0.json', 'r0', {1: 1.28, 3: 1.32, 42: 1.33}, [1, 3, 42],
                         '2026-10-04T10:00:00', '2026-10-04T12:00:00'),
             seed_report(tmp_path / 'r1.json', 'r1', {2: 1.34, 4: None}, [2, 4],
                         '2026-10-04T10:00:00', '2026-10-04T11:00:00', status='failed')]
    reports, summary = runner.summarize(paths)
    scan = summary['seed_scan']
    assert (scan['requested'], scan['ok'], scan['missing']) == (5, 4, [4])
    assert scan['penalty']['mean'] == pytest.approx(1.3175) and scan['seed42_penalty'] == 1.33
    assert scan['sem'] == pytest.approx(scan['penalty']['std'] / 2)
    assert scan['quantiles']['median'] == pytest.approx(1.325)
    assert scan['mean_minus_ref'] == pytest.approx(0.0175) and scan['fraction_below_ref'] == 0.25
    assert scan['distinct_penalties'] == 4 and scan['identical_realisations'] is False
    assert scan['omp_threads'] == [8] and scan['models_per_hour'] == pytest.approx(1.5)
    assert [row['seed'] for row in scan['rows']] == [1, 2, 3, 4, 42]
    assert summary['peak_rss_mb']['max'] == 2400.0
    text = runner.format_summary(reports, summary)
    assert 'seed scan: 4/5 ok, missing=[4]' in text and '\n    42\tok\t1.33\t' in text
    assert runner.main(['--summarize', str(paths[0])]) == 0
    assert runner.main(['--summarize', *map(str, paths)]) == 1
    assert runner.summarize([fake_report(tmp_path / 'p.json', 'p', 1.26, 1.25, 1500)])[1]['seed_scan'] is None


SEED_PREFIX = PREFIX.replace(
    "local prev='' sfx='' dir='' report='' side=''",
    "local prev='' sfx='' dir='' report='' side='' seedf='' seeds=''").replace(
    '--report) report="${a#/workspace/}" ;; --side-file) side="$a" ;;',
    '--report) report="${a#/workspace/}" ;; --side-file) side="$a" ;;\n'
    '            --seed-file) seedf="$a" ;; --ic-seeds) seeds="$a" ;;').replace(
    '    mkdir -p "$WORK_DIR/$dir"\n',
    r'''    if [ -n "$seedf" ]; then
        for s in ${seeds//,/ }; do
            printf '# ic_seed: %s\n# Server: x\n90.000 0.267 0 2.41 90.4 0.66 1.3 d t\n# End of history\n\n' "$s" >> "$WORK_DIR/$seedf"
        done
        printf 'seed\tstatus\n' > "$WORK_DIR/${seedf%.txt}.tsv"
        command python3 -c 'import json, sys
seeds = [int(s) for s in sys.argv[2].split(",")]
json.dump(dict(status="ok", suffix=sys.argv[1], reference=dict(penalty=1.24), protocols={}, deltas={},
               ic_seeds=dict(requested=seeds, results={str(s): dict(status="ok", penalty=1.3 + s / 1000) for s in seeds})),
          open(sys.argv[3], "w"))' "$sfx" "$seeds" "$WORK_DIR/$report"
        return 0
    fi
    mkdir -p "$WORK_DIR/$dir"
''')


def test_launcher_seed_scan_splits_seeds_and_keeps_no_library(tmp_path):
    assert SEED_PREFIX.count('seedf') > 3
    result, events = run_launcher(tmp_path, '--ic-seeds=1-10', '--repeats=4', prefix=SEED_PREFIX)
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
    runs = [e.split() for e in events if e.startswith('run ')]
    assert len(runs) == 4
    lists = [run[run.index('--ic-seeds') + 1] for run in runs]
    seeds = [int(s) for chunk in lists for s in chunk.split(',')]
    assert sorted(seeds) == list(range(1, 11)) and '1,5,9' in lists
    files = {run[run.index('--seed-file') + 1] for run in runs}
    assert len(files) == 4 and all(f.startswith('seeds_testhost_d1_nb250_gh0_ser0_single') for f in files)
    assert not any('--protocols' in p for run in runs for p in run)
    uploads = [e for e in events if e.startswith('rclone copyto')]
    assert not any(' yandex:galAgama/out_' in e for e in uploads)
    remote = 'yandex:galAgama/seed_scan/seeds_d1_nb250_gh0_ser0_i90.0_'
    assert sum(remote in e and '/seeds_testhost_' in e for e in uploads) == 8     # .txt + .tsv per worker
    assert any(remote in e and 'summary_single_' in e for e in uploads)
    assert not any(e.startswith(('storage ', 'rclone lsf')) for e in events)
    assert not list(tmp_path.glob('orblib_single/*/*.npz'))
    shutdown = events.index('shutdown +1')
    assert shutdown > max(i for i, e in enumerate(events) if e.startswith('rclone copyto'))
    log = next(tmp_path.glob('launch_seeds_*.log')).read_text()
    assert 'seed scan: 10/10 ok' in log and 'библиотеки не сохраняются' in log


def test_launcher_seed_scan_rejects_bad_requests_without_side_effects(tmp_path):
    for args in (('--ic-seeds=0-3',), ('--ic-seeds=1-2', '--repeats=4'),
                 ('--ic-seeds=1-10', '--protocols=exp,prod')):
        work = tmp_path / f'case{len(list(tmp_path.iterdir()))}'
        work.mkdir()
        result, events = run_launcher(work, *args, prefix=SEED_PREFIX)
        assert result.returncode == 2, (args, result.stdout + result.stderr)
        assert not events and not list(work.glob('launch_*.log'))


def test_diagnostic_hook_bypasses_orbit_storage_solve_and_history(tmp_path):
    mod, calls = real_halo_module(tmp_path, None)
    mod.SAVE_ORBLIB = mod.REUSE_ORBLIB = False
    runner.prepare_module(mod, None)
    received = []

    def forbidden(*args, **kwargs):
        pytest.fail('Non-orbital diagnostic attempted sampling or fitting')

    mod.densityStars.sample = forbidden
    mod.agama.solveOpt = forbidden

    def capture(**values):
        received.append(values)
        return {'status': 'preflight'}

    result = mod.halo_IC_lib_weights_pca_fixed(
        numpy.zeros(4), None, mod.bounds_original, mod.densityStars, mod.datasets, 2, 3,
        direct_params=dict(Q=1.0, gh=0.0, rh=3.0, rho0=50.0), diagnostic=capture)
    assert result == {'status': 'preflight'} and calls.orbit == 0
    assert received[0]['num_orbits'] == N_ORBITS
    assert received[0]['int_time'] == 100 and received[0]['regul'] == 1
    assert received[0]['upsilon_bounds'] == (0.1, 1.6)
    assert received[0]['solve_library'] is mod.solve_orbit_library
    assert not list(tmp_path.rglob('*.npz')) and not list(tmp_path.rglob('out_*'))


@pytest.mark.parametrize('case', ['save', 'reuse', 'store', 'bounds', 'nonfinite', 'q1'])
def test_diagnostic_hook_fails_closed_before_any_work(tmp_path, case):
    mod, calls = real_halo_module(tmp_path, None)
    mod.SAVE_ORBLIB = mod.REUSE_ORBLIB = False
    runner.prepare_module(mod, None)
    params = dict(Q=0.5, gh=0.0, rh=3.0, rho0=50.0)
    if case == 'save':
        mod.SAVE_ORBLIB = True
    elif case == 'reuse':
        mod.REUSE_ORBLIB = True
    elif case == 'store':
        mod.orblib_store = object()
    elif case == 'bounds':
        params['rh'] = 31
    elif case == 'nonfinite':
        params['rh'] = float('inf')
    else:
        mod.Q1 = True
    before = params.copy()
    with pytest.raises(ValueError):
        mod.halo_IC_lib_weights_pca_fixed(
            numpy.zeros(4), None, mod.bounds_original, mod.densityStars, mod.datasets, 2, 3,
            direct_params=params, diagnostic=lambda **kw: pytest.fail('callback unexpectedly called'))
    assert params == before and calls.orbit == 0


def test_diagnostic_callback_exception_is_not_converted_to_sentinel(tmp_path):
    mod, calls = real_halo_module(tmp_path, None)
    mod.SAVE_ORBLIB = mod.REUSE_ORBLIB = False
    runner.prepare_module(mod, None)

    def fail(**kw):
        raise ValueError('field mismatch')

    with pytest.raises(ValueError, match='field mismatch'):
        mod.halo_IC_lib_weights_pca_fixed(
            numpy.zeros(4), None, mod.bounds_original, mod.densityStars, mod.datasets, 2, 3,
            direct_params=dict(Q=1.0, gh=0.0, rh=3.0, rho0=50.0), diagnostic=fail)
    assert calls.orbit == 0


@pytest.mark.parametrize('dtype', [numpy.float32, numpy.float64])
def test_shared_solver_preserves_original_penalty_formula(tmp_path, dtype):
    mod, calls = real_halo_module(tmp_path, None)

    class Dataset:
        cons_val = numpy.array([1.0, 2.0])

        def getOrbitMatrix(self, matrix, upsilon):
            return matrix * upsilon

        def getPenalty(self, prediction, upsilon):
            return prediction**2 / upsilon

    datasets = [Dataset(), Dataset()]
    mats = [numpy.arange(16, dtype=dtype).reshape(8, 2) + k for k in (1, 2)]
    upsilon, mult = 0.7, 20.0
    rhs, pen_cons, pen_reg = [d.cons_val / mult for d in datasets], [numpy.ones(2)] * 2, numpy.ones(8)
    matrix = [d.getOrbitMatrix(m, upsilon).T for d, m in zip(datasets, mats)]
    weights = mod.agama.solveOpt(matrix=matrix, rhs=rhs, rpenq=pen_cons, xpenq=pen_reg) * mult
    superpositions = [weights.dot(m) for m in mats]
    penalties = [d.getPenalty(s, upsilon) for d, s in zip(datasets, superpositions)]
    expected = numpy.sum(penalties[1])
    actual, _ = mod.solve_orbit_library(upsilon, mats, datasets, rhs, pen_cons, pen_reg, mult)
    details = mod.solve_orbit_library(upsilon, mats, datasets, rhs, pen_cons, pen_reg, mult, details=True)
    assert actual == expected == details['penalty']
    numpy.testing.assert_array_equal(details['weights'], weights)
    for i in range(2):
        numpy.testing.assert_array_equal(details['residuals'][i], matrix[i].dot(weights)-datasets[i].cons_val)


def init_results_git_repo(base_dir):
    remote = base_dir / 'remote.git'
    results = base_dir / 'results'
    subprocess.run(['git', 'init', '--bare', str(remote)], check=True, capture_output=True)
    subprocess.run(['git', 'clone', str(remote), str(results)], check=True, capture_output=True)
    subprocess.run(['git', '-C', str(results), 'config', 'user.name', 'Test User'], check=True)
    subprocess.run(['git', '-C', str(results), 'config', 'user.email', 'test@example.com'], check=True)
    (results / '.gitignore').write_text('*.npz\n*.tar\n')
    write_history(results)
    models_dir = results / 'logs' / 'Q1d1_rh_bounds'
    models_dir.mkdir(parents=True)
    (models_dir / 'models_probe.txt').write_text(MODELS_TEXT)
    subprocess.run(['git', '-C', str(results), 'add', '-A'], check=True)
    subprocess.run(['git', '-C', str(results), 'commit', '-m', 'init'], check=True, capture_output=True)
    subprocess.run(['git', '-C', str(results), 'push', '-u', 'origin', 'HEAD'], check=True, capture_output=True)
    return remote, results


def test_multi_launcher_git_results_syncs_and_pushes_without_rclone(tmp_path):
    remote, results = init_results_git_repo(tmp_path)
    work = tmp_path / 'py'
    work.mkdir()
    result, events = run_multi(work, '--models=models_probe.txt', f'--results-dir={results}',
                               '--no-shutdown', models=None)
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
    assert not any(e.startswith(('rclone ', 'storage ')) for e in events)
    assert not list(work.glob('4Ups*')) and not list(work.glob('out_*'))
    assert len(list(work.glob('orblib_single/*_m*/*.npz'))) == 4
    merged = results / 'out_testhost_d1_nb250_gh0_ser0.txt'
    assert merged.exists() and not merged.is_symlink()
    assert merged.read_text().count('HASH:') == 4
    verify = tmp_path / 'verify'
    subprocess.run(['git', 'clone', str(remote), str(verify)], check=True, capture_output=True)
    assert (verify / 'out_testhost_d1_nb250_gh0_ser0.txt').read_text().count('HASH:') == 4
    assert len(list(verify.glob('logs/multi_d1_nb250_gh0_ser0_n4_*/summary_multi_*.txt'))) == 1
    assert len(list(verify.glob('logs/multi_d1_nb250_gh0_ser0_n4_*/models_probe.txt'))) == 1


def test_single_launcher_git_results_pulls_history_and_pushes_results(tmp_path):
    remote, results = init_results_git_repo(tmp_path)
    work = tmp_path / 'py'
    work.mkdir()
    result, events = run_launcher(work, '--repeats=2', f'--results-dir={results}',
                                  '--no-shutdown', history=False)
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
    assert not any(e.startswith(('rclone ', 'storage ')) for e in events)
    assert not (work / '4UpsBoTorch_PCA_Sersic_test_p0.txt').exists()
    assert not list(work.glob('out_*'))
    merged = results / 'out_testhost_d1_nb250_gh0_ser0.txt'
    assert merged.exists() and not merged.is_symlink()
    assert merged.read_text().count('HASH:') == 2
    verify = tmp_path / 'verify'
    subprocess.run(['git', 'clone', str(remote), str(verify)], check=True, capture_output=True)
    assert (verify / 'out_testhost_d1_nb250_gh0_ser0.txt').read_text().count('HASH:') == 2
    assert len(list(verify.glob('logs/single_d1_nb250_gh0_ser0_i90.0_*/summary_single_*.txt'))) == 1


def test_l24_builds_only_pot_orbit_without_baseline_overhead(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    mod, _ = real_halo_module(tmp_path, None)
    mod.SAVE_ORBLIB = mod.REUSE_ORBLIB = False
    mod.POT_LMAX, mod.POT_NGRID, mod.POT_TAG = 24, 184, '_l24n184'
    runner.prepare_module(mod, None)
    pot_calls = []

    def make_potential(**kw):
        pot_calls.append(kw)
        return SimpleNamespace(Tcirc=lambda ic: numpy.ones(len(ic)), tag=kw)

    mod.agama.Potential = make_potential
    value = mod.halo_IC_lib_weights_pca_fixed(
        numpy.zeros(4), None, mod.bounds_original, mod.densityStars, mod.datasets, 2, 3,
        direct_params=dict(Q=0.267, gh=0.0, rh=2.41, rho0=90.4))
    assert value < 0
    assert len(pot_calls) == 1
    assert pot_calls[0]['lmax'] == 24 and pot_calls[0]['gridSizeR'] == 184

    pot_calls.clear()
    captured = []
    mod.halo_IC_lib_weights_pca_fixed(
        numpy.zeros(4), None, mod.bounds_original, mod.densityStars, mod.datasets, 2, 3,
        direct_params=dict(Q=0.267, gh=0.0, rh=2.41, rho0=90.4),
        diagnostic=lambda **kw: captured.append(kw['baseline'].tag) or {'ok': True})
    assert len(pot_calls) == 1
    assert captured[0]['lmax'] == 4 and captured[0]['gridSizeR'] == 23


def test_runner_l24_and_q1_flags_propagate_to_module_argv(monkeypatch):
    monkeypatch.setenv('HOSTNAME_SUFFIX', 'testhost')
    args = runner.parse_args(['--suffix', 's0', '--orblib-dir', 'orblib', '--l24'])
    argv = runner.module_argv(args)
    assert '--l24' in argv
    cfg = script_configuration(monkeypatch, argv)
    assert cfg['EXP_ID'] == 'd1_nb250_gh0_l24n184_ser0'

    args_q1 = runner.parse_args(['--suffix', 's1', '--orblib-dir', 'orblib', '--Q1'])
    argv_q1 = runner.module_argv(args_q1)
    assert '--Q1' in argv_q1
    cfg_q1 = script_configuration(monkeypatch, argv_q1)
    assert cfg_q1['EXP_ID'] == 'Q1d1_nb250_gh0_ser0'


def test_paired_seed_scan_summary_and_list_models_validation(tmp_path):
    r0 = tmp_path / 'report_m0.json'
    r1 = tmp_path / 'report_m1.json'
    r0.write_text(json.dumps(dict(
        status='ok', suffix='m0', incl=90.0,
        params=dict(Q=0.268, gh=0.0, rh=2.42, rho0=90.3),
        reference=dict(penalty=1.44, upsilon=0.66, source='freeQ'),
        protocols={}, deltas={}, started='2026-10-25T10:00:00', updated='2026-10-25T11:00:00',
        ic_seeds=dict(requested=[1, 2, 3], results={
            '1': dict(status='ok', penalty=1.45, upsilon=0.66, orbit_s=600.0, wall_s=620.0,
                      peak_rss_mb=2200.0, omp_threads=4, resumed=False),
            '2': dict(status='ok', penalty=1.50, upsilon=0.65, orbit_s=600.0, wall_s=620.0,
                      peak_rss_mb=2250.0, omp_threads=4, resumed=False),
            '3': dict(status='ok', penalty=1.49, upsilon=0.67, orbit_s=600.0, wall_s=620.0,
                      peak_rss_mb=2210.0, omp_threads=4, resumed=False)}))))
    r1.write_text(json.dumps(dict(
        status='ok', suffix='m1', incl=90.0,
        params=dict(Q=1.0, gh=0.0, rh=28.03, rho0=43.45),
        reference=dict(penalty=1.53, upsilon=0.47, source='Q1'),
        protocols={}, deltas={}, started='2026-10-25T11:00:00', updated='2026-10-25T12:00:00',
        ic_seeds=dict(requested=[1, 2, 3], results={
            '1': dict(status='ok', penalty=1.55, upsilon=0.46, orbit_s=610.0, wall_s=630.0,
                      peak_rss_mb=2300.0, omp_threads=4, resumed=False),
            '2': dict(status='ok', penalty=1.56, upsilon=0.47, orbit_s=610.0, wall_s=630.0,
                      peak_rss_mb=2310.0, omp_threads=4, resumed=False),
            '3': dict(status='ok', penalty=1.61, upsilon=0.47, orbit_s=610.0, wall_s=630.0,
                      peak_rss_mb=2290.0, omp_threads=4, resumed=False)}))))
    reports, summary = runner.summarize([str(r0), str(r1)])
    scan = summary['seed_scan']
    assert scan['missing'] == []
    assert len(scan['by_model']) == 2
    assert scan['by_model'][0]['suffix'] == 'm0' and scan['by_model'][0]['penalty']['mean'] == pytest.approx(1.48)
    assert scan['by_model'][1]['suffix'] == 'm1' and scan['by_model'][1]['penalty']['mean'] == pytest.approx(1.5733333333333333)
    assert len(scan['paired']) == 1
    pair = scan['paired'][0]
    assert (pair['base_suffix'], pair['other_suffix'], pair['n'], pair['seeds']) == ('m0', 'm1', 3, [1, 2, 3])
    assert pair['dp']['mean'] == pytest.approx((0.10 + 0.06 + 0.12) / 3)
    assert pair['ref_dp'] == pytest.approx(0.09)
    assert pair['fraction_gt_zero'] == 1.0 and pair['fraction_lt_zero'] == 0.0
    assert pair['sem'] == pytest.approx(pair['dp']['std'] / (3 ** 0.5))
    assert pair['n_for_sem_0p01'] >= 2
    text = runner.format_summary(reports, summary)
    assert 'm0: status=ok  peak_rss=2250.0 MB' in text
    assert 'model m0: 3/3 ok' in text and 'paired (m1 - m0): n=3' in text

    models = tmp_path / 'models.txt'
    models.write_text(MODELS_TEXT)
    assert runner.main(['--list-models', str(models), '--protocols', 'exp,reuse,prod']) == 0
    assert runner.main(['--list-models', str(models), '--ic-seeds', '1-20']) == 0
    for bad in (['--ic-seeds', '0'], ['--ic-seeds', '1-20', '--protocols', 'exp,prod'], ['--protocols', 'prod']):
        with pytest.raises(SystemExit):
            runner.parse_args(['--list-models', str(models), *bad])
