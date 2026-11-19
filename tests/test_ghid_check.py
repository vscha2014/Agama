"""gh_id variants of the harness and the gh_id check drivers (ghid_check.py).

No AGAMA, docker or cloud: harness code is executed from its AST (configuration block,
bootstrap noise, orblib_key); the driver's selection, library lookup/validation and guards
run on small files and fake modules.
"""
import argparse
import ast
import hashlib
import importlib.util
import os
import socket
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'py/Fornax_P21_PCA_w3Sersic_orblib_exp.py'
TREE = ast.parse(SCRIPT.read_text())
sys.path.insert(0, str(ROOT / 'py'))
spec = importlib.util.spec_from_file_location('ghid_check', ROOT / 'py/ghid_check.py')
gc = importlib.util.module_from_spec(spec)
sys.modules['ghid_check'] = gc
spec.loader.exec_module(gc)

TAG = 'd1_nb250_gh0_l24n184_ser0'
HEADER = 'id\tkind\tQ\tgh\trh\trho0\talpha\tbeta\tseed\tstatus\tpenalty\tupsilon\tlibrary\n'
LIB = 'orblib_i90.0_d1_nb250_ser0_l24n184_geom{}_{}.npz'


# --------------------------------------------------------------------------
# Harness
# --------------------------------------------------------------------------
def configuration(monkeypatch, tmp_path, *args):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, 'argv', [str(SCRIPT), *args])
    start = next(i for i, node in enumerate(TREE.body)
                 if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == 'parser')
    end = next(i for i, node in enumerate(TREE.body)
               if isinstance(node, ast.Import) and node.names[0].name == 'agama')
    namespace = dict(argparse=argparse, numpy=numpy, os=os, socket=socket, hashlib=hashlib)
    exec(compile(ast.Module(body=TREE.body[start:end], type_ignores=[]), str(SCRIPT), 'exec'), namespace)
    return namespace


def function(name, **extra):
    node = next(n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name == name)
    namespace = dict(dict(numpy=numpy, hashlib=hashlib, os=os, incl=90.0, DOUBLE=True, N_BIN=250, SER_ID=0,
                          GEOM_HASH='0a6d7143', ORBLIB_DIR='orblib', POT_TAG='_l24n184'), **extra)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(SCRIPT), 'exec'), namespace)
    return namespace[name]


@pytest.mark.parametrize('gh_id, variant', [(0, ('t', 't', False)), (1, ('n', 't', True)), (2, ('n', 'n', True)),
                                             (3, ('t', 't', True)), (4, ('t', 'a', True))])
def test_gh_id_variants_and_isolated_history(monkeypatch, tmp_path, gh_id, variant):
    cfg = configuration(monkeypatch, tmp_path, '--l24', '--gh-id', str(gh_id))
    assert (cfg['DATA_SYMMETRY'], cfg['MODEL_SYMMETRY'], cfg['PAIRED_BOOT']) == variant
    assert cfg['HISTORY_ID'] == f'd1_nb250_gh{gh_id}_l24n184_ser0'
    assert all(f'_gh{gh_id}_' in p for p in cfg['storage_patterns'] + cfg['host_patterns'])


@pytest.mark.parametrize('flag', ['--save-orblib', '--reuse-orblib', '--stream-orblib'])
def test_gh_id_2_refuses_library_storage(monkeypatch, tmp_path, flag):
    with pytest.raises(SystemExit):
        configuration(monkeypatch, tmp_path, '--gh-id', '2', flag)
    with pytest.raises(SystemExit):
        configuration(monkeypatch, tmp_path, '--gh-id', '4', flag)
    for gh_id in ('1', '3'):
        assert configuration(monkeypatch, tmp_path, '--gh-id', gh_id, '--reuse-orblib')['REUSE_ORBLIB']


def test_unknown_gh_id_rejected(monkeypatch, tmp_path):
    with pytest.raises(SystemExit):
        configuration(monkeypatch, tmp_path, '--gh-id', '5')


def test_driver_modes_and_gh_ids(tmp_path):
    common = ['--state-dir', str(tmp_path)]
    assert gc.parse_args(common, 'reuse').gh_id == 1
    three = gc.parse_args(common, 'reuse', 3)
    assert (three.gh_id, three.suffix) == (3, 'ghcheck3') and 'reuse_gh3_' in three.orblib_dir
    assert gc.parse_args(common, 'rebuild').gh_id == 2
    assert gc.parse_args(common, 'rebuild', 4).suffix == 'ghcheck4'
    for mode, gh_id in (('reuse', 2), ('reuse', 4), ('reuse', 0), ('rebuild', 3), ('rebuild', 1)):
        with pytest.raises(ValueError):
            gc.parse_args(common, mode, gh_id)
    wrapper = (ROOT / 'py/run_ghid3_reuse.py').read_text()
    assert "main('reuse', gh_id=3)" in wrapper
    assert "main('rebuild', gh_id=4)" in (ROOT / 'py/run_ghid4_rebuild.py').read_text()


def test_data_and_model_targets_use_their_own_symmetry():
    source = SCRIPT.read_text()
    assert "symmetry  = MODEL_SYMMETRY" in source
    assert "**dict(kinemParams2, symmetry=DATA_SYMMETRY))" in source
    datasets = [n for n in ast.walk(TREE) if isinstance(n, ast.Call) and ast.unparse(n.func).endswith('KinemDatasetGH')]
    assert datasets and all('**kinemParams2' in ast.unparse(n) for n in datasets)


def doubled_sample():
    src = numpy.array([2, 0, 0, 1, 2, 1])      # sorted rows of 3 stars, each with its copy
    sgn = numpy.array([1., 1., -1., -1., -1., 1.])
    err = numpy.array([0.3, 0.1, 0.1, 0.2, 0.3, 0.2])
    return err, src, sgn


def test_unpaired_noise_is_the_nominal_draw():
    noise = function('bootstrap_velocity_noise')
    err, src, sgn = doubled_sample()
    numpy.random.seed(42)
    expected = numpy.hstack([err] * 4) * numpy.random.normal(size=4 * len(err))
    numpy.random.seed(42)
    assert numpy.array_equal(noise(err, src, sgn, 4, 3, False), expected)


def test_paired_noise_copy_repeats_the_original_with_minus_sign():
    noise = function('bootstrap_velocity_noise')
    err, src, sgn = doubled_sample()
    numpy.random.seed(42)
    d = noise(err, src, sgn, 5, 3, True).reshape(5, -1)
    assert d.shape == (5, 6)
    for star in range(3):
        plus, minus = numpy.where((src == star) & (sgn > 0))[0][0], numpy.where((src == star) & (sgn < 0))[0][0]
        assert numpy.array_equal(d[:, minus], -d[:, plus]) and numpy.all(d[:, plus] != 0)
    assert not numpy.allclose(d[0], d[1])     # independent across bootstrap realisations


def test_orblib_key_marks_model_symmetry_only_when_not_t():
    plain = function('orblib_key')(0.27, 0.0, 2.6, 91.0)
    assert function('orblib_key', MODEL_SYMMETRY='t')(0.27, 0.0, 2.6, 91.0) == plain
    other = function('orblib_key', MODEL_SYMMETRY='n')(0.27, 0.0, 2.6, 91.0)
    assert other[0] != plain[0] and gc.strip_geom(other[0]) != gc.strip_geom(plain[0])
    axi = function('orblib_key', MODEL_SYMMETRY='a')(0.27, 0.0, 2.6, 91.0)
    assert len({plain[0], other[0], axi[0]}) == 3


# --------------------------------------------------------------------------
# Driver: selection and libraries
# --------------------------------------------------------------------------
def write_search(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(HEADER + ''.join('\t'.join(str(v) for v in row) + '\n' for row in rows))
    return str(path)


@pytest.fixture
def search(tmp_path):
    a = write_search(tmp_path / f'logs/localpca/localpca_alpha_{TAG}_i90.0_1/search.tsv', [
        (0, 'initial', 0.98, 0.0, 30.0, 36.0, 2.0, '', 42, 'ok', 1.1165, 0.56, LIB.format('0a6d7143', 'aaaaaaaaaa')),
        (1, 'bo', 0.99, 0.0, 29.9, 36.3, 2.937, '', 42, 'ok', 1.0976, 0.54, LIB.format('0a6d7143', 'bbbbbbbbbb')),
        (2, 'prior', 0.99, 0.0, 29.9, 36.3, '', '', '', 'ok', 0.5, 0.54, ''),
        (3, 'bo', 0.99, 0.0, 29.9, 36.3, 2.9, '', 7, 'ok', 0.9, 0.54, ''),
        (4, 'bo', 0.99, 0.0, 29.9, 36.3, 2.9, '', 42, 'failed', 0.1, 0.54, '')])
    b = write_search(tmp_path / f'logs/localpca/localpca_{TAG}_i90.0_2/search.tsv', [
        (80, 'bo', 0.2712, 0.0004, 2.616, 91.1, '', '', 42, 'ok', 1.5052, 0.62, LIB.format('b99b4c93', 'cccccccccc'))])
    c = write_search(tmp_path / f'logs/rhprofile/rhprofile_{TAG}_i90.0_3/beta_10.0_rh_5.0/search.tsv', [
        (2, 'initial', 0.2712, 0.0004, 5.0, 91.1, 2.0, 10.0, 42, 'ok', 1.47, 0.6, LIB.format('0a6d7143', 'dddddddddd'))])
    d = write_search(tmp_path / 'logs/localpca/localpca_d1_nb250_gh0_ser0_i90.0_4/search.tsv', [
        (1, 'bo', 0.27, 0.0, 2.6, 91.0, '', '', 42, 'ok', 0.01, 0.6, '')])
    return [a, b, c, d]


def test_selection_best_per_family_seed_and_frozen_beta(search):
    points = gc.select_points(gc.read_search_rows(search), 42, 0.8, 0.5)
    near, compact = points['nearsph'], points['compact']
    assert (near['penalty'], near['alpha'], near['beta']) == (1.0976, 2.937, None)
    assert (compact['penalty'], compact['alpha']) == (1.5052, None)     # beta=10 cell and non-l24 run excluded
    assert gc.point_params(near) == dict(Q=0.99, gh=0.0, rh=29.9, rho0=36.3, alpha=2.937)
    assert gc.point_params(compact) == dict(Q=0.2712, gh=0.0004, rh=2.616, rho0=91.1)
    with pytest.raises(gc.ConfigError):
        gc.select_points(gc.read_search_rows(search), 43, 0.8, 0.5)


def test_find_library_exact_then_other_host(tmp_path):
    here, there = tmp_path / 'orblib', tmp_path / 'orblib_tycho'
    here.mkdir(), there.mkdir()
    (here / LIB.format('0a6d7143', 'bbbbbbbbbb')).write_bytes(b'')
    (there / LIB.format('b99b4c93', 'cccccccccc')).write_bytes(b'')
    dirs = [str(here), str(there)]
    assert gc.find_library(LIB.format('0a6d7143', 'bbbbbbbbbb'), dirs).endswith('bbbbbbbbbb.npz')
    assert 'geomb99b4c93' in gc.find_library(LIB.format('0a6d7143', 'cccccccccc'), dirs)
    assert gc.find_library(LIB.format('0a6d7143', 'eeeeeeeeee'), dirs) is None
    assert gc.find_library('penalty>3.5', dirs) is None


def run_main(mode, search, tmp_path, *extra, gh_id=None):
    argv = [f'--search={p}' for p in search] + ['--library-dir', str(tmp_path / 'orblib'),
                                                 '--state-dir', str(tmp_path / 'state'), *extra]
    return gc.main(mode, argv, gh_id)


def test_dry_run_and_missing_library(search, tmp_path, monkeypatch, capsys):
    (tmp_path / 'orblib').mkdir()
    monkeypatch.setattr(gc, 'run', lambda *a: pytest.fail('harness must not load'))
    assert run_main('reuse', search, tmp_path, '--dry-run') == 0
    assert 'NOT FOUND' in capsys.readouterr().out
    assert run_main('reuse', search, tmp_path) == 2                # reuse refuses before loading the harness
    monkeypatch.setattr(gc, 'run', lambda args, config: 0)
    assert run_main('rebuild', search, tmp_path) == 0              # rebuild does not need the library
    with pytest.raises(SystemExit):
        run_main('rebuild', search, tmp_path, '--allow-foreign-geometry')


def fake_mod(tmp_path, numorbits=10):
    key = function('orblib_key', ORBLIB_DIR=str(tmp_path / 'store'))
    target = lambda n: SimpleNamespace(target=[0] * n)
    return SimpleNamespace(orblib_key=key, numOrbits=numorbits, intTime=100., incl=90.0, DOUBLE=True,
                           N_BIN=250, SER_ID=0, degree=2, ghorder=6, gridv=numpy.linspace(-25, 25, 51),
                           datasets=[target(61), target(25 * 52)])


def test_link_library_validates_and_symlinks(tmp_path, monkeypatch):
    mod = fake_mod(tmp_path)
    (tmp_path / 'store').mkdir()
    params = dict(Q=0.27, gh=0.0, rh=2.6, rho0=91.0)
    local = mod.orblib_key(**params)[0]
    foreign = tmp_path / 'orblib_tycho' / local.replace('geom0a6d7143', 'geomb99b4c93')
    foreign.parent.mkdir()
    foreign.write_bytes(b'npz')
    import orblib_storage
    seen = {}
    monkeypatch.setattr(orblib_storage, 'metadata', lambda path, deep=True: dict(seen.setdefault('meta', {})))
    monkeypatch.setattr(orblib_storage, 'compatible_metadata', lambda actual, expected: seen.update(expected=expected) or True)
    monkeypatch.setattr(gc, 'library_shapes', lambda path: dict(matrix_dens=(10, 61), matrix_kinem=(10, 1300)))
    point = dict(library_path=str(foreign), library=foreign.name)
    args = SimpleNamespace(library_dir=[str(foreign.parent)], allow_foreign_geometry=False)
    with pytest.raises(gc.ConfigError, match='GEOM_HASH'):
        gc.link_library(mod, args, point, params)
    args.allow_foreign_geometry = True
    info = gc.link_library(mod, args, point, params)
    assert info['foreign_geometry'] and os.path.realpath(tmp_path / 'store' / local) == str(foreign.resolve())
    assert seen['expected']['Q'] == 0.27 and seen['expected']['numOrbits'] == 10
    gc.link_library(mod, args, point, params)                      # idempotent for the same source
    with pytest.raises(gc.ConfigError, match='physics key'):
        gc.link_library(mod, args, point, dict(params, rho0=92.0))
    monkeypatch.setattr(gc, 'library_shapes', lambda path: dict(matrix_dens=(10, 61), matrix_kinem=(10, 1299)))
    os.remove(tmp_path / 'store' / local)
    with pytest.raises(gc.ConfigError, match='shapes'):
        gc.link_library(mod, args, point, params)


def test_orbit_guard_blocks_or_records():
    calls = []
    fake = SimpleNamespace(orbit=lambda **kw: calls.append(kw) or ['dens', 'kinem'], Target='T')
    blocked = gc.OrbitGuard(fake, allow=False)
    assert blocked.Target == 'T'
    with pytest.raises(RuntimeError, match='blocked'):
        blocked.orbit(ic='ic')
    assert not calls
    recorder = gc.OrbitGuard(fake, allow=True)
    assert recorder.orbit(ic='ic', time=1) == ['dens', 'kinem'] and recorder.ic == 'ic'


# --------------------------------------------------------------------------
# Rebuild: integration times, family filter, gh_id=1 companion
# --------------------------------------------------------------------------
def test_int_times_family_and_companion_plan(search, tmp_path, capsys):
    assert gc.parse_int_times('100,300,1000') == [100.0, 300.0, 1000.0]
    for bad in ('', '100,100', '-5', '0', 'x', '20000'):
        with pytest.raises(argparse.ArgumentTypeError):
            gc.parse_int_times(bad)
    (tmp_path / 'orblib').mkdir()
    assert run_main('rebuild', search, tmp_path, '--family', 'nearsph', '--int-times', '100,300',
                    '--with-gh1', '--dry-run') == 0
    out = capsys.readouterr().out
    assert 'integrations: 4' in out and "['gh2', 'gh1']" in out and 'compact' not in out
    args = gc.parse_args(['--state-dir', str(tmp_path)], 'rebuild')
    assert (args.int_times, args.family, args.with_t_model) == ([100.0], 'both', False)
    config = gc.plan(dict_args(args, search=search))
    assert set(config['points']) == {'nearsph', 'compact'} and config['models'] == ['gh2']
    with pytest.raises(SystemExit):
        gc.parse_args(['--int-times', '300'], 'reuse')            # reuse never integrates
    assert run_main('rebuild', search, tmp_path, '--int-times', '100,300,600,1000', '--with-t-model',
                    '--dry-run', gh_id=4) == 0
    out = capsys.readouterr().out
    assert 'integrations: 16' in out and "['gh4', 'gh3']" in out


def dict_args(args, **extra):
    for key, value in extra.items():
        setattr(args, key, value)
    return args


def history_block(path, server, int_time):
    path.write_text(f'# Server: {server}\n90 1 0 30 36 0.5 2.0 2026-11-13 12:00:00\n'
                    f'# orbitlib times (s): sample_s=1.0 orbit_s=2.0 total_s=3.0 '
                    f'(numOrbits=10 trajsize_stored=0 intTime={int_time!r} omp_threads=8)\n# End of history\n')


def test_evaluate_passes_int_time_and_checks_the_record(tmp_path, monkeypatch):
    history, seen = tmp_path / 'h.txt', {}

    def objective(*args, intTime=100.0, **kwargs):
        seen['intTime'] = intTime
        return intTime

    def fake_run(mod, name, params, files, seed, rng, ic_seed=None):
        seen['ic_seed'] = ic_seed
        history_block(history, mod.hostname_proc, float(mod.halo_IC_lib_weights_pca_fixed()))
        return dict(penalty=2.0, upsilon=0.5, reused=False, orbit_s=2.0)

    monkeypatch.setattr(gc.rsm, 'run_protocol', fake_run)
    mod = SimpleNamespace(halo_IC_lib_weights_pca_fixed=objective, hostname_proc='host_gh2')
    args = SimpleNamespace(subsample_seed=1)
    result = gc.evaluate(mod, {}, str(history), args, ic_seed=42, int_time=300)
    assert (seen['intTime'], seen['ic_seed'], result['int_time']) == (300.0, 42, 300.0)
    assert mod.halo_IC_lib_weights_pca_fixed is objective          # restored
    assert 'int_time' not in gc.evaluate(mod, {}, str(history), args)
    mod.halo_IC_lib_weights_pca_fixed = lambda *a, **kw: 100.0     # ignores the requested time
    with pytest.raises(gc.ConfigError, match='intTime'):
        gc.evaluate(mod, {}, str(history), args, int_time=300)


def test_harness_objective_takes_and_records_int_time():
    node = next(n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name == 'halo_IC_lib_weights_pca_fixed')
    assert 'intTime' in [a.arg for a in node.args.args]
    source = ast.unparse(node)
    assert 'pot_orbit.Tcirc(ic) * intTime' in source and 'intTime={intTime}' in source
