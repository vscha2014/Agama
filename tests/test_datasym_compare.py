"""run_datasym_compare.py: variant table, shared integration hub and agama proxy (no AGAMA)."""
import argparse
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'py'))
spec = importlib.util.spec_from_file_location('run_datasym_compare', ROOT / 'py/run_datasym_compare.py')
dc = importlib.util.module_from_spec(spec)
sys.modules['run_datasym_compare'] = dc
spec.loader.exec_module(dc)


def test_variants_and_parsing(tmp_path):
    assert dc.DEFAULT_VARIANTS == ('L0t', 'L0a', 'L1t', 'L1a', 'Pt', 'Pa', 'Bt', 'Ba')
    assert dc.VARIANTS['L0t'] == (3, ()) and dc.VARIANTS['L0a'] == (4, ())
    assert dc.VARIANTS['L1a'] == (4, ('--target-gamma', 'zero'))
    assert dc.VARIANTS['Ba'] == (0, ('--data-sym', 'bi', '--model-sym', 'a'))
    assert dc.parse_variants('Bt,Ba') == ['Bt', 'Ba']
    for bad in ('', 'Bt,Bt', 'X'):
        with pytest.raises(argparse.ArgumentTypeError):
            dc.parse_variants(bad)
    args = dc.parse_args(['--state-dir', str(tmp_path)])
    assert args.variants == list(dc.DEFAULT_VARIANTS) and args.int_times == [100.0] and args.num_orbits is None
    assert args.save_orblib is False and dc.parse_args(['--save-orblib']).save_orblib is True


def test_library_path_uses_the_variant_key(tmp_path):
    calls = []

    def orblib_key(*values, **shape):
        calls.append((values, shape))
        return 'lib.npz', str(tmp_path / 'lib.npz')
    mod = SimpleNamespace(orblib_key=orblib_key)
    params = dict(Q=0.3, gh=0.1, rh=2.0, rho0=90.0, alpha=2.5)
    assert dc.library_path(mod, params) is None
    (tmp_path / 'lib.npz').write_bytes(b'x')
    assert dc.library_path(mod, params) == str(tmp_path / 'lib.npz')
    assert calls[0] == ((0.3, 0.1, 2.0, 90.0), {'alpha': 2.5})


def test_geometry_tokens():
    bi = ('--data-sym', 'bi', '--model-sym', 'a')
    assert dc.variant_config('Ba') == (0, bi)
    assert dc.variant_config('Ba-A12-q') == (0, bi + ('--n-apertures', '12', '--rings', 'quantile'))
    assert dc.variant_config('Ba-Rnone') == (0, bi + ('--r-max', 'none'))
    assert dc.variant_config('Pt-R2.5-A50')[1][-4:] == ('--r-max', '2.5', '--n-apertures', '50')
    for bad in ('L0t-A12', 'Ba-A1', 'Ba-A12-A25', 'Ba-x', 'Ba-R0', 'Ba-R', 'Bq-A12'):
        with pytest.raises(ValueError):
            dc.variant_config(bad)
    assert dc.parse_variants('Ba,Ba-A12-q,Ba-A25-q,Ba-A50-q') == ['Ba', 'Ba-A12-q', 'Ba-A25-q', 'Ba-A50-q']
    for bad in ('Ba-A12-q,Ba-q-A12', 'Ba,L0t-q'):
        with pytest.raises(argparse.ArgumentTypeError):
            dc.parse_variants(bad)


class Target:
    def __init__(self, label):
        self.label = label

    def __str__(self):
        return self.label

    def __len__(self):
        return 5


def fake_modules():
    dens = {n: Target('DensitySphHarm') for n in ('A', 'B')}
    return {n: SimpleNamespace(datasets=[SimpleNamespace(target=dens[n]), SimpleNamespace(target=Target(f'kin{n}'))])
            for n in ('A', 'B')}


def test_shared_integration_runs_once_and_serves_each_variant():
    mods, calls = fake_modules(), []

    def orbit(targets, ic, time, **kw):
        calls.append([str(t) for t in targets])
        return [f'M_{t}' for t in targets]

    hub = dc.SharedOrbits(SimpleNamespace(orbit=orbit), mods)
    ic, times = numpy.ones((3, 6)), numpy.ones(3)
    proxies = {n: dc.AgamaProxy(SimpleNamespace(orbit=orbit, setRandomSeed=lambda s: s), hub, n) for n in mods}
    for name in ('A', 'B'):
        out = proxies[name].orbit(targets=[mods[name].datasets[0].target, mods[name].datasets[1].target],
                                  ic=ic.copy(), time=times.copy(), Omega=0.0)
        assert out == ['M_DensitySphHarm', f'M_kin{name}']
    assert calls == [['DensitySphHarm', 'kinA', 'kinB']]
    assert proxies['A'].setRandomSeed(7) == 7 and hub.stats['first'] == 'A'
    with pytest.raises(dc.ConfigError, match='ICs'):
        proxies['B'].orbit(targets=[mods['B'].datasets[0].target, mods['B'].datasets[1].target],
                           ic=ic * 2, time=times, Omega=0.0)
    with pytest.raises(dc.ConfigError, match='unexpected targets'):
        proxies['B'].orbit(targets=[mods['B'].datasets[0].target, mods['A'].datasets[1].target], ic=ic, time=times)
    hub.clear()
    mods['B'].datasets[0].target = Target('other')
    with pytest.raises(dc.ConfigError, match='density target'):
        proxies['A'].orbit(targets=[mods['A'].datasets[0].target, mods['A'].datasets[1].target], ic=ic, time=times)


def test_points_report_freezes_parameters_seed_and_ic_reference(tmp_path):
    import json
    lib = tmp_path / 'lib.npz'
    lib.write_bytes(b'')
    params = dict(compact=dict(Q=0.27, gh=0.0004, rh=2.6, rho0=91.1),
                  nearsph=dict(Q=0.99, gh=1.7e-5, rh=29.9, rho0=36.3, alpha=2.94))
    report = dict(status='ok', incl=90.0, points={
        f: dict(params=p, seed=42, reference_penalty=1.5, source='search.tsv:id1',
                runs={'T200': dict(results={'Ba-A25-q': dict(library=str(lib))})}) for f, p in params.items()})
    path = tmp_path / 'report_dscmp.json'
    path.write_text(json.dumps(report))
    args = dc.parse_args(['--points-report', str(path), '--variants', 'Ba-A12-q,Ba-A25-q,Ba-A50-q,Pa-A25-q',
                          '--int-times', '200', '--dry-run'])
    config = dc.plan(args)
    assert config['rows'] == 0 and set(config['points']) == {'compact', 'nearsph'}
    near = config['points']['nearsph']
    assert dc.gc.point_params(near) == params['nearsph'] and near['seed'] == 42 and near['library_path'] == str(lib)
    assert dc.gc.point_params(config['points']['compact']) == params['compact']
    assert 'nearsph' in dc.format_plan(args, config)
    only = dc.plan(dc.parse_args(['--points-report', str(path), '--family', 'compact']))
    assert set(only['points']) == {'compact'}
    with pytest.raises(dc.gc.ConfigError, match='incl'):
        dc.plan(dc.parse_args(['--points-report', str(path), '--incl', '70']))


# --------------------------------------------------------------------------
# IC-seed scan (--ic-seeds, --explicit-alpha, --control-report, --summarize-seeds)
# --------------------------------------------------------------------------
PAIR_PARAMS = dict(compact=dict(Q=0.27, gh=0.0004, rh=2.6, rho0=91.1),
                   nearsph=dict(Q=0.99, gh=1.7e-5, rh=29.9, rho0=36.3, alpha=2.94))


def fake_penalty(params, seed):
    return 20.0 + 0.01 * seed + (5.0 if params['Q'] > 0.5 else 0.0), 0.5 + 1e-3 * seed


def write_points_report(tmp_path):
    import json
    lib = tmp_path / 'lib.npz'
    lib.write_bytes(b'')
    report = dict(status='ok', incl=90.0, points={
        f: dict(params=p, seed=42, reference_penalty=1.5, source='search.tsv:id1',
                runs={'T200': dict(results={'Ba-A25-q': dict(library=str(lib))})}) for f, p in PAIR_PARAMS.items()})
    path = tmp_path / 'report_dscmp.json'
    path.write_text(json.dumps(report))
    return path


def write_control(tmp_path, shift=None):
    import json
    points = {}
    for family, params in PAIR_PARAMS.items():
        penalty, upsilon = fake_penalty(params, 42)
        if family == shift:
            penalty += 1e-9
        points[family] = dict(params=params, fits=dict(mixture=dict(penalty=penalty, upsilon=upsilon),
                                                       none=dict(penalty=0.0, upsilon=0.0)))
    path = tmp_path / f'report_pair_{shift}.json'
    path.write_text(json.dumps(dict(status='ok', incl=90, variant='Ba-A25-q', int_time=200, ic_seed=42,
                                    points=points)))
    return path


def seed_args(tmp_path, seeds='42,1,2', control=None, extra=()):
    argv = ['--points-report', str(write_points_report(tmp_path)), '--variants', 'Ba-A25-q', '--int-times', '200',
            '--velocity-errors', 'mixture', '--ic-seeds', seeds, '--explicit-alpha',
            '--state-dir', str(tmp_path / 'state'), '--orblib-dir', str(tmp_path / 'orblib'), *extra]
    if control is not None:
        argv += ['--control-report', str(control)]
    return dc.parse_args(argv)


def test_ic_seed_options_and_explicit_alpha(tmp_path):
    args = seed_args(tmp_path, seeds='42,1-3')
    assert args.ic_seeds == [42, 1, 2, 3] and args.explicit_alpha
    for bad in (['--ic-seeds', '1-3'],
                ['--points-report', 'x.json', '--ic-seeds', '1-3', '--save-orblib'],
                ['--points-report', 'x.json', '--ic-seeds', '0'],
                ['--points-report', 'x.json', '--control-report', 'c.json']):
        with pytest.raises(SystemExit):
            dc.parse_args(bad)
    config = dc.plan(args)
    assert dc.gc.point_params(config['points']['compact']) == dict(PAIR_PARAMS['compact'], alpha=2.0)
    assert dc.gc.point_params(config['points']['nearsph']) == PAIR_PARAMS['nearsph']
    text = dc.format_plan(args, config)
    assert 'integrations: 8 ' in text and 'IC seeds (4' in text and 'alpha=2.0 ' in text
    # without --explicit-alpha the compact point keeps the implicit module alpha
    plain = dc.plan(dc.parse_args(['--points-report', str(write_points_report(tmp_path))]))
    assert 'alpha' not in dc.gc.point_params(plain['points']['compact'])


def test_control_report_is_checked_against_the_points(tmp_path):
    config = dc.plan(seed_args(tmp_path, control=write_control(tmp_path)))
    assert config['control']['points']['compact'] == dict(zip(('penalty', 'upsilon'),
                                                              fake_penalty(PAIR_PARAMS['compact'], 42)))
    with pytest.raises(dc.gc.ConfigError, match='ic_seed'):
        dc.plan(seed_args(tmp_path, seeds='1,2', control=write_control(tmp_path)))
    with pytest.raises(dc.gc.ConfigError, match='explicitly'):
        args = seed_args(tmp_path, control=write_control(tmp_path))
        args.velocity_errors = None
        dc.plan(args)


def install_fakes(monkeypatch, fail=()):
    calls = dict(evaluate=[], compare=[], mark=[])

    def make(name):
        dens, kin = Target('DensitySphHarm'), Target(f'kin{name}')
        agama = SimpleNamespace(orbit=lambda targets, ic, time, **kw: [f'M_{t}' for t in targets])
        return SimpleNamespace(datasets=[SimpleNamespace(target=dens), SimpleNamespace(target=kin)], incl=90.0,
                               numOrbits=2, intTime=100.0, ORBLIB_DIR='x', agama=agama, alphah=2.0,
                               hostname_proc=f'host_{name}')

    def evaluate(mod, params, history, args, ic_seed=None, int_time=None):
        family = 'nearsph' if params['Q'] > 0.5 else 'compact'
        calls['evaluate'].append((family, ic_seed, int_time, params.get('alpha')))
        mod.agama.orbit(targets=[mod.datasets[0].target, mod.datasets[1].target],
                        ic=numpy.full((2, 6), float(ic_seed)), time=numpy.ones(2))
        if (family, ic_seed) in fail:
            raise RuntimeError('boom')
        penalty, upsilon = fake_penalty(params, ic_seed)
        return dict(penalty=penalty, upsilon=upsilon, wall_s=1.0)

    monkeypatch.setattr(dc, 'load_variants', lambda args: {n: make(n) for n in args.variants})
    monkeypatch.setattr(dc, 'variant_summary', lambda mod: dict(
        data_sym='bi', model_sym='a', target_gamma='zero', velocity_errors='mixture', n_bin=109, apertures=25,
        images=4, kinem_constraints=150, mean_sigma_kms=11.0, mean_err_v_kms=2.0, geom_hash='g',
        history_id=mod.hostname_proc, kernel_hash='k'))
    monkeypatch.setattr(dc.rsm, 'prepare_module', lambda mod, store: None)
    monkeypatch.setattr(dc.rsm, 'mark_seed', lambda path, seed: calls['mark'].append(seed))
    monkeypatch.setattr(dc.gc, 'evaluate', evaluate)
    monkeypatch.setattr(dc.gc, 'compare_ic', lambda ic, path: calls['compare'].append(float(ic[0, 0]))
                        or dict(ic_identical=True, ic_library=path))
    monkeypatch.setitem(sys.modules, 'orblib_storage', SimpleNamespace(Store=lambda *a, **k: None))
    return calls


def load_report(args):
    import json
    return json.loads((Path(args.state_dir) / 'report_dscmp.json').read_text())


def test_seed_scan_is_seed_major_and_checks_the_control(tmp_path, monkeypatch):
    calls = install_fakes(monkeypatch)
    args = seed_args(tmp_path, control=write_control(tmp_path))
    assert dc.run(args, dc.plan(args)) == 0
    assert [c[:2] for c in calls['evaluate']] == [('compact', 42), ('nearsph', 42), ('compact', 1),
                                                  ('nearsph', 1), ('compact', 2), ('nearsph', 2)]
    assert {c[3] for c in calls['evaluate'] if c[0] == 'compact'} == {2.0}
    assert calls['compare'] == [42.0, 42.0] and calls['mark'] == [42, 42, 1, 1, 2, 2]
    report = load_report(args)
    assert report['status'] == 'ok' and report['ic_seeds'] == [42, 1, 2]
    runs = report['points']['compact']['runs']
    assert set(runs) == {'T200_s42', 'T200_s1', 'T200_s2'} and runs['T200_s42']['control'] == 'ok'
    assert runs['T200_s1']['ic'] == dict(ic_identical=None) and runs['T200_s2']['ic_seed'] == 2


def test_seed_scan_records_a_failure_and_goes_on(tmp_path, monkeypatch):
    calls = install_fakes(monkeypatch, fail={('compact', 1)})
    args = seed_args(tmp_path)
    assert dc.run(args, dc.plan(args)) == 1
    assert len(calls['evaluate']) == 6
    report = load_report(args)
    assert report['status'] == 'failed' and list(report['points']['compact']['errors']) == ['T200_s1']


def test_seed_scan_stops_on_a_control_mismatch(tmp_path, monkeypatch):
    calls = install_fakes(monkeypatch)
    args = seed_args(tmp_path, control=write_control(tmp_path, shift='nearsph'))
    assert dc.run(args, dc.plan(args)) == 1
    assert [c[:2] for c in calls['evaluate']] == [('compact', 42), ('nearsph', 42)]
    report = load_report(args)
    assert report['status'] == 'control_failed' and 'nearsph s42: penalty' in report['control_error']


def test_seed_summary_merges_reports(tmp_path, monkeypatch):
    import json
    install_fakes(monkeypatch)
    (tmp_path / 'a').mkdir()
    (tmp_path / 'b').mkdir()
    first = seed_args(tmp_path / 'a', seeds='42,1,2,3')
    assert dc.run(first, dc.plan(first)) == 0
    second = seed_args(tmp_path / 'b', seeds='3,4,5')
    assert dc.run(second, dc.plan(second)) == 0
    paths = [str(Path(a.state_dir) / 'report_dscmp.json') for a in (first, second)]
    out = tmp_path / 'summary'
    assert dc.main(['--summarize-seeds', *paths, '--state-dir', str(out)]) == 0
    summary = json.loads((out / 'report_icnoise.json').read_text())
    item = summary['points']['compact']['runs']['Ba-A25-q T200']
    assert item['seeds'] == [1, 2, 3, 4, 5] and item['penalty']['n'] == 5
    assert item['penalty']['mean'] == pytest.approx(20.03) and item['penalty']['std'] == pytest.approx(0.0158113883)
    assert item['upsilon']['rel_std'] == pytest.approx(0.0015811388 / 0.503)
    assert item['control']['seed'] == 42 and item['control']['z'] == pytest.approx(0.39 / 0.0158113883)
    pair = summary['pairs']['Ba-A25-q T200']
    assert pair['seeds'] == [1, 2, 3, 4, 5] and pair['compact_minus_nearsph']['mean'] == pytest.approx(-5.0)
    assert pair['control_difference'] == pytest.approx(-5.0)
    c = summary['completeness']
    assert c['complete'] and c['requested'] == c['obtained'] == 12 and len(c['duplicates']) == 2
    assert (out / 'report_icnoise.txt').read_text().startswith('IC-seed scatter: 2 report(s)')
    # a repeated (point, seed) with another value is an error, a missing seed is reported
    report = json.loads(Path(paths[1]).read_text())
    report['points']['compact']['runs']['T200_s3']['results']['Ba-A25-q']['penalty'] += 1.0
    Path(paths[1]).write_text(json.dumps(report))
    with pytest.raises(dc.ConfigError, match='different values'):
        dc.summarize_seeds(paths)
    del report['points']['compact']['runs']['T200_s3']
    report['ic_seeds'].append(6)
    Path(paths[1]).write_text(json.dumps(report))
    c = dc.summarize_seeds(paths[1:])['completeness']
    assert not c['complete'] and ['compact', 'Ba-A25-q', 200.0, 3] in c['missing'] and c['requested'] == 8


# --------------------------------------------------------------------------
# --points-localpca: points and seed-42 control from run_local_pca.py states
# --------------------------------------------------------------------------
LP_PARAMS = dict(compact=dict(Q=0.27, gh=0.22, rh=3.85, rho0=43.4, alpha=1.23),
                 intermq=dict(Q=0.54, gh=0.48, rh=9.85, rho0=10.0, alpha=1.155))
LP_CONTEXT = dict(exp_id='d0_nbA25_gh0_dsbiv1_msa_rq_psf0_vemix1_l24n184_ser1', geom_hash='2fa1b430',
                  evaluation_context='ctx')
LP_HARNESS = ['--data-sym', 'bi', '--model-sym', 'a', '--target-gamma', 'zero', '--n-apertures', '25',
              '--rings', 'quantile', '--velocity-errors', 'mixture', '--save-orblib']


def write_state(tmp_path, family, rid=7, shift=0.0, **changes):
    import json
    state_dir = tmp_path / f'state_{family}'
    state_dir.mkdir(exist_ok=True)
    lib = state_dir / 'lib.npz'
    lib.write_bytes(b'')
    penalty, upsilon = fake_penalty(LP_PARAMS[family], 42)
    record = dict(id=rid, status='ok', seed=42, params=LP_PARAMS[family], penalty=penalty + shift, upsilon=upsilon,
                  library=dict(dir=str(state_dir), name='lib.npz'))
    record.update(changes.pop('record', {}))
    scheme = dict(int_time=200.0, velocity_errors='mixture', harness_args=list(LP_HARNESS))
    scheme.update(changes.pop('scheme', {}))
    config = dict(incl=90.0, pot='l24', subsample_seed=20261001, scheme=scheme)
    config.update(changes.pop('config', {}))
    runs = changes.pop('runs', [dict(LP_CONTEXT)])
    state = dict(config=config, runs=runs, evaluations=[dict(id=rid - 1, status='ok'), record])
    (state_dir / 'search_state.json').write_text(json.dumps(state))
    return state_dir


def lp_args(tmp_path, specs, seeds='42,1,2', extra=()):
    argv = ['--variants', 'Ba-A25-q', '--int-times', '200', '--velocity-errors', 'mixture', '--ic-seeds', seeds,
            '--state-dir', str(tmp_path / 'scan'), '--orblib-dir', str(tmp_path / 'orblib'), *extra]
    for spec in specs:
        argv += ['--points-localpca', spec]
    return dc.parse_args(argv)


def lp_specs(tmp_path, **states):
    return [f'{f}={states.get(f) or write_state(tmp_path, f)}:7' for f in ('compact', 'intermq')]


def test_points_localpca_parsing(tmp_path):
    args = lp_args(tmp_path, ['compact=/a/b:c:122', 'intermq=/x:32'])
    assert args.points_localpca == [('compact', '/a/b:c', 122), ('intermq', '/x', 32)]
    base = ['--ic-seeds', '42,1']
    for bad in (['--points-localpca', 'c=/x:1'],                                   # no --ic-seeds
                [*base, '--points-localpca', 'c=/x'], [*base, '--points-localpca', '1c=/x:1'],
                [*base, '--points-localpca', 'c=/x:-1'], [*base, '--points-localpca', 'c=:1'],
                [*base, '--points-localpca', 'c=/x:1', '--points-localpca', 'c=/y:2'],
                [*base, '--points-localpca', 'c=/x:1', '--points-report', 'r.json'],
                [*base, '--points-localpca', 'c=/x:1', '--explicit-alpha'],
                [*base, '--points-localpca', 'c=/x:1', '--control-report', 'p.json']):
        with pytest.raises(SystemExit):
            dc.parse_args(bad)


def test_points_localpca_plan_takes_point_alpha_and_control(tmp_path):
    args = lp_args(tmp_path, lp_specs(tmp_path), extra=['--dry-run'])
    config = dc.plan(args)
    assert list(config['points']) == ['compact', 'intermq']
    inter = config['points']['intermq']
    assert dc.gc.point_params(inter) == LP_PARAMS['intermq'] and inter['seed'] == 42
    assert inter['library_path'].endswith('state_intermq/lib.npz') and inter['context'] == LP_CONTEXT
    control = config['control']
    assert control['ic_seed'] == 42 and control['variant'] == 'Ba-A25-q' and control['int_time'] == 200.0
    assert control['points']['compact'] == dict(zip(('penalty', 'upsilon'), fake_penalty(LP_PARAMS['compact'], 42)))
    text = dc.format_plan(args, config)
    assert 'integrations: 6 ' in text and 'intermq  P=' in text and 'alpha=1.155' in text and 'control: Ba-A25-q' in text


@pytest.mark.parametrize('changes, message', [
    (dict(scheme=dict(velocity_errors='none')), 'velocity errors'),
    (dict(scheme=dict(int_time=100.0)), 'intTime'),
    (dict(scheme=dict(harness_args=[*LP_HARNESS[:7], '12', *LP_HARNESS[8:]])), 'harness options'),
    (dict(scheme=dict(harness_args=LP_HARNESS[:8] + LP_HARNESS[10:])), 'harness options'),
    (dict(config=dict(incl=70.0)), 'incl'),
    (dict(config=dict(pot='l4')), 'potential'),
    (dict(config=dict(subsample_seed=1)), 'subsample seed'),
    (dict(runs=[dict(LP_CONTEXT), dict(LP_CONTEXT, evaluation_context='other')]), 'one recorded'),
    (dict(runs=[]), 'one recorded'),
    (dict(record=dict(status='failed')), 'status'),
    (dict(record=dict(seed=5)), 'not in --ic-seeds'),
    (dict(record=dict(library=dict(dir='/nonexistent', name='x.npz'))), 'library missing'),
    (dict(record=dict(params=dict(Q=0.5))), 'lacks'),
])
def test_points_localpca_refuses_a_foreign_state(tmp_path, changes, message):
    specs = lp_specs(tmp_path, intermq=write_state(tmp_path, 'intermq', **changes))
    with pytest.raises(dc.gc.ConfigError, match=message):
        dc.plan(lp_args(tmp_path, specs))


def test_points_localpca_needs_one_variant_one_time_one_seed(tmp_path):
    specs = lp_specs(tmp_path)
    # --target-gamma zero is the --data-sym default: a state without it is the same scheme
    no_gamma = write_state(tmp_path, 'intermq', scheme=dict(harness_args=LP_HARNESS[:4] + LP_HARNESS[6:]))
    assert dc.plan(lp_args(tmp_path, lp_specs(tmp_path, intermq=no_gamma)))['points']['intermq']
    for extra in (['--variants', 'Ba-A25-q,Ba-A12-q'], ['--int-times', '100,200']):
        args = lp_args(tmp_path, specs)
        args.variants, args.int_times = (['Ba-A25-q', 'Ba-A12-q'], args.int_times) if '--variants' in extra \
            else (args.variants, [100.0, 200.0])
        with pytest.raises(dc.gc.ConfigError, match='exactly one'):
            dc.plan(args)
    with pytest.raises(dc.gc.ConfigError, match='harness options'):
        dc.plan(lp_args(tmp_path, specs, extra=['--variants', 'Ba-A12-q']))
    other = write_state(tmp_path, 'intermq', record=dict(seed=1))
    with pytest.raises(dc.gc.ConfigError, match='different IC seeds'):
        dc.plan(lp_args(tmp_path, lp_specs(tmp_path, intermq=other)))
    args = lp_args(tmp_path, specs)
    args.velocity_errors = None
    with pytest.raises(dc.gc.ConfigError, match='explicitly'):
        dc.plan(args)


def install_lp_fakes(monkeypatch, context=LP_CONTEXT):
    calls = install_fakes(monkeypatch)
    load = dc.load_variants

    def load_with_identity(args):
        mods = load(args)
        for mod in mods.values():
            mod.EXP_ID, mod.GEOM_HASH, mod.EVALUATION_CONTEXT = (context[k] for k in
                                                                 ('exp_id', 'geom_hash', 'evaluation_context'))
        return mods
    monkeypatch.setattr(dc, 'load_variants', load_with_identity)
    return calls


def test_points_localpca_scan_checks_the_control_at_seed_42(tmp_path, monkeypatch):
    calls = install_lp_fakes(monkeypatch)
    args = lp_args(tmp_path, lp_specs(tmp_path))
    assert dc.run(args, dc.plan(args)) == 0
    assert [(c[1], c[3]) for c in calls['evaluate']] == [(42, 1.23), (42, 1.155), (1, 1.23), (1, 1.155),
                                                         (2, 1.23), (2, 1.155)]
    assert calls['compare'] == [42.0, 42.0]
    report = load_report(args)
    assert report['status'] == 'ok'
    assert {f: e['runs']['T200_s42']['control'] for f, e in report['points'].items()} == dict(compact='ok', intermq='ok')


def test_points_localpca_scan_stops_on_a_mismatch(tmp_path, monkeypatch):
    calls = install_lp_fakes(monkeypatch)
    args = lp_args(tmp_path, lp_specs(tmp_path, intermq=write_state(tmp_path, 'intermq', shift=1e-9)))
    assert dc.run(args, dc.plan(args)) == 1
    assert [c[1] for c in calls['evaluate']] == [42, 42]
    report = load_report(args)
    assert report['status'] == 'control_failed' and 'intermq s42: penalty' in report['control_error']


def test_points_localpca_refuses_a_module_with_another_context(tmp_path, monkeypatch):
    calls = install_lp_fakes(monkeypatch, context=dict(LP_CONTEXT, evaluation_context='new'))
    args = lp_args(tmp_path, lp_specs(tmp_path))
    with pytest.raises(dc.ConfigError, match='state context'):
        dc.run(args, dc.plan(args))
    assert calls['evaluate'] == []


def test_seed_summary_pairs_any_two_points(tmp_path, monkeypatch):
    import json
    install_lp_fakes(monkeypatch)
    args = lp_args(tmp_path, lp_specs(tmp_path), seeds='42,1,2,3')
    assert dc.run(args, dc.plan(args)) == 0
    out = tmp_path / 'summary'
    assert dc.main(['--summarize-seeds', str(Path(args.state_dir) / 'report_dscmp.json'),
                    '--state-dir', str(out)]) == 0
    summary = json.loads((out / 'report_icnoise.json').read_text())
    assert list(summary['pairs']) == ['Ba-A25-q T200 intermq-compact']
    pair = summary['pairs']['Ba-A25-q T200 intermq-compact']
    assert pair['seeds'] == [1, 2, 3] and (pair['minuend'], pair['subtrahend']) == ('intermq', 'compact')
    assert pair['intermq_minus_compact']['mean'] == pytest.approx(5.0)
    assert pair['intermq_minus_compact']['fraction_gt_zero'] == 1.0 and pair['control_difference'] == pytest.approx(5.0)
    assert 'intermq - compact Ba-A25-q T200:' in (out / 'report_icnoise.txt').read_text()
