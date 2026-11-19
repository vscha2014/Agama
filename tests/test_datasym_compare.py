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
