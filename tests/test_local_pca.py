"""Mocked tests for py/run_local_pca.py (no AGAMA, torch or BoTorch)."""
import ast
import fnmatch
import importlib.util
import inspect
import json
import math
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'py/Fornax_P21_PCA_w3Sersic_orblib_exp.py'
DRIVER = ROOT / 'py/run_local_pca.py'


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


lp = load('run_local_pca', DRIVER)
BOUNDS = {k: list(v) for k, v in lp.rsm.script_bounds().items()}
BOX = dict(Q=[0.90, 1.05], gh=[0.0, 0.20], rh=[10.0, 30.0], rho0=[15.0, 60.0])
BOX_SPEC = 'Q=0.90:1.05,gh=0:0.20,rh=10:30,rho0=15:60'
CONTEXT = dict(exp_id='d1_nb250_gh0_l24n184_ser0', geom_hash='b99b4c93', evaluation_context='ctx0',
               harness_sha256='sha0')
TARGET = dict(Q=0.96, gh=0.0, rh=27.0, rho0=26.0)


def objective(Q, params):
    lo, hi = lp.box_x(BOX)
    return 1.45 + 4.0 * sum(((a - b) / (h - l)) ** 2 for a, b, l, h in zip(lp.to_x(params), lp.to_x(TARGET), lo, hi))


class Recorder:
    def __init__(self, stop_at=None, fail=False, reject=False):
        self.stop_at, self.fail, self.reject = stop_at, fail, reject
        self.calls = []

    def __call__(self, Q, params, seed, meta):
        if self.stop_at is not None and len(self.calls) == self.stop_at:
            raise lp.StopRun('test stop')
        self.calls.append(dict(meta, Q=Q, params=dict(params), seed=seed))
        if self.fail:
            return dict(status='failed', error='boom')
        if self.reject:
            return dict(status='rejected', penalty=3e7, error='cusp')
        return dict(status='ok', penalty=objective(Q, params), upsilon=0.7, wall_s=1.0, orbit_s=1.0)


def random_proposer(points, values, center, lo, hi, A, b, seed):
    rng = random.Random(seed)
    return [rng.uniform(a, c) for a, c in zip(lo, hi)]


def outside_proposer(points, values, center, lo, hi, A, b, seed):
    return [2.0, -1.0, 2.0, -1.0]


def center_proposer(points, values, center, lo, hi, A, b, seed):
    return list(center)


def fake_sobol(n, seed, d=4):
    rng = random.Random(seed)
    return [[rng.random() for _ in range(d)] for _ in range(n)]


def prior(params, penalty, status='ok', source='p'):
    return dict(params=dict(params), penalty=penalty, upsilon=0.7, status=status, source=source)


PRIORS = [prior(dict(Q=0.95, gh=0.0, rh=29.26, rho0=26.84), 1.4793, source='a:24'),
          prior(dict(Q=1.0, gh=0.0, rh=30.0, rho0=41.76), 1.5634, source='b:133'),
          prior(dict(Q=0.9, gh=0.0, rh=30.0, rho0=35.43), 1.8481, source='b:145'),
          prior(dict(Q=1.0, gh=0.16, rh=30.0, rho0=55.7), 190.18, source='b:20')]


def make_config(**override):
    config = dict(lp.DEFAULTS, incl=90.0, pot='l24', box={k: list(v) for k, v in BOX.items()}, bounds=BOUNDS,
                  budget=20, n_sobol=4, priors=[dict(p) for p in PRIORS], prior_skipped=[], prior_outside=0,
                  prior_context=dict(CONTEXT), prior_sources=[])
    config.update(override)
    return config


def search(tmp_path, config=None, evaluator=None, proposer=random_proposer, sobol=fake_sobol, **kw):
    return lp.Search(config or make_config(), str(tmp_path / 'state'), evaluator or Recorder(),
                     proposer=proposer, sobol=sobol, log=lambda *a: None, **kw)


# --------------------------------------------------------------------------
# Box, coordinates, inputs
# --------------------------------------------------------------------------
def test_box_parsing_and_validation():
    assert lp.parse_box(BOX_SPEC, BOUNDS) == BOX
    assert lp.parse_box(' rho0=15:60, rh=10:30,gh=0:0.2,Q=0.9:1.05 ', BOUNDS) == BOX
    for bad in ('', 'Q=0.9:1.05,gh=0:0.2,rh=10:30', BOX_SPEC + ',Q=0.9:1', 'Q=1.05:0.9,gh=0:0.2,rh=10:30,rho0=15:60',
                'Q=0.9:1.05,gh=0:0.2,rh=10:31,rho0=15:60', 'Q=0.9:1.05,gh=-0.1:0.2,rh=10:30,rho0=15:60',
                'Q=0.9-1.05,gh=0:0.2,rh=10:30,rho0=15:60', 'X=0:1,' + BOX_SPEC, 'Q=a:1,gh=0:0.2,rh=10:30,rho0=15:60'):
        with pytest.raises(lp.ConfigError):
            lp.parse_box(bad, BOUNDS)


def test_coordinates_round_trip_and_clip():
    params = dict(Q=0.97, gh=0.05, rh=21.0, rho0=33.0)
    back = lp.from_x(lp.to_x(params))
    assert all(math.isclose(back[k], params[k], rel_tol=1e-12) for k in lp.NAMES)
    assert lp.in_box(params, BOX) and not lp.in_box(dict(params, rh=30.5), BOX)
    assert lp.clip_to_box(dict(params, rh=31.0, gh=-0.1), BOX) == dict(params, rh=30.0, gh=0.0)


def test_adaptive_cutoff_matches_the_harness():
    tree = ast.parse(SCRIPT.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'adaptive_penalty_cutoff')
    namespace = dict(numpy=numpy)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(SCRIPT), 'exec'), namespace)
    rng = random.Random(3)
    for n in (3, 10, 11, 30, 57):
        penalties = [rng.uniform(0.3, 4.0) for _ in range(n)]
        assert lp.adaptive_cutoff(penalties, 0.3, 10, 0.6) == namespace['adaptive_penalty_cutoff'](
            numpy.array(penalties), 0.3, 10, 0.6)


def _records(n=30, seed=1):
    rng = random.Random(seed)
    records = []
    for _ in range(n):
        params = dict(Q=rng.uniform(0.9, 1.05), gh=rng.choice([0.0, rng.uniform(0, 0.2)]),
                      rh=10 ** rng.uniform(1, math.log10(30)), rho0=10 ** rng.uniform(math.log10(15), math.log10(60)))
        records.append(dict(params=params, status='ok', penalty=objective(params['Q'], params)))
    return records


def test_basis_is_full_rank_and_maps_the_box_to_the_unit_cube():
    basis = lp.fit_basis(_records(), make_config(), 0)
    C = numpy.array(basis['components'])
    assert C.shape == (4, 4) and numpy.allclose(C @ C.T, numpy.eye(4))
    assert math.isclose(sum(basis['explained']), 1.0) and basis['n_good'] == 10
    for record in _records(10, seed=7):
        u = lp.to_u(record['params'], basis)
        assert all(-1e-12 <= v <= 1 + 1e-12 for v in u)
        back = lp.from_x(lp.x_from_u(u, basis))
        assert all(math.isclose(back[k], record['params'][k], rel_tol=1e-9, abs_tol=1e-12) for k in lp.NAMES)


def test_box_constraints_in_pca_coordinates_are_the_physical_box():
    basis = lp.fit_basis(_records(), make_config(), 0)
    A, b = lp.box_constraints(basis, BOX)
    assert len(A) == 8
    rng = numpy.random.default_rng(5)
    inside = outside = 0
    for u in rng.random((4000, 4)):
        params = lp.from_x(lp.x_from_u(u, basis))
        margin = min(min((params[k] - BOX[k][0]), (BOX[k][1] - params[k])) / (BOX[k][1] - BOX[k][0]) for k in lp.NAMES)
        if abs(margin) < 1e-6:
            continue
        assert lp.feasible(u, A, b, [0] * 4, [1] * 4) == (margin > 0)
        inside, outside = inside + (margin > 0), outside + (margin < 0)
    assert inside > 50 and outside > 50


def test_std_floor_and_identity_basis_without_points():
    records = [dict(r, params=dict(r['params'], gh=0.0, rh=30.0)) for r in _records()]
    basis = lp.fit_basis(records, make_config(), 0)
    assert math.isclose(basis['std'][1], 0.05 * 0.2) and math.isclose(basis['std'][2], 0.05 * math.log10(3))
    empty = lp.fit_basis([], make_config(), 0)
    assert numpy.allclose(empty['components'], numpy.eye(4)) and empty['cutoff'] is None
    assert numpy.allclose(lp.to_u(dict(Q=0.9, gh=0.0, rh=10.0, rho0=15.0), empty), 0)


def write_state(path, records, config=None, runs=None):
    cfg = dict(opt_seed=42, pot='l24', incl=90.0, bounds=BOUNDS)
    cfg.update(config or {})
    path.mkdir(parents=True, exist_ok=True)
    (path / 'profile_state.json').write_text(json.dumps(dict(
        config=cfg, runs=[dict(CONTEXT)] if runs is None else runs, evaluations=records)))
    return path


def qrecord(i, Q, params, penalty, status='ok', kind='bo', source='qprofile', error=None):
    return dict(id=i, Q=Q, params=params, penalty=penalty, status=status, kind=kind, source=source,
                upsilon=0.7, error=error)


def test_prior_states_keep_seed_42_points_inside_the_box(tmp_path):
    good = dict(gh=0.0, rh=29.26, rho0=26.84)
    records = [qrecord(0, 0.95, good, 1.4793),
               qrecord(1, 0.28, dict(gh=0.0, rh=2.5, rho0=100.0), 1.6),
               qrecord(2, 1.0, dict(gh=0.0, rh=30.0, rho0=41.76), 1.56),
               qrecord(3, 0.95, dict(gh=0.1, rh=20.0, rho0=30.0), None, status='failed', error='boom'),
               qrecord(4, 0.95, dict(gh=0.2, rh=12.0, rho0=59.0), None, status='failed',
                       error='ProtocolError: exp: evaluation failed (penalty=3e7)'),
               qrecord(5, 1.0, dict(gh=0.0, rh=25.0, rho0=33.0), 1.75, kind='prior', source='q29'),
               qrecord(6, 1.05, dict(gh=0.0, rh=30.0, rho0=40.0), 3.0, status='rejected')]
    one = write_state(tmp_path / 'one', records)
    two = write_state(tmp_path / 'two', [qrecord(0, 0.95, good, 1.4793)])
    priors, skipped, outside, context, sources = lp.read_prior_states([str(one), str(two / 'profile_state.json')],
                                                                      BOX, BOUNDS, 90.0)
    assert [p['source'] for p in priors] == ['one:0', 'one:2', 'one:4']
    assert priors[2]['status'] == 'rejected' and priors[2]['penalty'] == 3e7
    assert priors[1]['params'] == dict(Q=1.0, gh=0.0, rh=30.0, rho0=41.76)
    assert outside == 1 and context == CONTEXT and [s['name'] for s in sources] == ['one', 'two']
    assert skipped == ['one:3 (failed)', 'one:6 (rejected)', 'two:0 (duplicate)']


@pytest.mark.parametrize('config, runs, message', [
    (dict(opt_seed=7), None, 'opt_seed=7'),
    (dict(pot='l4'), None, 'pot=l4'),
    (dict(incl=60.0), None, 'incl=60.0'),
    (dict(bounds=dict(BOUNDS, rh=[0.5, 7.0])), None, 'bounds differ'),
    (None, [], 'evaluation context'),
    (None, [dict(CONTEXT), dict(CONTEXT, harness_sha256='other')], 'evaluation context'),
    (None, [dict(CONTEXT, geom_hash=None)], 'evaluation context'),
])
def test_incompatible_prior_states_are_refused(tmp_path, config, runs, message):
    path = write_state(tmp_path / 's', [], config=config, runs=runs)
    with pytest.raises(lp.ConfigError, match=message):
        lp.read_prior_states([str(path)], BOX, BOUNDS, 90.0)


def test_prior_states_must_share_one_context_and_match_the_live_module(tmp_path):
    one = write_state(tmp_path / 'one', [])
    two = write_state(tmp_path / 'two', [], runs=[dict(CONTEXT, evaluation_context='ctx1')])
    with pytest.raises(lp.ConfigError, match='differs from the other'):
        lp.read_prior_states([str(one), str(two)], BOX, BOUNDS, 90.0)
    config = make_config()
    lp.check_prior_context(config, dict(CONTEXT))
    lp.check_prior_context(make_config(prior_context=None), dict(harness_sha256='x'))
    with pytest.raises(lp.ConfigError, match='harness_sha256'):
        lp.check_prior_context(config, dict(harness_sha256='changed'))


# --------------------------------------------------------------------------
# Search schedule
# --------------------------------------------------------------------------
def test_sobol_then_turbo_with_seed_42_inside_the_box(tmp_path):
    recorder = Recorder()
    run = search(tmp_path, evaluator=recorder)
    run.open(resume=False)
    run.run()
    evaluations = run.state['evaluations']
    assert [r['kind'] for r in evaluations[:4]] == ['prior'] * 4
    new = run.new_records()
    assert len(new) == 20 == len(recorder.calls) and run.state['status'] == 'done'
    assert [r['kind'] for r in new] == ['sobol'] * 4 + ['bo'] * 16
    assert {r['proposal'] for r in new if r['kind'] == 'bo'} == {'acquisition', 'projected'}
    assert {c['seed'] for c in recorder.calls} == {42}
    assert all(lp.in_box(c['params'], BOX, tol=0) and c['Q'] == c['params']['Q'] for c in recorder.calls)
    assert [b['at'] for b in run.state['bases']] == [4, 10, 16]
    assert {r['basis'] for r in new if r['kind'] == 'bo'} == {0, 1, 2}
    assert min(r['penalty'] for r in new) < 1.4793 + 0.5
    table = (tmp_path / 'state' / lp.TABLE_NAME).read_text().splitlines()
    assert table[0].split('\t') == list(lp.TABLE_COLUMNS) and len(table) == 25


def test_infeasible_proposals_are_replaced_by_feasible_points(tmp_path):
    recorder = Recorder()
    run = search(tmp_path, config=make_config(budget=10, n_sobol=0), evaluator=recorder, proposer=outside_proposer)
    run.open(resume=False)
    run.run()
    assert len(recorder.calls) == 10 and all(lp.in_box(c['params'], BOX, tol=0) for c in recorder.calls)


def test_proposal_failure_falls_back_to_a_feasible_point(tmp_path):
    recorder = Recorder()
    run = search(tmp_path, config=make_config(budget=5, n_sobol=0), evaluator=recorder,
                 proposer=lambda *a: None)
    run.open(resume=False)
    run.run()
    assert len(recorder.calls) == 5 and all(lp.in_box(c['params'], BOX, tol=0) for c in recorder.calls)
    assert lp.summarize(run.state)['proposals'] == dict(acquisition=0, projected=0, fallback=5)


def feasible_proposer(points, values, center, lo, hi, A, b, seed):
    return lp.feasible_point(center, A, b, lo, hi, seed, center)


def test_self_test_requires_a_feasible_acquisition_point():
    ok, params = lp.self_test(BOX, proposer=feasible_proposer)
    assert ok and lp.in_box(params, BOX, tol=0)
    assert lp.self_test(BOX, proposer=lambda *a: None) == (False, None)
    assert not lp.self_test(BOX, proposer=outside_proposer)[0]


def test_trust_region_rules_and_restart(tmp_path):
    run = search(tmp_path)
    run.open(resume=False)
    tr = run.state['tr']
    for _ in range(3):
        run.update_tr(True)
    assert math.isclose(tr['length'], 1.2)
    run.update_tr(True), run.update_tr(True), run.update_tr(True)
    assert math.isclose(tr['length'], 1.6)
    for _ in range(4):
        run.update_tr(False)
    assert math.isclose(tr['length'], 0.8)
    for _ in range(4 * 7):
        run.update_tr(False)
    assert math.isclose(tr['length'], 0.6) and tr['restarts'] == 1


def test_duplicate_proposals_cost_no_evaluation_and_stop_a_stalled_search(tmp_path):
    recorder = Recorder()
    run = search(tmp_path, config=make_config(budget=10, n_sobol=2, max_dup_run=5), evaluator=recorder,
                 proposer=center_proposer)
    run.open(resume=False)
    run.run()
    assert len(recorder.calls) == 2 and run.state['status'] == 'stalled'
    assert run.state['duplicates'] == 5 and run.state['tr']['fail'] == 1


def test_resume_after_stop_reproduces_the_uninterrupted_run(tmp_path):
    full = search(tmp_path / 'a')
    full.open(resume=False)
    full.run()
    reference = [(r['kind'], r['params']) for r in full.state['evaluations']]
    first = search(tmp_path / 'b', evaluator=Recorder(stop_at=9))
    first.open(resume=False)
    with pytest.raises(lp.StopRun):
        first.run()
    second = search(tmp_path / 'b')
    second.open(resume=True, run_info=dict(suffix='r2'))
    second.run()
    assert [(r['kind'], r['params']) for r in second.state['evaluations']] == reference
    assert second.state['runs'][-1]['suffix'] == 'r2'


def test_state_guards_and_budget_extension(tmp_path):
    with pytest.raises(lp.ConfigError):
        search(tmp_path).open(resume=True)
    run = search(tmp_path, config=make_config(budget=6))
    run.open(resume=False)
    run.run()
    with pytest.raises(lp.ConfigError, match='exists'):
        search(tmp_path, config=make_config(budget=6)).open(resume=False)
    with pytest.raises(lp.ConfigError, match='box'):
        search(tmp_path, config=make_config(budget=6, box=dict(BOX, Q=[0.9, 1.1]))).open(resume=True)
    with pytest.raises(lp.ConfigError, match='only grow'):
        search(tmp_path, config=make_config(budget=5)).open(resume=True)
    more = search(tmp_path, config=make_config(budget=9))
    more.open(resume=True)
    more.run()
    assert len(more.new_records()) == 9 and more.state['config']['budget'] == 9


def test_failures_abort_but_rejected_points_do_not(tmp_path):
    run = search(tmp_path / 'f', evaluator=Recorder(fail=True), max_failures=3)
    run.open(resume=False)
    with pytest.raises(lp.RunFailed):
        run.run()
    assert len(run.new_records()) == 3
    rejected = search(tmp_path / 'r', config=make_config(budget=8, n_sobol=2), evaluator=Recorder(reject=True),
                      max_failures=3)
    rejected.open(resume=False)
    rejected.run()
    assert [r['status'] for r in rejected.new_records()] == ['rejected'] * 8
    assert rejected.best()['source'] == 'a:24'


def test_without_any_successful_point_the_trust_region_has_no_centre(tmp_path):
    run = search(tmp_path, config=make_config(priors=[], n_sobol=1), evaluator=Recorder(reject=True))
    run.open(resume=False)
    with pytest.raises(lp.RunFailed, match='centre'):
        run.run()


def test_summary_reports_best_edges_and_improvement(tmp_path):
    run = search(tmp_path, config=make_config(budget=8, n_sobol=2))
    run.open(resume=False)
    run.run()
    summary = lp.summarize(run.state)
    assert summary['n_new'] == 8 and summary['n_priors'] == 4 and summary['best_prior']['source'] == 'a:24'
    assert summary['best_prior']['box_edges'] == ['gh=lo'] and summary['best_prior']['bounds_edges'] == ['gh=lo']
    assert math.isclose(summary['improvement'], 1.4793 - summary['best_new']['penalty'])
    assert summary['near_best']['0.5']['n'] >= 1 and [b['at'] for b in summary['bases']] == [2]
    edge = lp._point(run.state['evaluations'][1], run.cfg)
    assert edge['box_edges'] == ['gh=lo', 'rh=hi'] and edge['bounds_edges'] == ['gh=lo', 'rh=hi']
    assert 'Local PCA search: status=done' in lp.format_summary(summary)


# --------------------------------------------------------------------------
# CLI, history names, harness contract
# --------------------------------------------------------------------------
def test_dry_run_and_summarize_need_only_the_standard_library(tmp_path):
    state = write_state(tmp_path / 'qprofile_x', [qrecord(0, 0.95, dict(gh=0.0, rh=29.26, rho0=26.84), 1.4793)],
                        runs=[dict(CONTEXT, harness_sha256=lp.rqp.sha256_file(str(SCRIPT)))])
    env = dict(os.environ, PYTHONPATH='')
    python = '/usr/bin/python3' if Path('/usr/bin/python3').exists() else sys.executable
    result = subprocess.run([python, '-S', str(DRIVER), '--dry-run', '--box', BOX_SPEC, '--prior-states', str(state)],
                            capture_output=True, text=True, env=env)
    assert result.returncode == 0, result.stderr
    assert 'priors in the box: 1 (rejected 0)' in result.stdout and 'best prior: P=1.4793' in result.stdout
    assert 'evaluations: 60 (8 Sobol + 52 TuRBO)' in result.stdout
    other = write_state(tmp_path / 'qprofile_y', [], runs=[dict(CONTEXT)])
    bad = subprocess.run([python, '-S', str(DRIVER), '--dry-run', '--box', BOX_SPEC, '--prior-states', str(other)],
                         capture_output=True, text=True, env=env)
    assert bad.returncode == 2 and 'harness_sha256' in bad.stderr
    for args in (['--box', 'Q=0.9:1.05'], ['--box', BOX_SPEC, '--budget', '0'], ['--box', BOX_SPEC, '--n-sobol', '61']):
        bad = subprocess.run([python, '-S', str(DRIVER), '--dry-run', *args], capture_output=True, text=True, env=env)
        assert bad.returncode == 2, bad.stdout
    missing = subprocess.run([python, '-S', str(DRIVER), '--dry-run'], capture_output=True, text=True, env=env)
    assert missing.returncode == 2 and '--box is required' in missing.stderr

    run = search(tmp_path, config=make_config(budget=6, n_sobol=2))
    run.open(resume=False)
    run.run()
    result = subprocess.run([python, '-S', str(DRIVER), '--summarize', str(tmp_path / 'state')],
                            capture_output=True, text=True, env=env)
    assert result.returncode == 0, result.stderr
    report = json.loads((tmp_path / 'state' / (lp.REPORT_NAME + '.json')).read_text())
    assert report['n_new'] == 6 and report['opt_seed'] == 42


def test_history_names_are_not_read_by_any_pool_glob():
    names = ['localpca_tycho_d1_nb250_gh0_l24n184_ser0_localpca20261103_120000.txt',
             'localpca_alpha_tycho_d1_nb250_gh0_l24n184_ser0_localpca20261108_120000.txt',
             lp.STATE_NAME, lp.TABLE_NAME, lp.REPORT_NAME + '.json']
    tags = ['d1_nb250_gh0_l24n184_ser0', 'Q1d1_nb250_gh0_ser0', 'd1_nb250_gh0_ser0', 'Q1d1_nb250_gh0_l24n184_ser0']
    patterns = ([f'out_*_{t}{s}.txt' for t in tags for s in ('_*', '')]
                + [f'out_tycho_{t}{s}.txt' for t in tags for s in ('', '_p*')]
                + ['4UpsBoTorch_PCA_Sersic*.txt', '4UpsBoTorch_PCA_PA46.8_Sersic_*.txt', 'qprofile_*'])
    assert not [(n, p) for n in names for p in patterns if fnmatch.fnmatch(n, p)]


def test_the_evaluator_is_shared_with_the_q_profile():
    assert inspect.signature(lp.rqp.build_evaluator).parameters['prefix'].default == 'qprofile'
    assert lp.PREFIX == 'localpca' and lp.DEFAULTS['opt_seed'] == 42
    assert lp.DEFAULTS['subsample_seed'] == lp.rqp.DEFAULTS['subsample_seed']


INITIAL_TEXT = '0.91 0 20 30\n0.93 0 20 30\n0.98 0 20 30\n1.02 0 20 30\n'
COMPACT_BOX_SPEC = 'Q=0.22:0.30,gh=0:0.20,rh=1.5:5,rho0=50:120'
COMPACT_INITIAL_TEXT = '0.23 0 3 80\n0.24 0 3 80\n0.25 0 3 80\n0.28 0 3 80\n'


def initial_config(tmp_path, text=INITIAL_TEXT, box=BOX_SPEC, extra=()):
    path = tmp_path / 'initial.txt'
    path.write_text(text)
    args = lp.parse_args(['--dry-run', '--box', box, '--initial-points', str(path), '--n-sobol', '4', *extra])
    return lp.build_config(args, BOUNDS)


def test_initial_points_are_coordinates_not_observations(tmp_path):
    config = initial_config(tmp_path, '# Q gh rh rho0\n\n' + INITIAL_TEXT.replace('20 30', '20 30 # new point'))
    assert config['initial_points'] == [dict(Q=q, gh=0.0, rh=20.0, rho0=30.0) for q in (0.91, 0.93, 0.98, 1.02)]
    source = config['initial_source']
    assert source['file'] == str(tmp_path / 'initial.txt') and source['name'] == 'initial.txt'
    assert source['sha256'] == lp.rqp.sha256_file(source['file'])
    assert config['priors'] == []
    text = lp.format_dry_run(config)
    assert '4 initial + 4 Sobol + 52 TuRBO' in text
    assert 'Q=0.91 gh=0 rh=20 rho0=30' in text


@pytest.mark.parametrize('text,extra,message', [
    ('', (), 'no points'),
    ('# only a comment\n', (), 'no points'),
    ('0.91 0 20\n', (), 'four'),
    ('0.91 0 20 30 1.5\n', (), 'four'),
    ('Q gh rh rho0\n', (), 'numeric'),
    ('nan 0 20 30\n', (), 'finite'),
    ('0.91 inf 20 30\n', (), 'finite'),
    ('0.91 0 -inf 30\n', (), 'finite'),
    ('0.8 0 20 30\n', (), 'box'),
    ('0.91 -0.01 20 30\n', (), 'bounds_original'),
    ('0.91 0 0 30\n', (), 'bounds_original'),
    ('0.91 0 20 121\n', (), 'bounds_original'),
    ('0.91 0 20 30\n0.910 0.0 20 30\n', (), 'duplicate'),
    (INITIAL_TEXT, ('--budget', '7'), 'initial'),
])
def test_initial_points_invalid_inputs_are_refused(tmp_path, text, extra, message):
    with pytest.raises(lp.ConfigError, match=message):
        initial_config(tmp_path, text, extra=extra)


def test_initial_points_refuse_unreadable_files_and_prior_duplicates(tmp_path):
    args = lp.parse_args(['--dry-run', '--box', BOX_SPEC, '--initial-points', str(tmp_path / 'missing')])
    with pytest.raises(lp.ConfigError, match='unreadable'):
        lp.build_config(args, BOUNDS)
    state = write_state(tmp_path / 'qprofile', [qrecord(0, 0.91, dict(gh=0, rh=20, rho0=30), 2.0)])
    with pytest.raises(lp.ConfigError, match='prior'):
        initial_config(tmp_path, extra=('--prior-states', str(state)))


@pytest.mark.parametrize('box,text', [(BOX_SPEC, INITIAL_TEXT), (COMPACT_BOX_SPEC, COMPACT_INITIAL_TEXT)])
def test_initial_points_then_sobol_then_52_turbo_evaluations(tmp_path, box, text):
    config = initial_config(tmp_path, text, box=box)
    params = dict(config['initial_points'][-1], Q=config['box']['Q'][1])
    config['priors'] = [prior(params, 1.4)]
    recorder = Recorder()
    run = search(tmp_path, config=config, evaluator=recorder)
    run.open(resume=False)
    run.run()
    new = run.new_records()
    assert len(recorder.calls) == 60 and run.state['status'] == 'done'
    assert [r['kind'] for r in new] == ['initial'] * 4 + ['sobol'] * 4 + ['bo'] * 52
    assert [r['params'] for r in new[:4]] == config['initial_points']
    assert [r['initial_index'] for r in new[:4]] == [0, 1, 2, 3]
    assert all(c['seed'] == 42 and lp.in_box(c['params'], config['box'], tol=0) for c in recorder.calls)
    assert run.state['evaluations'][0]['kind'] == 'prior'
    assert all(r in run.gp_records() for r in new[:4])
    summary = lp.summarize(run.state)
    assert summary['evaluation_kinds'] == dict(initial=4, sobol=4, bo=52)
    assert summary['n_new'] == 60 and summary['n_priors'] == 1
    assert 'initial=4 sobol=4 bo=52' in lp.format_summary(summary)
    assert run.state['bases'][0]['at'] == 8


@pytest.mark.parametrize('stop_at', [2, 6, 10])
def test_initial_points_resume_matches_uninterrupted_run(tmp_path, stop_at):
    config = initial_config(tmp_path, extra=('--budget', '12'))
    full = search(tmp_path / 'full', config=config)
    full.open(resume=False)
    full.run()
    interrupted = search(tmp_path / 'resumed', config=config, evaluator=Recorder(stop_at=stop_at))
    interrupted.open(resume=False)
    with pytest.raises(lp.StopRun):
        interrupted.run()
    recorder = Recorder()
    resumed = search(tmp_path / 'resumed', config=config, evaluator=recorder)
    resumed.open(resume=True)
    resumed.run()
    assert len(recorder.calls) == 12 - stop_at
    assert [(r['kind'], r['params']) for r in resumed.new_records()] == [
        (r['kind'], r['params']) for r in full.new_records()]


@pytest.mark.parametrize('status', ['failed', 'rejected'])
def test_completed_unsuccessful_initial_points_are_not_retried(tmp_path, status):
    config = initial_config(tmp_path, extra=('--budget', '4', '--n-sobol', '0'))
    first = search(tmp_path, config=config,
                   evaluator=Recorder(stop_at=2, fail=status == 'failed', reject=status == 'rejected'))
    first.open(resume=False)
    with pytest.raises(lp.StopRun):
        first.run()
    recorder = Recorder()
    resumed = search(tmp_path, config=config, evaluator=recorder)
    resumed.open(resume=True)
    resumed.run()
    assert [r['status'] for r in resumed.new_records()] == [status, status, 'ok', 'ok']
    assert [c['params'] for c in recorder.calls] == config['initial_points'][2:]


def test_initial_points_identity_and_budget_extension(tmp_path):
    config = initial_config(tmp_path, extra=('--budget', '8'))
    run = search(tmp_path, config=config)
    run.open(resume=False)
    run.run()
    for text in (''.join(reversed(INITIAL_TEXT.splitlines(keepends=True))),
                 INITIAL_TEXT.replace('0.91', '0.92'), INITIAL_TEXT + '# changed\n'):
        changed = initial_config(tmp_path, text, extra=('--budget', '10'))
        with pytest.raises(lp.ConfigError, match='initial'):
            search(tmp_path, config=changed).open(resume=True)
    no_initial = dict(config, initial_points=[], initial_source=None)
    with pytest.raises(lp.ConfigError, match='initial'):
        search(tmp_path, config=no_initial).open(resume=True)
    config = initial_config(tmp_path, extra=('--budget', '10'))
    resumed = search(tmp_path, config=config)
    resumed.open(resume=True)
    resumed.run()
    assert [r['kind'] for r in resumed.new_records()] == ['initial'] * 4 + ['sobol'] * 4 + ['bo'] * 2


def test_old_states_without_initial_fields_can_resume(tmp_path):
    old_config = make_config(budget=6)
    old = search(tmp_path, config=old_config)
    old.open(resume=False)
    old.run()
    raw = json.loads(Path(old.path).read_text())
    assert 'initial_points' not in raw['config'] and 'initial_source' not in raw['config']
    assert lp.identity(old_config) == lp.identity(dict(old_config, initial_points=[], initial_source=None))
    new_config = dict(old_config, budget=8, initial_points=[], initial_source=None)
    resumed = search(tmp_path, config=new_config)
    resumed.open(resume=True)
    resumed.run()
    assert len(resumed.new_records()) == 8
    assert all(r['kind'] != 'initial' for r in resumed.new_records())


def test_initial_points_dry_run_needs_only_stdlib(tmp_path):
    config = initial_config(tmp_path)
    result = subprocess.run([sys.executable, '-S', str(DRIVER), '--dry-run', '--box', BOX_SPEC,
                             '--initial-points', config['initial_source']['file'], '--n-sobol', '4'],
                            capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=''))
    assert result.returncode == 0, result.stderr
    assert '4 initial + 4 Sobol + 52 TuRBO' in result.stdout


# --------------------------------------------------------------------------
# Fixed parameters (lo == hi in --box), e.g. gh=1
# --------------------------------------------------------------------------
GH1_BOX_SPEC = 'Q=0.05:1.3,gh=1:1,rh=0.5:30,rho0=10:120'
GH1_BOX = dict(Q=[0.05, 1.3], gh=[1.0, 1.0], rh=[0.5, 30.0], rho0=[10.0, 120.0])
GH1_INITIAL_TEXT = '0.08 1 2 36\n0.27 1 5 20\n0.27 1 2 36\n0.27 1 10 10\n0.6 1 3 20\n0.98 1 3 20\n'
GH1_TARGET = dict(Q=0.3, gh=1.0, rh=4.0, rho0=20.0)


def gh1_objective(Q, params):
    lo, hi = lp.box_x(GH1_BOX)
    return 5.0 + 4.0 * sum(((a - b) / (h - l)) ** 2 for a, b, l, h in zip(lp.to_x(params), lp.to_x(GH1_TARGET), lo, hi)
                           if h > l)


class GH1Recorder(Recorder):
    def __call__(self, Q, params, seed, meta):
        result = super().__call__(Q, params, seed, meta)
        return dict(result, penalty=gh1_objective(Q, params)) if result['status'] == 'ok' else result


def _gh1_records(n=30, seed=2):
    rng = random.Random(seed)
    records = []
    for _ in range(n):
        params = dict(Q=rng.uniform(0.05, 1.3), gh=1.0, rh=10 ** rng.uniform(math.log10(0.5), math.log10(30)),
                      rho0=10 ** rng.uniform(1, math.log10(120)))
        records.append(dict(params=params, status='ok', penalty=gh1_objective(params['Q'], params)))
    return records


def test_box_with_a_fixed_parameter():
    assert lp.parse_box(GH1_BOX_SPEC, BOUNDS) == GH1_BOX
    assert lp.free_names(GH1_BOX) == ('Q', 'rh', 'rho0') and lp.free_names(BOX) == lp.NAMES
    for bad in ('Q=0.3:0.3,gh=1:1,rh=4:4,rho0=10:120', 'Q=0.3:0.3,gh=1:1,rh=4:4,rho0=20:20',
                'Q=0.05:1.3,gh=1:0.9,rh=0.5:30,rho0=10:120', 'Q=0.05:1.3,gh=1.7:1.7,rh=0.5:30,rho0=10:120'):
        with pytest.raises(lp.ConfigError):
            lp.parse_box(bad, BOUNDS)
    params = dict(Q=0.3, gh=1.0, rh=4.0, rho0=20.0)
    assert lp.in_box(params, GH1_BOX, tol=0) and not lp.in_box(dict(params, gh=0.99), GH1_BOX)
    assert lp._edges(params, GH1_BOX) == [] and lp._edges(dict(params, Q=0.05), GH1_BOX) == ['Q=lo']
    assert math.isclose(lp.box_distance(params, dict(params, Q=0.3 + 1.25), GH1_BOX), 1.0)


def test_fixed_parameter_basis_round_trip_and_constraints():
    basis = lp.fit_basis(_gh1_records(), make_config(box=GH1_BOX), 0)
    C = numpy.array(basis['components'])
    assert C.shape == (3, 3) and numpy.allclose(C @ C.T, numpy.eye(3)) and len(basis['explained']) == 3
    assert basis['free'] == [0, 2, 3]
    for record in _gh1_records(10, seed=8):
        u = lp.to_u(record['params'], basis)
        assert len(u) == 3 and all(-1e-12 <= v <= 1 + 1e-12 for v in u)
        back = lp.from_x(lp.x_from_u(u, basis))
        assert back['gh'] == 1.0
        assert all(math.isclose(back[k], record['params'][k], rel_tol=1e-9) for k in lp.NAMES)
    A, b = lp.box_constraints(basis, GH1_BOX)
    assert len(A) == 6 and all(len(row) == 3 for row in A)
    rng = numpy.random.default_rng(6)
    inside = outside = 0
    for u in rng.random((3000, 3)):
        params = lp.from_x(lp.x_from_u(u, basis))
        lo, hi = lp.box_x(GH1_BOX)
        x = lp.to_x(params)
        margin = min(min(x[i] - lo[i], hi[i] - x[i]) / (hi[i] - lo[i]) for i in (0, 2, 3))
        if abs(margin) < 1e-6:
            continue
        assert lp.feasible(u, A, b, [0] * 3, [1] * 3) == (margin > 0)
        inside, outside = inside + (margin > 0), outside + (margin < 0)
    assert inside > 50 and outside > 50
    empty = lp.fit_basis([], make_config(box=GH1_BOX), 0)
    assert numpy.allclose(empty['components'], numpy.eye(3))
    assert lp.from_x(lp.x_from_u([0.5] * 3, empty))['gh'] == 1.0


def test_stored_four_dimensional_bases_without_free_indices_still_work():
    basis = lp.fit_basis(_records(), make_config(), 0)
    assert basis['free'] == [0, 1, 2, 3]
    old = {k: v for k, v in basis.items() if k not in ('free', 'x_fixed')}
    params = _records(1, seed=9)[0]['params']
    assert lp.to_u(params, old) == lp.to_u(params, basis)
    assert lp.x_from_u([0.3] * 4, old) == lp.x_from_u([0.3] * 4, basis)
    assert lp.box_constraints(old, BOX) == lp.box_constraints(basis, BOX)


def gh1_config(tmp_path, budget=20, n_sobol=6, text=GH1_INITIAL_TEXT):
    return initial_config(tmp_path, text, box=GH1_BOX_SPEC, extra=('--budget', str(budget), '--n-sobol', str(n_sobol)))


def test_fixed_gh_search_keeps_gh_exactly_one(tmp_path):
    config = gh1_config(tmp_path)
    assert config['priors'] == [] and [p['gh'] for p in config['initial_points']] == [1.0] * 6
    recorder = GH1Recorder()
    run = search(tmp_path, config=config, evaluator=recorder)
    run.open(resume=False)
    run.run()
    new = run.new_records()
    assert len(recorder.calls) == 20 and run.state['status'] == 'done'
    assert [r['kind'] for r in new] == ['initial'] * 6 + ['sobol'] * 6 + ['bo'] * 8
    assert all(c['params']['gh'] == 1.0 and lp.in_box(c['params'], GH1_BOX, tol=0) for c in recorder.calls)
    assert len({tuple(c['params'].values()) for c in recorder.calls}) == 20
    assert all(numpy.array(b['components']).shape == (3, 3) for b in run.state['bases'])
    summary = lp.summarize(run.state)
    assert summary['fixed'] == dict(gh=1.0)
    assert all(not e.startswith('gh=') for e in summary['best']['box_edges'])
    assert 'fixed gh=1' in lp.format_summary(summary)
    text = lp.format_dry_run(config)
    assert 'PCA: 3 components of (Q, log10 rh, log10 rho0), fixed gh=1' in text
    assert '6 initial + 6 Sobol + 8 TuRBO' in text


def test_fixed_gh_resume_reproduces_the_uninterrupted_run(tmp_path):
    config = gh1_config(tmp_path, budget=16)
    full = search(tmp_path / 'full', config=config, evaluator=GH1Recorder())
    full.open(resume=False)
    full.run()
    first = search(tmp_path / 'b', config=config, evaluator=GH1Recorder(stop_at=13))
    first.open(resume=False)
    with pytest.raises(lp.StopRun):
        first.run()
    second = search(tmp_path / 'b', config=config, evaluator=GH1Recorder())
    second.open(resume=True)
    second.run()
    assert [(r['kind'], r['params']) for r in second.new_records()] == [
        (r['kind'], r['params']) for r in full.new_records()]


def test_fixed_gh_initial_points_must_lie_on_the_fixed_value(tmp_path):
    with pytest.raises(lp.ConfigError, match='box'):
        gh1_config(tmp_path, text='0.3 0.99 4 20\n')


def test_fixed_gh_self_test_and_proposals_are_three_dimensional():
    seen = []

    def proposer(points, values, center, lo, hi, A, b, seed):
        seen.append((len(points[0]), len(center), len(lo), len(A[0])))
        return feasible_proposer(points, values, center, lo, hi, A, b, seed)

    ok, params = lp.self_test(GH1_BOX, proposer=proposer)
    assert ok and params['gh'] == 1.0 and lp.in_box(params, GH1_BOX, tol=0)
    assert seen == [(3, 3, 3, 3)]


def test_fixed_gh_dry_run_needs_only_stdlib(tmp_path):
    path = tmp_path / 'gh1.txt'
    path.write_text(GH1_INITIAL_TEXT)
    result = subprocess.run([sys.executable, '-S', str(DRIVER), '--dry-run', '--box', GH1_BOX_SPEC,
                             '--initial-points', str(path), '--n-sobol', '6', '--budget', '40'],
                            capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=''))
    assert result.returncode == 0, result.stderr
    assert 'gh 1..1' in result.stdout and 'fixed gh=1' in result.stdout
    assert '6 initial + 6 Sobol + 28 TuRBO' in result.stdout


# --------------------------------------------------------------------------
# Free alpha (--fit-alpha): five physical parameters, PCA 5 -> 4
# --------------------------------------------------------------------------
ALPHA_BOX_SPEC = BOX_SPEC + ',alpha=0.5:3'
ALPHA_BOX = dict(BOX, alpha=[0.5, 3.0])
ALPHA_TARGET = dict(TARGET, gh=0.02, alpha=1.2)
ALPHA_INITIAL_TEXT = '0.96 0 27 26 2\n0.96 0 27 26 0.5\n0.96 0 27 26 1\n0.96 0 27 26 3\n'
ALPHA_OPTIONS = dict(lp.ALPHA_DEFAULTS, fit_alpha=True, pca_components=4)


def alpha_config(tmp_path, text=ALPHA_INITIAL_TEXT, box=ALPHA_BOX_SPEC, extra=('--budget', '80', '--n-sobol', '16')):
    path = tmp_path / 'alpha_initial.txt'
    path.write_text(text)
    args = lp.parse_args(['--dry-run', '--fit-alpha', '--box', box, '--initial-points', str(path), *extra])
    return lp.build_config(args, BOUNDS)


def alpha_objective(params):
    lo, hi = lp.box_x(ALPHA_BOX)
    return 1.2 + 4.0 * sum(((a - b) / (h - l)) ** 2
                           for a, b, l, h in zip(lp.to_x(params), lp.to_x(ALPHA_TARGET), lo, hi))


class AlphaRecorder(Recorder):
    def __call__(self, Q, params, seed, meta):
        if self.stop_at is not None and len(self.calls) == self.stop_at:
            raise lp.StopRun('test stop')
        assert set(params) == set(lp.NAMES) | {'alpha'}
        self.calls.append(dict(meta, Q=Q, params=dict(params), seed=seed))
        return dict(status='ok', penalty=alpha_objective(params), upsilon=0.7, wall_s=1.0, orbit_s=1.0)


def _alpha_records(n=30, seed=2, alpha=None):
    rng = random.Random(seed)
    records = []
    for i, r in enumerate(_records(n, seed)):
        params = dict(r['params'], alpha=rng.uniform(0.5, 3.0) if alpha is None else alpha)
        records.append(dict(id=i, params=params, status='ok', penalty=alpha_objective(params)))
    return records


def test_alpha_bounds_match_the_harness_and_hayashis_range():
    tree = ast.parse(SCRIPT.read_text())
    harness = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                   and any(getattr(t, 'id', None) == 'ALPHA_FIT_BOUNDS' for t in n.targets))
    assert lp.ALPHA_BOUNDS == harness == (0.5, 3.0)
    assert 'alpha' not in BOUNDS                      # bounds_original stays four-parameter


def test_fit_alpha_box_options_and_refusals(tmp_path):
    config = alpha_config(tmp_path)
    assert config['box'] == ALPHA_BOX and config['bounds']['alpha'] == [0.5, 3.0]
    assert config['fit_alpha'] and config['pca_components'] == 4 and config['priors'] == []
    bounds = lp.search_bounds(BOUNDS, True)
    for bad in (BOX_SPEC, BOX_SPEC + ',alpha=0.4:3', BOX_SPEC + ',alpha=0.5:3.1', BOX_SPEC + ',alpha=0:3',
                BOX_SPEC + ',alpha=1:1', BOX_SPEC + ',alpha=nan:3'):
        with pytest.raises(lp.ConfigError):
            lp.parse_box(bad, bounds)
    with pytest.raises(lp.ConfigError):
        lp.parse_box(ALPHA_BOX_SPEC, BOUNDS)          # alpha only with --fit-alpha
    for argv, message in ((['--fit-alpha', '--pca-components', '3'], 'must be 4'),
                          (['--pca-components', '4'], 'needs --fit-alpha'),
                          (['--fit-alpha', '--prior-states', str(tmp_path)], 'not imported')):
        box = ALPHA_BOX_SPEC if '--fit-alpha' in argv else BOX_SPEC
        with pytest.raises(lp.ConfigError, match=message):
            lp.build_config(lp.parse_args(['--dry-run', '--box', box, *argv]), BOUNDS)
    assert 'fit_alpha' not in lp.build_config(lp.parse_args(['--dry-run', '--box', BOX_SPEC]), BOUNDS)


@pytest.mark.parametrize('text, message', [
    ('0.96 0 27 26\n', 'five coordinates: Q gh rh rho0 alpha'),
    ('0.96 0 27 26 3.5\n', 'alpha range'),
    ('0.96 0 27 26 0.4\n', 'alpha range'),
    ('0.96 0 27 26 nan\n', 'finite'),
    ('0.96 0 27 26 2\n0.96 0 27 26 2.0\n', 'duplicate'),
])
def test_fit_alpha_initial_points_have_five_columns(tmp_path, text, message):
    config = alpha_config(tmp_path)
    assert [p['alpha'] for p in config['initial_points']] == [2.0, 0.5, 1.0, 3.0]
    assert config['initial_points'][0] == dict(Q=0.96, gh=0.0, rh=27.0, rho0=26.0, alpha=2.0)
    with pytest.raises(lp.ConfigError, match=message):
        alpha_config(tmp_path, text=text)


def test_reduced_basis_keeps_four_of_five_components_and_contains_the_best_point():
    records = _alpha_records()
    config = dict(lp.DEFAULTS, box=ALPHA_BOX, **ALPHA_OPTIONS)
    basis = lp.fit_basis(records, config, 0)
    C, D = numpy.array(basis['components']), numpy.array(basis['dropped'])
    assert C.shape == (4, 5) and D.shape == (1, 5) and len(basis['zlo']) == 4
    assert numpy.allclose(numpy.vstack([C, D]) @ numpy.vstack([C, D]).T, numpy.eye(5))
    assert len(basis['explained']) == 5 and math.isclose(sum(basis['explained']), 1.0)
    assert math.isclose(basis['dropped_explained'], basis['explained'][4])
    assert basis['n_components'] == 4 and basis['alpha_loading'] > 0.05
    best = min(records, key=lambda r: r['penalty'])
    assert basis['anchor_id'] == best['id']
    back = lp.from_x(lp.x_from_u(lp.to_u(best['params'], basis), basis))
    assert all(math.isclose(back[k], best['params'][k], rel_tol=1e-9, abs_tol=1e-12) for k in ALPHA_BOX)
    A, b = lp.box_constraints(basis, ALPHA_BOX)
    assert len(A) == 10 and {len(row) for row in A} == {4}
    mean, std, center = (numpy.array(basis[k]) for k in ('mean', 'std', 'center'))
    rng = numpy.random.default_rng(3)
    inside = outside = 0
    for u in rng.random((4000, 4)):
        x = numpy.array(lp.x_from_u(u, basis))
        assert numpy.allclose(D @ ((x - mean) / std - center), basis['anchor'])     # on the pinned plane
        params = lp.from_x(x)
        margin = min(min(params[k] - lo, hi - params[k]) / (hi - lo) for k, (lo, hi) in ALPHA_BOX.items())
        if abs(margin) < 1e-6:
            continue
        assert lp.feasible(u, A, b, [0] * 4, [1] * 4) == (margin > 0)
        inside, outside = inside + (margin > 0), outside + (margin < 0)
    assert inside > 20 and outside > 20


def test_reduced_basis_stops_when_alpha_would_be_frozen_or_the_basis_is_degenerate():
    config = dict(lp.DEFAULTS, box=ALPHA_BOX, **ALPHA_OPTIONS)
    with pytest.raises(lp.RunFailed, match='alpha loading'):
        lp.fit_basis(_alpha_records(alpha=2.0), config, 0)       # alpha=2 history: alpha only in the dropped PC
    with pytest.raises(lp.RunFailed, match='degenerate'):
        lp.fit_basis(_alpha_records(3), config, 0)
    with pytest.raises(lp.RunFailed, match='fewer than two'):
        lp.fit_basis(_alpha_records(1), config, 0)
    legacy = lp.fit_basis(_records(), make_config(), 0)            # four-parameter search unchanged
    assert 'dropped' not in legacy and numpy.array(legacy['components']).shape == (4, 4)


def test_fit_alpha_runs_4_initial_16_sobol_60_turbo_in_four_pca_coordinates(tmp_path):
    seen = []

    def proposer(points, values, center, lo, hi, A, b, seed):
        seen.append((len(points[0]), len(center), len(lo), len(A), len(A[0])))
        return random_proposer(points, values, center, lo, hi, A, b, seed)

    recorder = AlphaRecorder()
    run = search(tmp_path, config=alpha_config(tmp_path), evaluator=recorder, proposer=proposer)
    run.open(resume=False)
    run.run()
    new = run.new_records()
    assert len(new) == 80 == len(recorder.calls) and run.state['status'] == 'done'
    assert [r['kind'] for r in new] == ['initial'] * 4 + ['sobol'] * 16 + ['bo'] * 60
    assert [c['params']['alpha'] for c in recorder.calls[:4]] == [2.0, 0.5, 1.0, 3.0]
    assert {c['seed'] for c in recorder.calls} == {42} and {r['source'] for r in new} == {'localpca_alpha'}
    assert all(lp.in_box(c['params'], ALPHA_BOX, tol=0) for c in recorder.calls)
    assert set(seen) == {(4, 4, 4, 10, 4)} and len(seen) == 60
    assert [b['at'] for b in run.state['bases']][:2] == [20, 26]
    assert all(numpy.array(b['components']).shape == (4, 5) for b in run.state['bases'])
    bo_alpha = [r['params']['alpha'] for r in new if r['kind'] == 'bo']
    assert max(bo_alpha) - min(bo_alpha) > 0.1                   # alpha really varies in the 4D search
    best = run.best()
    assert best['penalty'] < min(r['penalty'] for r in new[:20])
    header = (tmp_path / 'state' / lp.TABLE_NAME).read_text().splitlines()[0].split('\t')
    assert header[header.index('rho0') + 1] == 'alpha'
    summary = lp.summarize(json.loads((tmp_path / 'state' / lp.STATE_NAME).read_text()))
    assert summary['alpha_explored']['n'] == 80 and summary['alpha_explored']['min'] == 0.5
    assert summary['pca'] == '4 of 5 components' and 'alpha_loading' in summary['bases'][0]
    text = lp.format_summary(summary)
    assert 'free alpha (4 of 5 components)' in text and 'alpha loading' in text and 'alpha=' in text


def test_fit_alpha_resume_reproduces_the_run_and_refuses_other_schemas(tmp_path):
    config = alpha_config(tmp_path, extra=('--budget', '30', '--n-sobol', '8'))
    full = search(tmp_path / 'full', config=config, evaluator=AlphaRecorder())
    full.open(resume=False)
    full.run()
    first = search(tmp_path / 'b', config=config, evaluator=AlphaRecorder(stop_at=19))
    first.open(resume=False)
    with pytest.raises(lp.StopRun):
        first.run()
    second = search(tmp_path / 'b', config=config, evaluator=AlphaRecorder())
    second.open(resume=True)
    second.run()
    assert [(r['kind'], r['params']) for r in second.new_records()] == [
        (r['kind'], r['params']) for r in full.new_records()]
    legacy = search(tmp_path / 'legacy', config=make_config(budget=2, n_sobol=2))
    legacy.open(resume=False)
    legacy.run()
    with pytest.raises(lp.ConfigError, match='configuration differs'):
        search(tmp_path / 'legacy', config=config, evaluator=AlphaRecorder()).open(resume=True)
    with pytest.raises(lp.ConfigError, match='configuration differs'):
        search(tmp_path / 'full', config=make_config(budget=40)).open(resume=True)


def test_fit_alpha_with_fixed_q_searches_the_four_free_parameters_in_a_full_pca(tmp_path):
    spec = 'Q=0.96:0.96,gh=0:0.20,rh=10:30,rho0=15:60,alpha=0.5:3'
    box = lp.parse_box(spec, lp.search_bounds(BOUNDS, True))
    assert lp.fixed_params(box) == {'Q': 0.96} and lp.free_names(box) == ('gh', 'rh', 'rho0', 'alpha')
    with pytest.raises(lp.ConfigError, match='alpha must be free'):
        lp.parse_box(BOX_SPEC + ',alpha=2:2', lp.search_bounds(BOUNDS, True))
    seen = []

    def proposer(points, values, center, lo, hi, A, b, seed):
        seen.append((len(points[0]), len(center), len(A), len(A[0])))
        return random_proposer(points, values, center, lo, hi, A, b, seed)

    config = alpha_config(tmp_path, text='0.96 0 27 26 2\n0.96 0.1 20 30 1\n', box=spec,
                          extra=('--budget', '30', '--n-sobol', '8'))
    recorder = AlphaRecorder()
    run = search(tmp_path, config=config, evaluator=recorder, proposer=proposer)
    run.open(resume=False)
    run.run()
    assert [r['kind'] for r in run.new_records()] == ['initial'] * 2 + ['sobol'] * 8 + ['bo'] * 20
    assert {c['params']['Q'] for c in recorder.calls} == {0.96}
    bo_alpha = [c['params']['alpha'] for c in recorder.calls[10:]]
    assert max(bo_alpha) - min(bo_alpha) > 0.1
    assert set(seen) == {(4, 4, 8, 4)}
    assert all(numpy.array(b['components']).shape == (4, 4) and 'dropped' not in b for b in run.state['bases'])
    summary = lp.summarize(json.loads((tmp_path / 'state' / lp.STATE_NAME).read_text()))
    assert summary['pca'] == '4 of 4 components' and summary['fixed'] == {'Q': 0.96}
    assert 'planes' not in summary['note']
    assert 'full PCA of the free parameters' in lp.format_dry_run(config)


def test_fit_alpha_self_test_and_dry_run(tmp_path):
    seen = []

    def proposer(points, values, center, lo, hi, A, b, seed):
        seen.append((len(points[0]), len(center), len(lo), len(A[0])))
        return feasible_proposer(points, values, center, lo, hi, A, b, seed)

    ok, params = lp.self_test(ALPHA_BOX, proposer=proposer, options=ALPHA_OPTIONS)
    assert ok and set(params) == set(ALPHA_BOX) and lp.in_box(params, ALPHA_BOX, tol=0)
    assert seen == [(4, 4, 4, 4)]
    path = tmp_path / 'alpha.txt'
    path.write_text(ALPHA_INITIAL_TEXT)
    env = dict(os.environ, PYTHONPATH='')
    argv = [sys.executable, '-S', str(DRIVER), '--dry-run', '--fit-alpha', '--box', ALPHA_BOX_SPEC,
            '--initial-points', str(path), '--n-sobol', '16', '--budget', '80']
    result = subprocess.run(argv, capture_output=True, text=True, env=env)
    assert result.returncode == 0, result.stderr
    assert 'PCA: 4 components of (Q, gh, log10 rh, log10 rho0, alpha)' in result.stdout
    assert 'free alpha in [0.5, 3]' in result.stdout and '4 initial + 16 Sobol + 60 TuRBO' in result.stdout
    assert 'initial 1: Q=0.96 gh=0 rh=27 rho0=26 alpha=0.5' in result.stdout
    for extra in (['--prior-states', str(tmp_path)], ['--pca-components', '5']):
        bad = subprocess.run(argv + extra, capture_output=True, text=True, env=env)
        assert bad.returncode == 2, bad.stdout


# --------------------------------------------------------------------------
# New data scheme (--data-sym ... --int-time --save-all-libraries --weight-temp --control-report)
# --------------------------------------------------------------------------
SCHEME_ARGS = ('--data-sym', 'bi', '--model-sym', 'a', '--target-gamma', 'zero', '--n-apertures', '25',
               '--rings', 'quantile', '--velocity-errors', 'mixture', '--int-time', '200', '--save-all-libraries')
CONTROL_P, CONTROL_UPS = 25.123456789012345, 0.5612345678901234


def control_report(tmp_path, **override):
    report = dict(ic_seed=42, subsample_seed=20261001, int_time=200, geom_hash='abcd1234',
                  points=dict(compact=dict(params=dict(Q=0.96, gh=0.0, rh=27.0, rho0=26.0),
                                           fits=dict(mixture=dict(penalty=CONTROL_P, upsilon=CONTROL_UPS),
                                                     none=dict(penalty=22.5, upsilon=0.6)),
                                           library=str(tmp_path / 'reference.npz'))))
    report.update(override)
    path = tmp_path / 'report_pair.json'
    path.write_text(json.dumps(report))
    return path


def scheme_config(tmp_path, extra=(), text=ALPHA_INITIAL_TEXT, control=True):
    more = list(SCHEME_ARGS) + (['--control-report', str(control_report(tmp_path)), '--control-point', 'compact']
                                if control else []) + list(extra)
    return alpha_config(tmp_path, text=text, extra=('--budget', '30', '--n-sobol', '8', *more))


def test_scheme_options_are_stored_and_absent_by_default(tmp_path):
    config = scheme_config(tmp_path, extra=('--weight-temp', '0.3'))
    scheme = config['scheme']
    assert scheme['harness_args'] == ['--data-sym', 'bi', '--model-sym', 'a', '--target-gamma', 'zero',
                                      '--n-apertures', '25', '--rings', 'quantile', '--velocity-errors', 'mixture',
                                      '--save-orblib']
    assert scheme['int_time'] == 200.0 and scheme['save_all'] and scheme['velocity_errors'] == 'mixture'
    assert config['weight_temp'] == 0.3
    assert config['control']['penalty'] == CONTROL_P and config['control']['mode'] == 'mixture'
    assert config['control']['geom_hash'] == 'abcd1234' and config['control']['point'] == 'compact'
    plain = alpha_config(tmp_path)
    assert not {'scheme', 'control'} & set(plain) and plain['weight_temp'] == lp.DEFAULTS['weight_temp']
    implicit = alpha_config(tmp_path, extra=('--data-sym', 'bi', '--model-sym', 'a'))['scheme']
    assert implicit['velocity_errors'] == 'mixture' and implicit['int_time'] == 100.0 and not implicit['save_all']


@pytest.mark.parametrize('extra, message', [
    (('--data-sym', 'bi'), 'needs --model-sym'),
    (('--rings', 'quantile'), 'need --data-sym'),
    (('--velocity-errors', 'mixture'), 'mixture needs'),
    (('--int-time', '-1'), 'positive'),
    (('--save-all-libraries', '--shared-orblib', 'x'), '--shared-orblib'),
    (('--data-sym', 'bi', '--model-sym', 'a', '--shared-orblib', 'x'), '--shared-orblib'),
    (('--weight-temp', '0'), 'positive'),
    (('--control-point', 'compact'), 'needs --control-report'),
])
def test_scheme_refusals(tmp_path, extra, message):
    with pytest.raises(lp.ConfigError, match=message):
        alpha_config(tmp_path, extra=extra)


@pytest.mark.parametrize('change, message', [
    (dict(int_time=100), 'int_time'), (dict(ic_seed=7), 'ic_seed'), (dict(subsample_seed=1), 'subsample_seed'),
    (dict(points={}), 'no .mixture. fit'), ('params', 'differs from the control parameters'),
])
def test_control_report_must_match_the_first_initial_point(tmp_path, change, message):
    if change == 'params':
        text = ALPHA_INITIAL_TEXT.replace('0.96 0 27 26 2\n', '0.96 0 27 26.5 2\n', 1)
        control_report(tmp_path)
        with pytest.raises(lp.ConfigError, match=message):
            scheme_config(tmp_path, text=text)
        return
    path = control_report(tmp_path, **change)
    args = lp.parse_args(['--dry-run', '--fit-alpha', '--box', ALPHA_BOX_SPEC, *SCHEME_ARGS,
                          '--control-report', str(path), '--control-point', 'compact'])
    with pytest.raises(lp.ConfigError, match=message):
        lp.read_control(args, lp.scheme_options(args), [dict(Q=0.96, gh=0.0, rh=27.0, rho0=26.0, alpha=2.0)])
    with pytest.raises(lp.ConfigError, match='needs --initial-points'):
        lp.read_control(args, lp.scheme_options(args), [])


class ControlRecorder(AlphaRecorder):
    def __init__(self, penalty=CONTROL_P, upsilon=CONTROL_UPS, **kw):
        super().__init__(**kw)
        self.first = (penalty, upsilon)

    def __call__(self, Q, params, seed, meta):
        result = super().__call__(Q, params, seed, meta)
        if len(self.calls) == 1:
            result.update(penalty=self.first[0], upsilon=self.first[1])
        result['library'] = dict(name=f"lib{len(self.calls)}.npz", dir='/libs')
        return result


@pytest.mark.parametrize('first, ic, problem', [
    ((CONTROL_P, CONTROL_UPS), True, None),
    ((CONTROL_P, CONTROL_UPS + 5e-13), True, None),
    ((CONTROL_P + 1e-12, CONTROL_UPS), True, 'penalty'),
    ((CONTROL_P, CONTROL_UPS + 1e-9), True, 'Upsilon'),
    ((CONTROL_P, CONTROL_UPS), 'ICs differ', 'ICs'),
])
def test_control_evaluation_passes_or_stops_the_run(tmp_path, first, ic, problem):
    config = scheme_config(tmp_path)
    recorder, checks = ControlRecorder(*first), []

    def ic_check(record, control):
        checks.append(record['library']['name'])
        return ic

    run = search(tmp_path, config=config, evaluator=recorder, ic_check=ic_check)
    run.open(resume=False)
    if problem is None:
        run.run()
        assert run.state['control']['status'] == 'ok' and len(recorder.calls) == 30 and checks == ['lib1.npz']
        assert lp.summarize(run.state)['control']['status'] == 'ok'
        return
    with pytest.raises(lp.RunFailed, match='control failed: ' + problem):
        run.run()
    assert len(recorder.calls) == 1 and run.state['control']['status'] == 'failed'
    again = search(tmp_path, config=config, evaluator=ControlRecorder(), ic_check=ic_check)
    again.open(resume=True)
    with pytest.raises(lp.RunFailed, match='control failed'):
        again.run()                                      # the recorded first evaluation is re-checked, not redone
    assert len(again.new_records()) == 1
    assert 'control compact: failed' in lp.format_summary(lp.summarize(again.state))


def test_library_ic_identical_compares_the_saved_and_reference_libraries(tmp_path):
    ic = numpy.arange(12.0).reshape(2, 6)
    numpy.savez(tmp_path / 'reference.npz', ic=ic)
    numpy.savez(tmp_path / 'same.npz', ic=ic.copy())
    numpy.savez(tmp_path / 'other.npz', ic=ic + 1e-15 * (ic == 11))
    control = dict(library=str(tmp_path / 'reference.npz'))
    record = lambda name: dict(library=dict(name=name, dir=str(tmp_path)))
    assert lp.library_ic_identical(record('same.npz'), control) is True
    assert 'ICs differ' in lp.library_ic_identical(record('other.npz'), control)
    assert 'unreadable' in lp.library_ic_identical(record('missing.npz'), control)
    assert 'no saved library' in lp.library_ic_identical(dict(library=dict(skipped='x')), control)
    assert lp.library_ic_identical(record('same.npz'), dict(library=None)) is None


def test_weight_temp_enters_the_basis_and_the_identity(tmp_path):
    records = _records()
    narrow, wide = (lp.fit_basis(records, make_config(weight_temp=t), 0) for t in (0.1, 0.3))
    assert narrow['mean'] != wide['mean']
    config = make_config(budget=2, n_sobol=2)
    first = search(tmp_path, config=config)
    first.open(resume=False)
    first.run()
    with pytest.raises(lp.ConfigError, match='weight_temp'):
        search(tmp_path, config=dict(config, weight_temp=0.3)).open(resume=True)
    with pytest.raises(lp.ConfigError, match='scheme'):
        search(tmp_path, config=dict(config, scheme=dict(int_time=200.0))).open(resume=True)


def test_scheme_dry_run_and_required_arguments(tmp_path):
    path = tmp_path / 'initial.txt'
    path.write_text('0.96 0 27 26 2\n')
    report = control_report(tmp_path)
    env = dict(os.environ, PYTHONPATH='')
    argv = [sys.executable, '-S', str(DRIVER), '--dry-run', '--fit-alpha', '--box', ALPHA_BOX_SPEC,
            '--initial-points', str(path), '--n-sobol', '16', '--budget', '60', *SCHEME_ARGS, '--weight-temp', '0.3',
            '--control-report', str(report), '--control-point', 'compact']
    result = subprocess.run(argv, capture_output=True, text=True, env=env)
    assert result.returncode == 0, result.stderr
    out = result.stdout
    assert '1 initial + 16 Sobol + 43 TuRBO' in out and 'PCA weights exp(-(P - Pmin)/0.3)' in out
    assert 'harness --data-sym bi --model-sym a' in out and '--save-orblib; intTime 200 Tcirc' in out
    assert 'every evaluation, written by the harness' in out and f'P={CONTROL_P!r}' in out and 'geom abcd1234' in out
    run_argv = ['--box', ALPHA_BOX_SPEC, '--fit-alpha', '--state-dir', 's', '--suffix', 'x', '--orblib-dir', 'o']
    assert lp.parse_args(run_argv + ['--save-all-libraries']).shared_orblib is None
    with pytest.raises(SystemExit):
        lp.parse_args(run_argv)


# --------------------------------------------------------------------------
# Free-alpha warm start (--prior-states of free-alpha states, --prior-control; DECISIONS 2026-11-27)
# --------------------------------------------------------------------------
OLD_ALPHA_BOUNDS = dict(lp.search_bounds(BOUNDS, True), rho0=[10.0, 120.0])
WARM_ARGS = ('--dry-run', '--fit-alpha', '--box', ALPHA_BOX_SPEC, *SCHEME_ARGS, '--n-sobol', '0', '--budget', '5')


def warm_scheme():
    return lp.scheme_options(lp.parse_args(list(WARM_ARGS)))


def arecord(i, params, penalty, status='ok', kind='bo', source='localpca_alpha'):
    return dict(id=i, params=dict(params), penalty=penalty, status=status, kind=kind, source=source, upsilon=0.7)


def alpha_state(path, records, config=None, runs=None):
    cfg = dict(opt_seed=42, pot='l24', incl=90.0, fit_alpha=True, subsample_seed=lp.DEFAULTS['subsample_seed'],
               scheme=warm_scheme(), bounds=OLD_ALPHA_BOUNDS)
    cfg.update(config or {})
    path.mkdir(parents=True, exist_ok=True)
    (path / 'search_state.json').write_text(json.dumps(dict(
        config=cfg, runs=[dict(CONTEXT)] if runs is None else runs, evaluations=records)))
    return path


GOOD = dict(Q=0.96, gh=0.0, rh=27.0, rho0=26.0, alpha=1.2)


def warm_records():
    return [arecord(0, GOOD, 1.45, kind='initial'),
            arecord(1, dict(GOOD, Q=0.5), 3.0),                       # outside the box
            arecord(2, dict(GOOD, rho0=30.0), 1.6, kind='sobol'),
            arecord(3, dict(GOOD, rh=20.0), None, status='failed'),
            arecord(4, dict(GOOD, rh=15.0), 3e7, status='rejected'),
            arecord(5, dict(GOOD, rh=12.0), 1.9, kind='prior'),       # an earlier import: not re-imported
            arecord(6, dict(Q=0.96, gh=0.0, rh=27.0, rho0=26.0), 1.5)]  # no alpha


def control_state(path, prior_dir, record=0, penalty=1.45, params=GOOD, status='done', control='ok', ic=True,
                  driver=None, runs=None):
    report = path / 'control_report.json'
    path.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(dict(source=str(prior_dir / 'search_state.json'), record_id=record)))
    sha = lp.rqp.sha256_file(lp.__file__) if driver is None else driver
    (path / 'search_state.json').write_text(json.dumps(dict(
        status=status, config=dict(control=dict(file=str(report))),
        control=dict(status=control, record_id=0, ic_identical=ic),
        evaluations=[dict(id=0, params=dict(params), penalty=penalty, status='ok', kind='initial')],
        runs=[dict(CONTEXT, harness_sha256='sha1', driver_sha256=sha)] if runs is None else runs)))
    return path


def test_free_alpha_prior_states_are_imported_inside_the_box(tmp_path):
    state = alpha_state(tmp_path / 'old', warm_records())
    config = lp.build_config(lp.parse_args([*WARM_ARGS, '--prior-states', str(state)]), BOUNDS)
    assert [p['source'] for p in config['priors']] == ['old:0', 'old:2', 'old:4']
    assert config['priors'][0]['params'] == GOOD and config['priors'][2]['status'] == 'rejected'
    assert config['prior_outside'] == 1 and config['prior_context'] == CONTEXT
    assert config['prior_skipped'] == ['old:3 (failed)', 'old:6 (no alpha)']
    assert 'prior_control' not in config and config['bounds']['rho0'] == BOUNDS['rho0']
    text = lp.format_dry_run(config)
    assert 'priors in the box: 3 (rejected 1)' in text and 'priors only from free-alpha states' in text


@pytest.mark.parametrize('config, runs, message', [
    (dict(fit_alpha=False), None, 'not a free-alpha state'),
    (dict(opt_seed=7), None, 'opt_seed=7'),
    (dict(subsample_seed=1), None, 'subsample_seed=1'),
    (dict(scheme=dict(warm_scheme(), int_time=100.0)), None, 'scheme differs'),
    (dict(bounds=dict(OLD_ALPHA_BOUNDS, rho0=[1.0, 120.0])), None, 'not inside bounds_original'),
    (dict(bounds=dict(OLD_ALPHA_BOUNDS, alpha=[0.5, 4.0])), None, 'not inside bounds_original'),
    (None, [dict(CONTEXT), dict(CONTEXT, harness_sha256='other')], 'evaluation context'),
])
def test_incompatible_free_alpha_prior_states_are_refused(tmp_path, config, runs, message):
    state = alpha_state(tmp_path / 'old', warm_records(), config=config, runs=runs)
    with pytest.raises(lp.ConfigError, match=message):
        lp.build_config(lp.parse_args([*WARM_ARGS, '--prior-states', str(state)]), BOUNDS)


def test_legacy_prior_states_stay_refused_with_fit_alpha(tmp_path):
    legacy = write_state(tmp_path / 'q', [qrecord(0, 0.95, dict(gh=0.0, rh=29.26, rho0=26.84), 1.4793)])
    with pytest.raises(lp.ConfigError, match='not imported'):
        lp.build_config(lp.parse_args([*WARM_ARGS, '--prior-states', str(legacy)]), BOUNDS)
    with pytest.raises(lp.ConfigError, match='needs --fit-alpha and --prior-states'):
        lp.build_config(lp.parse_args([*WARM_ARGS, '--prior-control', str(tmp_path)]), BOUNDS)


def test_prior_control_lets_priors_join_a_changed_harness(tmp_path):
    state = alpha_state(tmp_path / 'old', warm_records())
    ctl = control_state(tmp_path / 'ctl', state)
    args = lp.parse_args([*WARM_ARGS, '--prior-states', str(state), '--prior-control', str(ctl)])
    config = lp.build_config(args, BOUNDS)
    pc = config['prior_control']
    assert pc['prior'] == 'old:0' and pc['penalty'] == 1.45 and pc['harness_sha256'] == 'sha1'
    lp.check_prior_context(config, dict(CONTEXT, harness_sha256='sha1'))
    with pytest.raises(lp.ConfigError, match='harness_sha256'):
        lp.check_prior_context(config, dict(CONTEXT, harness_sha256='sha2'))
    with pytest.raises(lp.ConfigError, match='evaluation_context'):
        lp.check_prior_context(config, dict(CONTEXT, harness_sha256='sha1', evaluation_context='ctx9'))
    plain = lp.build_config(lp.parse_args([*WARM_ARGS, '--prior-states', str(state)]), BOUNDS)
    with pytest.raises(lp.ConfigError, match='harness_sha256'):
        lp.check_prior_context(plain, dict(CONTEXT, harness_sha256='sha1'))
    assert 'prior control: ' in lp.format_dry_run(config)


@pytest.mark.parametrize('change, message', [
    (dict(status='running'), 'need done'),
    (dict(control='failed'), 'need done'),
    (dict(ic=None), 'need done'),
    (dict(record=2, penalty=1.6), 'does not reproduce'),        # names another prior than it evaluated
    (dict(record=1), 'not an ok prior'),                         # outside the box
    (dict(record=4), 'not an ok prior'),                         # rejected
    (dict(penalty=1.4500000001), 'does not reproduce'),
    (dict(params=dict(GOOD, alpha=1.3)), 'does not reproduce'),
    (dict(driver='other'), 'not made by this driver'),
    (dict(runs=[dict(CONTEXT, harness_sha256='sha1', driver_sha256=lp.rqp.sha256_file(lp.__file__),
                     evaluation_context='ctx9')]), 'context differs'),
])
def test_prior_control_is_refused_unless_it_reproduced_a_prior(tmp_path, change, message):
    state = alpha_state(tmp_path / 'old', warm_records())
    ctl = control_state(tmp_path / 'ctl', state, **change)
    args = lp.parse_args([*WARM_ARGS, '--prior-states', str(state), '--prior-control', str(ctl)])
    with pytest.raises(lp.ConfigError, match=message):
        lp.build_config(args, BOUNDS)


def test_prior_control_of_another_state_is_refused(tmp_path):
    state = alpha_state(tmp_path / 'old', warm_records())
    other = alpha_state(tmp_path / 'other', warm_records())
    ctl = control_state(tmp_path / 'ctl', other)
    args = lp.parse_args([*WARM_ARGS, '--prior-states', str(state), '--prior-control', str(ctl)])
    with pytest.raises(lp.ConfigError, match='not one of the prior states'):
        lp.build_config(args, BOUNDS)


def test_warm_search_counts_only_new_evaluations_and_builds_the_pca_on_the_priors(tmp_path):
    records = [arecord(r['id'], r['params'], r['penalty']) for r in _alpha_records()]
    state = alpha_state(tmp_path / 'old', records)
    config = lp.build_config(lp.parse_args([*WARM_ARGS, '--prior-states', str(state)]), BOUNDS)
    n = len(config['priors'])
    assert n >= 20
    recorder = AlphaRecorder()
    run = search(tmp_path, config=dict(config, budget=3), evaluator=recorder)
    run.open(resume=False)
    run.run()
    kinds = [r['kind'] for r in run.state['evaluations']]
    assert kinds == ['prior'] * n + ['bo'] * 3 and len(run.new_records()) == 3 and run.state['status'] == 'done'
    assert all(lp.in_box(c['params'], ALPHA_BOX, tol=0) for c in recorder.calls)
    assert run.state['bases'] and run.state['bases'][0]['n_good'] >= 10      # the PCA is built on the priors
