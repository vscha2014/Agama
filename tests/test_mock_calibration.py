"""run_mock_calibration.py: configuration, mock velocities, constraints, fit wrapper, summary (no AGAMA)."""
import argparse
import ast
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'py'))
spec = importlib.util.spec_from_file_location('run_mock_calibration', ROOT / 'py/run_mock_calibration.py')
mc = importlib.util.module_from_spec(spec)
sys.modules['run_mock_calibration'] = mc
spec.loader.exec_module(mc)

HARNESS = ROOT / 'py/Fornax_P21_PCA_w3Sersic_orblib_exp.py'
GRIDV = numpy.linspace(-25, 25, 51)
DEGREE = 2


def harness_helpers():
    tree = ast.parse(HARNESS.read_text())
    names = ('fold_stars', 'sector_index', 'quantile_ring_counts', 'partition_folded')
    body = [n for n in tree.body if (isinstance(n, ast.FunctionDef) and n.name in names) or
            (isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) in ('FOLD_IMAGES', 'FOLD_SECTORS'))]
    namespace = dict(numpy=numpy)
    exec(compile(ast.Module(body=body, type_ignores=[]), str(HARNESS), 'exec'), namespace)
    return namespace


def gaussian_ampl(mean, sigma):
    from scipy.interpolate import BSpline
    knots = numpy.hstack((numpy.repeat(GRIDV[0], DEGREE), GRIDV, numpy.repeat(GRIDV[-1], DEGREE)))
    x = numpy.linspace(GRIDV[0], GRIDV[-1], 2001)
    basis = BSpline.design_matrix(x, knots, DEGREE).toarray()
    return numpy.linalg.lstsq(basis, numpy.exp(-0.5 * ((x - mean) / sigma) ** 2), rcond=None)[0]


# --------------------------------------------------------------------------
# Mock velocities
# --------------------------------------------------------------------------
def test_sampler_reproduces_moments_and_upsilon_scaling():
    ampl = gaussian_ampl(2.0, 5.0)
    assert len(ampl) == len(GRIDV) + DEGREE - 1
    u = numpy.random.default_rng(0).random(200000)
    v = mc.sample_losvd(ampl, GRIDV, DEGREE, 1.0, u)
    assert abs(v.mean() - 2.0) < 0.05 and abs(v.std() - 5.0) < 0.05
    w = mc.sample_losvd(ampl, GRIDV, DEGREE, 0.64, u)                    # velocities scale by sqrt(Upsilon)
    assert numpy.allclose(w, 0.8 * v, atol=1e-6)


def test_sampler_clips_negative_lobes():
    ampl = gaussian_ampl(0.0, 4.0) - 0.05 * gaussian_ampl(-15.0, 2.0) * 20
    v = mc.losvd_values(ampl, GRIDV, DEGREE, 1.0, numpy.array([-15.0]))
    assert v[0] < 0
    draws = mc.sample_losvd(ampl, GRIDV, DEGREE, 1.0, numpy.random.default_rng(1).random(50000))
    assert numpy.mean(numpy.abs(draws + 15) < 2) < 1e-3
    with pytest.raises(ValueError):
        mc.sample_losvd(-numpy.abs(ampl), GRIDV, DEGREE, 1.0, numpy.array([0.5]))


def test_mock_velocities_fold_sign_noise_and_seed():
    losvd = numpy.vstack([gaussian_ampl(3.0, 4.0), gaussian_ampl(-3.0, 2.0)])
    cells = numpy.array([0] * 4000 + [1] * 4000)
    sign = numpy.array(([1.0, -1.0] * 2000) * 2)
    zero = numpy.zeros(len(cells))
    v = mc.mock_velocities(losvd, cells, sign, zero, GRIDV, DEGREE, 1.0, numpy.random.default_rng(5))
    assert abs(numpy.mean(v[:4000][sign[:4000] > 0]) - 3) < 0.3 and abs(numpy.mean(v[:4000][sign[:4000] < 0]) + 3) < 0.3
    assert abs(numpy.mean((sign * v)[4000:]) + 3) < 0.2
    again = mc.mock_velocities(losvd, cells, sign, zero, GRIDV, DEGREE, 1.0, numpy.random.default_rng(5))
    assert numpy.array_equal(v, again)
    noisy = mc.mock_velocities(losvd, cells, sign, zero + 10.0, GRIDV, DEGREE, 1.0, numpy.random.default_rng(5))
    assert numpy.std(noisy - v) == pytest.approx(10.0, rel=0.05)
    assert mc.mock_seed(20261117, 'nearsph', 7) == 20261117 + 1000 + 7 and mc.mock_seed(1, 'compact', 0) == 1


def test_cell_index_reproduces_the_partition_and_fold_sign():
    H = harness_helpers()
    rng = numpy.random.default_rng(3)
    uw = rng.normal(size=(2900, 2)) * [0.6, 0.4]
    uw[0] = [0.0, -0.3]
    prob = rng.uniform(0.5, 1.0, len(uw))
    part = H['partition_folded'](uw, prob, 'bi', 57, 0.69, 2.1, 'quantile', 50)
    r = numpy.hypot(uw[:, 0], uw[:, 1] / 0.69)
    inside = r < 2.1
    cells, sign = mc.cell_index(uw[inside], part, 'bi', 0.69, H['fold_stars'], H['sector_index'])
    weights = numpy.bincount(cells, weights=prob[inside], minlength=part['n_apertures'])
    assert numpy.allclose(weights, part['aperture_weights'], atol=1e-9)
    assert sign[0] == 1.0 and set(numpy.unique(sign)) == {-1.0, 1.0}
    assert numpy.array_equal(sign, numpy.where(uw[inside][:, 0] < 0, -1.0, 1.0))


# --------------------------------------------------------------------------
# Constraints and fit
# --------------------------------------------------------------------------
def fake_dataset(num_aper=3, num_cons=6, tolerance=0.01):
    rng = numpy.random.default_rng(2)
    val = numpy.column_stack((rng.normal(size=num_aper), rng.uniform(4, 6, num_aper),
                              rng.normal(scale=0.05, size=(num_aper, num_cons - 2))))
    err = rng.uniform(0.01, 0.1, size=(num_aper, num_cons))
    mass = rng.uniform(0.01, 0.1, num_aper)
    ds = SimpleNamespace(num_aper=num_aper, num_cons=num_cons, aperture_mass=mass, target='T', ghm_val=val, ghm_err=err,
                         cons_err=numpy.column_stack((numpy.zeros(num_aper) + tolerance, err[:, :2] / val[:, 1:2] / 2 ** 0.5,
                                                      err[:, 2:])).reshape(-1))
    return ds, val, err


def test_with_constraints_follows_kinemdatasetgh():
    ds, val, err = fake_dataset()
    new_val, new_err = val * 1.1, err * 0.9
    new = mc.with_constraints(ds, new_val, new_err)
    mult, norm = 0.5 ** 0.5, numpy.ones(3)
    for m in (4, 6):
        mult *= (1 - 1. / m) ** 0.5
        norm += new_val[:, m - 1] * mult
    assert numpy.array_equal(new.ghbasis, numpy.column_stack((ds.aperture_mass / norm, new_val[:, 0], new_val[:, 1])))
    assert numpy.array_equal(new.cons_val.reshape(3, 7)[:, 0], numpy.ones(3))
    assert numpy.array_equal(new.cons_val.reshape(3, 7)[:, 1:3], numpy.zeros((3, 2)))
    assert numpy.array_equal(new.cons_val.reshape(3, 7)[:, 3:], new_val[:, 2:])
    expected_err = numpy.column_stack((numpy.full(3, 0.01), new_err[:, :2] / new_val[:, 1:2] / 2 ** 0.5, new_err[:, 2:]))
    assert numpy.array_equal(new.cons_err, expected_err.reshape(-1))
    assert new.ghm_val is new_val and new.target == 'T' and ds.ghm_val is val    # original untouched
    with pytest.raises(ValueError):
        mc.with_constraints(ds, new_val[:, :5], new_err[:, :5])


def fake_fit_module(frac=0.25):
    calls = []

    def objective(pc, md, bo, dens, datasets, a, b, Upsilon_lower=0.1, Upsilon_upper=1.6, numOrbits=100000,
                  intTime=100., regul=1., direct_params=None):
        pass

    def solve(upsilon, mats, datasets, rhs, pen_cons, pen_reg, mult, details=False):
        calls.append(dict(upsilon=upsilon, rows=len(mats[0]), first=mats[0][:, 0].copy(), reg=pen_reg[0], mult=mult))
        value = 3.0 + 50 * (upsilon - 0.62) ** 2 + (0.01 if len(mats[0]) < 5000 else 0.0)
        if details:
            return dict(penalty=value, weights=numpy.ones(len(mats[0])))
        return value, 0.0

    mod = SimpleNamespace(halo_IC_lib_weights_pca_fixed=objective, solve_orbit_library=solve,
                          UPS_SUBSAMPLE_FRAC=frac, UPS_XATOL=5e-3)
    return mod, calls


def fit_inputs(n=8000):
    mats = [numpy.arange(n, dtype=numpy.float32)[:, None] * numpy.ones((1, 2), numpy.float32)]
    ds = SimpleNamespace(cons_val=numpy.ones(4), cons_err=numpy.array([0.0, 0.1, 0.1, 0.2]))
    return mats, [ds]


def test_fit_mirrors_the_harness_upsilon_search():
    mod, calls = fake_fit_module()
    mats, datasets = fit_inputs()
    res = mc.fit(mod, mats, datasets, 20261001, details=True)
    assert abs(res['upsilon'] - 0.62) < 5e-3 and res['penalty'] == pytest.approx(3.0 + 50 * (res['upsilon'] - 0.62) ** 2)
    search, final = calls[:-1], calls[-1]
    assert all(c['rows'] == 2000 for c in search) and final['rows'] == 8000 and res['probes'] == len(search)
    sub = numpy.random.default_rng(20261001).choice(8000, size=2000, replace=False)
    assert numpy.array_equal(search[0]['first'], sub.astype(numpy.float32))
    assert search[0]['reg'] == 2. * 2000 and final['reg'] == 2. * 8000
    assert final['mult'] == pytest.approx(3 ** 0.5 * 10)                          # num_dof = cons_err > 0
    assert all(0.1 <= c['upsilon'] <= 1.6 for c in calls) and len(res['weights']) == 8000


def test_fit_without_subsample_uses_brent_minimum():
    mod, calls = fake_fit_module(frac=0.0)
    mats, datasets = fit_inputs(3000)
    res = mc.fit(mod, mats, datasets, 1)
    assert all(c['rows'] == 3000 for c in calls) and 'weights' not in res
    assert res['penalty'] == pytest.approx(3.0 + 0.01 + 50 * (res['upsilon'] - 0.62) ** 2)


def test_load_matrices_requires_lossless_float32(tmp_path):
    good = tmp_path / 'good.npz'
    numpy.savez(good, matrix_dens=numpy.float32([[1.5, 2.25]]).astype(numpy.float64),
                matrix_kinem=numpy.float32([[0.1]]).astype(numpy.float64))
    dens, kinem = mc.load_matrices(str(good))
    assert dens.dtype == numpy.float32 and kinem[0, 0] == numpy.float32(0.1)
    bad = tmp_path / 'bad.npz'
    numpy.savez(bad, matrix_dens=numpy.array([[0.1]]), matrix_kinem=numpy.array([[0.1]]))
    with pytest.raises(mc.ConfigError, match='lossless'):
        mc.load_matrices(str(bad))


# --------------------------------------------------------------------------
# Configuration, jobs, shards
# --------------------------------------------------------------------------
VARIANT_INFO = dict(n_bin=109, geom_hash='fff4a0a2', apertures=25, kinem_constraints=175,
                    data_sym='bi', model_sym='a', target_gamma='zero')


def write_report(tmp_path, name, variants, status='ok', libdir='libs', int_time=200.0, ic=None):
    (tmp_path / libdir).mkdir(exist_ok=True)
    report = dict(status=status, incl=90.0, args=dict(subsample_seed=20261001), variants={}, points={})
    geoms = {}
    for i, variant in enumerate(variants):
        info = dict(VARIANT_INFO, geom_hash=f'{i:08x}', data_sym='point' if variant.startswith('Pa') else 'bi')
        report['variants'][variant] = info
        geoms[variant] = info['geom_hash']
    for point in mc.POINTS:
        results = {}
        for variant in variants:
            path = f'{libdir}/orblib_{point}_geom{geoms[variant]}_{variant}.npz'
            numpy.savez(tmp_path / path, n_bin=109, dsym_code=mc.dsym_code(report['variants'][variant]),
                        intTime=int_time, numOrbits=100000, **mc.SERSIC_META,
                        ic=(ic if ic is not None else numpy.zeros((3, 6))) + (point == 'nearsph'))
            results[variant] = dict(library=path, penalty=20.0 + len(variant), upsilon=0.6, int_time=int_time)
        report['points'][point] = dict(params=dict(Q=0.3 if point == 'compact' else 0.99),
                                       runs={f'T{int_time:g}': dict(results=results)})
    path = tmp_path / name
    path.write_text(json.dumps(report))
    return str(path)


def args_for(tmp_path, *extra):
    return mc.parse_args(['--source-report', str(tmp_path / 'scan.json'), '--state-dir', str(tmp_path / 'state'),
                          '--base-dir', str(tmp_path), *extra])


def test_velocity_score_manifest_and_mixed_reports(tmp_path):
    path = Path(write_report(tmp_path, 'scan.json', mc.SCAN_VARIANTS))
    args = args_for(tmp_path, '--experiments', 'E1', '--dry-run')
    control = mc.load_config(args)
    prepared = dict(score_manifest=mc.score_manifest(control))
    mc.check_prepared_context(control, prepared)
    report = json.loads(path.read_text())
    for variant in mc.SCAN_VARIANTS:
        report['variants'][variant].update(velocity_errors='mixture', score_tag='_vemix1', kernel_hash='a'*64)
    path.write_text(json.dumps(report))
    mixture = mc.load_config(args)
    with pytest.raises(mc.ConfigError, match='prepared scoring'):
        mc.check_prepared_context(mixture, prepared)
    report['variants'][mc.SCAN_VARIANTS[0]].update(velocity_errors='none', score_tag='', kernel_hash=None)
    path.write_text(json.dumps(report))
    with pytest.raises(mc.ConfigError, match='mixed velocity-error'):
        mc.load_config(args)


def test_report_reading_and_library_validation(tmp_path):
    write_report(tmp_path, 'scan.json', mc.SCAN_VARIANTS)
    write_report(tmp_path, 'e3.json', mc.E3_VARIANTS, libdir='e3libs')
    args = args_for(tmp_path, '--e3-report', str(tmp_path / 'e3.json'), '--dry-run')
    cfg = mc.load_config(args)
    assert len(cfg['libs']) == 10 and cfg['int_time'] == 200.0 and cfg['libs'][('e3', 'compact', 'Pa-A25-q')]['dsym_code'] == 221
    assert cfg['libs'][('scan', 'compact', 'Ba-A25-q')]['dsym_code'] == 321
    validation = mc.validate_libraries(cfg, str(tmp_path))
    assert all(validation['ic_same_as_truth'].values())
    assert 'scan:compact:Ba-A25-q' in json.loads(json.dumps(validation))['libraries']
    assert mc.main(['--source-report', str(tmp_path / 'scan.json'), '--e3-report', str(tmp_path / 'e3.json'),
                    '--state-dir', str(tmp_path / 'state'), '--base-dir', str(tmp_path), '--dry-run']) == 0
    no_e3 = args_for(tmp_path, '--dry-run')
    with pytest.raises(mc.ConfigError, match='E3 needs'):
        mc.load_config(no_e3)


@pytest.mark.parametrize('damage', ['status', 'n_bin', 'ic', 'geom', 'int_time', 'sersic16.4'])
def test_validation_rejects_inconsistent_inputs(tmp_path, damage):
    write_report(tmp_path, 'scan.json', mc.SCAN_VARIANTS, status='failed' if damage == 'status' else 'ok')
    args = args_for(tmp_path, '--experiments', 'E1,E2', '--dry-run')
    if damage == 'status':
        with pytest.raises(mc.ConfigError, match='status'):
            mc.load_config(args)
        return
    cfg = mc.load_config(args)
    lib = cfg['libs'][('scan', 'compact', 'Ba-A50-q')]
    path = tmp_path / lib['path']
    if damage == 'n_bin':
        lib['n_bin'] = 57
    elif damage == 'ic':
        numpy.savez(path, n_bin=109, dsym_code=321, intTime=200.0, numOrbits=100000, ic=numpy.ones((3, 6)) * 7,
                    **mc.SERSIC_META)
    elif damage == 'sersic16.4':          # legacy library: ser_id 0, no sersic_re_arcmin
        with numpy.load(path) as npz:
            ic = npz['ic']
        numpy.savez(path, n_bin=109, dsym_code=321, intTime=200.0, numOrbits=100000, ser_id=0, ic=ic)
    elif damage == 'geom':
        lib['geom'] = 'deadbeef'
    else:
        cfg['int_time'] = 100.0
    with pytest.raises(mc.ConfigError):
        mc.validate_libraries(cfg, str(tmp_path))


def test_jobs_counts_shards_and_e3_alias(tmp_path):
    write_report(tmp_path, 'scan.json', mc.SCAN_VARIANTS)
    write_report(tmp_path, 'e3.json', mc.E3_VARIANTS, libdir='e3libs')
    args = args_for(tmp_path, '--e3-report', str(tmp_path / 'e3.json'), '--dry-run')
    cfg = mc.load_config(args)
    jobs = mc.plan_jobs(cfg, args, e3_ba_alias=True)
    counts = {e: sum(j[3] == e for j in jobs) for e in mc.EXPERIMENTS}
    assert counts == dict(E1=2 * (100 + 50 + 50), E2=2 * (100 + 50 + 50), E3=2 * 100)
    assert len(mc.plan_jobs(cfg, args, e3_ba_alias=False)) == len(jobs) + 200
    keys = [j[0] for j in jobs]
    assert keys == sorted(keys)                                             # library-major
    shards = [mc.shard_jobs(jobs, i, 6) for i in range(6)]
    assert sorted(sum(shards, [])) == sorted(jobs) and all(j[2] % 6 == i for i, s in enumerate(shards) for j in s)
    e3_only = args_for(tmp_path, '--e3-report', str(tmp_path / 'e3.json'), '--experiments', 'E3', '--dry-run')
    only = mc.plan_jobs(cfg, e3_only, e3_ba_alias=True)
    assert {(j[0][0], j[0][2], j[3]) for j in only} == {('e3', 'Pa-A25-q', 'E3'), ('scan', 'Ba-A25-q', 'E3')}
    assert all(j[0][1] == j[1] for j in only) and len(only) == 400


def mixture_report(path, psf0=True):
    report = json.loads(Path(path).read_text())
    for name, info in report['variants'].items():
        info.update(velocity_errors='mixture', score_tag='_vemix1', kernel_hash='b' * 64,
                    history_id=f'd0_nbA25_gh0_dsbiv1_msa_rq{"_psf0" if psf0 else ""}_vemix1_l24n184_ser0')
    Path(path).write_text(json.dumps(report))
    return str(path)


def combined_mixture_config(tmp_path, *extra, psf0=True):
    path = mixture_report(write_report(tmp_path, 'libs.json', mc.SCAN_VARIANTS + ('Pa-A25-q',)), psf0)
    args = mc.parse_args(['--source-report', path, '--e3-report', path, '--state-dir', str(tmp_path / 'state'),
                          '--base-dir', str(tmp_path), '--experiments', 'E1,E2,E3,E1N', *extra])
    return mc.load_config(args), args


def test_e1n_control_jobs_and_score_guards(tmp_path):
    cfg, args = combined_mixture_config(tmp_path, '--require-psf0-mixture', '--dry-run')
    assert cfg['score_mode'] == 'mixture'
    assert cfg['libs'][('e3', 'compact', 'Ba-A25-q')]['path'] == cfg['libs'][('scan', 'compact', 'Ba-A25-q')]['path']
    jobs = mc.plan_jobs(cfg, args, e3_ba_alias=True)
    counts = {e: sum(j[3] == e for j in jobs) for e in mc.ALL_EXPERIMENTS}
    assert counts == dict(E1=400, E2=400, E3=200, E1N=200) and len(jobs) == 1200
    control = [j for j in jobs if j[3] == 'E1N']
    assert {(j[0][2], j[4]) for j in control} == {('Ba-A25-q', 'none')} and all(j[0][1] == j[1] for j in control)
    assert {j[4] for j in jobs if j[3] != 'E1N'} == {'mixture'}
    assert len({mc.job_key(j) for j in jobs}) == len(jobs)                   # mode keeps the pairs apart
    mods, lib = {'Ba-A25-q': 'main', 'Ba-A25-q@none': 'plain'}, cfg['libs'][('scan', 'compact', 'Ba-A25-q')]
    assert (mc.fit_module(mods, lib, 'Ba-A25-q', 'mixture'), mc.fit_module(mods, lib, 'Ba-A25-q', 'none')) == \
        ('main', 'plain')
    assert mc.needs_none_module(cfg, args)
    keys = [j[0] for j in jobs]
    assert keys == sorted(keys)
    smoke = mc.smoke_args(args)
    smoke.realizations = 2
    assert {(j[3], j[4]) for j in mc.plan_jobs(cfg, smoke)} == {('E1', 'mixture'), ('E2', 'mixture'),
                                                                ('E3', 'mixture'), ('E1N', 'none')}
    (tmp_path / 'old').mkdir()
    with pytest.raises(mc.ConfigError, match='psf=0'):
        combined_mixture_config(tmp_path / 'old', '--require-psf0-mixture', '--dry-run', psf0=False)
    write_report(tmp_path, 'plain.json', mc.SCAN_VARIANTS)
    with pytest.raises(mc.ConfigError, match='E1N'):
        mc.load_config(args_for(tmp_path, '--source-report', str(tmp_path / 'plain.json'), '--experiments', 'E1,E1N',
                                '--dry-run'))


def test_done_keys_and_run_manifest(tmp_path):
    cfg, args = combined_mixture_config(tmp_path, '--dry-run')
    validation = mc.validate_libraries(cfg, str(tmp_path))
    out = tmp_path / 'fits.jsonl'
    out.write_text(json.dumps(dict(library='scan:compact:Ba-A25-q', truth='compact', r=0, status='ok')) + '\n'
                   + json.dumps(dict(library='scan:compact:Ba-A25-q', truth='compact', r=0, mode='none', status='ok')) + '\n')
    assert mc.done_keys(str(out), 'mixture') == {('scan:compact:Ba-A25-q', 'compact', 0, 'mixture'),
                                                 ('scan:compact:Ba-A25-q', 'compact', 0, 'none')}
    prepared = dict(score_manifest=mc.score_manifest(cfg), run_manifest=mc.run_manifest(cfg, args, validation))
    json.loads(json.dumps(prepared))
    mc.check_prepared_context(cfg, prepared, args, validation)
    other = mc.parse_args(['--source-report', args.source_report, '--e3-report', args.e3_report, '--state-dir',
                           args.state_dir, '--base-dir', str(tmp_path), '--experiments', 'E1,E2,E3,E1N',
                           '--seed', '7', '--dry-run'])
    with pytest.raises(mc.ConfigError, match='run manifest'):
        mc.check_prepared_context(cfg, prepared, other, validation)


def test_pair_report_must_match_points_and_scoring(tmp_path):
    cfg, args = combined_mixture_config(tmp_path, '--dry-run')
    lib = cfg['libs'][('scan', 'compact', 'Ba-A25-q')]
    pair = dict(status='ok', variant='Ba-A25-q', psf=0.0, incl=90.0, int_time=200.0, subsample_seed=20261001,
                geom_hash=lib['geom'], kernel_hash='b' * 64,
                points={p: dict(params=cfg['points'][p], library='x.npz', fits=dict(none={}, mixture={}))
                        for p in mc.POINTS})
    path = tmp_path / 'pair.json'
    path.write_text(json.dumps(pair))
    args.pair_report = str(path)
    assert mc.check_pair_report(cfg, args)['variant'] == 'Ba-A25-q'
    for change in (dict(kernel_hash='c' * 64), dict(psf=0.01)):
        path.write_text(json.dumps(dict(pair, **change)))
        with pytest.raises(mc.ConfigError):
            mc.check_pair_report(cfg, args)
    pair['points']['nearsph']['params'] = dict(Q=0.5)
    path.write_text(json.dumps(pair))
    with pytest.raises(mc.ConfigError, match='nearsph'):
        mc.check_pair_report(cfg, args)


def test_e1n_summary_and_completeness():
    prepared = dict(int_time=200.0, truth_upsilon=dict(compact=0.60, nearsph=0.55), e3_ba_alias=True,
                    score_mode='mixture',
                    observed={f'scan:{p}:Ba-A25-q': dict(penalty=20.0, upsilon=0.6, cons=175) for p in mc.POINTS})
    prepared['observed']['scan:compact:Ba-A25-q@none'] = dict(penalty=18.0, upsilon=0.65, cons=175)
    rows, expected = [], []
    for k in range(4):
        for mode, ups in (('mixture', 0.61), ('none', 0.66)):
            rows.append(dict(library='scan:compact:Ba-A25-q', variant='Ba-A25-q', truth='compact', r=k, mode=mode,
                             status='ok', experiment='E1' if mode == 'mixture' else 'E1N', penalty=20.0 + k,
                             upsilon=ups + 0.01 * k, p_per_cons=0.1, cons=175))
            expected.append(('scan:compact:Ba-A25-q', 'compact', k, mode))
    expected.append(('scan:compact:Ba-A25-q', 'compact', 4, 'none'))         # missing
    s = mc.summarize_rows(rows + [rows[0]], prepared, expected)             # one duplicate
    e1n = s['E1N']['compact']
    assert e1n['upsilon_main_minus_none']['mean'] == pytest.approx(-0.05) and e1n['upsilon_main_minus_none']['n'] == 4
    assert e1n['upsilon_bias_main']['mean'] == pytest.approx(0.025) and e1n['upsilon_bias_none']['mean'] == pytest.approx(0.075)
    assert e1n['observed_none']['upsilon'] == 0.65
    e1 = s['E1']['compact:Ba-A25-q']
    assert e1['n'] == 4 and e1['penalty']['n'] == 4          # 'none' rows stay out of E1, the duplicate counts once
    c = s['completeness']
    assert (c['complete'], c['missing'], c['duplicated'], c['ok']) == (False, 1, 1, 8)
    text = mc.format_summary(s, prepared)
    assert 'INCOMPLETE' in text and 'E1N' in text
    full = mc.summarize_rows(rows, prepared, expected[:-1])['completeness']
    assert full['complete']


def test_cli_parsing_errors(tmp_path):
    assert mc.parse_shard('2/6') == (2, 6)
    for bad in ('6/6', '-1/3', 'x'):
        with pytest.raises(argparse.ArgumentTypeError):
            mc.parse_shard(bad)
    with pytest.raises(argparse.ArgumentTypeError):
        mc.parse_experiments('E1,E4')
    with pytest.raises(SystemExit):
        args_for(tmp_path, '--realizations', '10', '--realizations-other', '20', '--dry-run')
    with pytest.raises(SystemExit):
        args_for(tmp_path, '--dry-run', '--prepare')


# --------------------------------------------------------------------------
# Summary
# --------------------------------------------------------------------------
def test_tail_fraction_and_summary(tmp_path):
    assert mc.tail_fraction([1, 2, 3, 4], 3.5) == pytest.approx(2 / 5)
    assert mc.tail_fraction([1, 2, 3, 4], 1.5, upper=False) == pytest.approx(2 / 5)
    prepared = dict(int_time=200.0, truth_upsilon=dict(compact=0.62, nearsph=0.59), e3_ba_alias=True,
                    observed={f'scan:{p}:{v}': dict(penalty=(20.0 if p == 'compact' else 26.0), upsilon=0.6, cons=175)
                              for p in mc.POINTS for v in mc.SCAN_VARIANTS})
    prepared['observed'].update({f'e3:{p}:Pa-A25-q': dict(penalty=60.0, upsilon=0.6, cons=175) for p in mc.POINTS})
    rows = []
    for k in range(10):
        for truth in mc.POINTS:
            for p in mc.POINTS:
                rows.append(dict(library=f'scan:{p}:Ba-A25-q', variant='Ba-A25-q', truth=truth, r=k, status='ok',
                                 experiment='E1' if p == truth else 'E2', penalty=10.0 + k + (3 if p != truth else 0),
                                 upsilon=0.6, p_per_cons=0.1, cons=175))
            rows.append(dict(library=f'e3:{truth}:Pa-A25-q', variant='Pa-A25-q', truth=truth, r=k, status='ok',
                             experiment='E3', penalty=12.0 + k, upsilon=0.6, p_per_cons=0.1, cons=175))
    rows.append(dict(library='scan:compact:Ba-A25-q', truth='compact', r=99, status='failed', experiment='E1'))
    s = mc.summarize_rows(rows, prepared)
    assert s['failed'] == 1 and s['fits'] == len(rows)
    e1 = s['E1']['compact:Ba-A25-q']
    assert e1['penalty']['n'] == 10 and e1['p_value'] == pytest.approx(1 / 11) and e1['observed'] == 20.0
    assert e1['upsilon_bias']['mean'] == pytest.approx(-0.02)
    e2 = s['E2']['nearsph:Ba-A25-q']                                          # truth near-sph: D = +3
    assert e2['d']['mean'] == pytest.approx(3.0) and e2['observed'] == pytest.approx(-6.0)
    assert e2['frac_le_observed'] == pytest.approx(1 / 11) and e2['frac_compact_better'] == 0.0
    assert s['E3']['compact']['x']['mean'] == pytest.approx(2.0) and s['E3']['compact']['observed'] == pytest.approx(40.0)
    text = mc.format_summary(s, prepared)
    assert 'E1' in text and 'E3' in text
    mc.plot_summary(rows, prepared, str(tmp_path / 'p.png'))
    assert (tmp_path / 'p.png').stat().st_size > 0


def test_every_harness_name_used_exists_at_module_level():
    script = ast.parse((ROOT / 'py/run_mock_calibration.py').read_text())
    used = {node.attr for node in ast.walk(script) if isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name) and node.value.id in ('mod', 'cellmod', 'ref')}
    tree = ast.parse(HARNESS.read_text())
    defined = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            defined.add(node.name)
        elif isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            for target in (node.targets if isinstance(node, ast.Assign) else [node.target]):
                for name in ast.walk(target):
                    if isinstance(name, ast.Name):
                        defined.add(name.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            defined |= {(a.asname or a.name).split('.')[0] for a in node.names}
    attributes = {'agama'}                                   # module objects, not harness names
    assert used - defined - attributes == set(), sorted(used - defined - attributes)
