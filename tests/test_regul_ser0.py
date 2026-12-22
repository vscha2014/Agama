"""Regularization diagnostic: lambda in both solver branches, archived-Upsilon control, signed residuals,
penalty reconciliation, atomic pairs and resume, selection, summary. Synthetic matrices; no AGAMA."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'py'))
import run_regul_ser0 as r

b, rl = r.b, r.rl
NA, NB, N = 26, 8, 4000


class Response:
    def __init__(self):
        self.integrals = np.linspace(.5, 1.5, NB)
        self.cached = (None, None)

    def diagnostics(self, raw, ups):
        return dict(window_loss_fraction=np.zeros(NA))


class Kin:
    """GH = first six LOSVD coefficients scaled by sqrt(Upsilon); mass = LOSVD @ integrals."""
    num_aper = NA

    def __init__(self, ghm_val, ghm_err, mass, mass_err, offset=0.):
        self.ghm_val, self.ghm_err, self.aperture_mass, self.aperture_mass_err = ghm_val, ghm_err, mass, mass_err
        self.response, self.offset = Response(), offset
        self.cons_val, self.cons_err = np.ones(NA*7), np.full(NA*7, .1)

    def getGHMoments(self, raw, ups):
        return raw.reshape(NA, NB)[:, :6] * ups**.5

    def getPenalty(self, raw, ups):
        gh = self.getGHMoments(raw, ups)
        mass = raw.reshape(NA, -1) @ self.response.integrals
        return np.r_[np.sum(((mass-self.aperture_mass)/self.aperture_mass_err)**2) + self.offset,
                     np.sum(((gh-self.ghm_val)/self.ghm_err)**2, axis=0)]


def library(seed=1):
    rng = np.random.default_rng(seed)
    return [rng.random((N, 3)).astype(np.float32), rng.random((N, NA*NB)).astype(np.float32)]


def weights_for(n, reg):
    lam = reg / (2.*n)       # synthetic: stronger regularization -> flatter weights
    w = np.linspace(.5, 1.5, n) ** (1/lam)
    return w / w.sum()


def model(fail_lambda=None):
    calls = []

    def halo_IC_lib_weights_pca_fixed(regul=1., Upsilon_lower=.1, Upsilon_upper=1.6):
        pass

    def solve(ups, mats, datasets, rhs, pen_cons, pen_reg, mult, details=False):
        n = len(mats[0])
        calls.append(dict(n=n, reg=pen_reg.copy(), ups=ups, details=details, rhs=rhs, pen_cons=pen_cons, mult=mult))
        if fail_lambda is not None and np.isclose(pen_reg[0], 2*fail_lambda*n):
            raise RuntimeError('synthetic solver failure')
        w = weights_for(n, pen_reg[0])
        sup = [w @ m for m in mats]
        pens = [np.zeros(1), datasets[1].getPenalty(sup[1], ups)]
        pen = np.sum(pens[1])
        return dict(penalty=pen, weights=w, superpositions=sup, penalties=pens) if details else (pen, 0.)
    return NS(halo_IC_lib_weights_pca_fixed=halo_IC_lib_weights_pca_fixed, solve_orbit_library=solve,
              UPS_SUBSAMPLE_FRAC=.25, UPS_XATOL=5e-3, numOrbits=N), calls


def datasets(mats, offset=0.):
    raw = weights_for(N, 2.*N) @ mats[1]
    gh = raw.reshape(NA, NB)[:, :6] * .7**.5
    rng = np.random.default_rng(7)
    mass = raw.reshape(NA, -1) @ Response().integrals
    den = NS(cons_val=np.ones(4), cons_err=np.r_[0., .1, .1, .1])
    return [den, Kin(gh*(1+.05*rng.standard_normal(gh.shape)), np.full(gh.shape, .01), mass*1.01, mass*.01, offset)]


def history_row(mod, mats, ds, key='k1'):
    fit = b.checked_fit(mod, mats, ds, {})
    Z, Pa, _ = r.residuals(ds[1], mats[1], fit['weights'], fit['upsilon'])
    return dict(parent=f'orblib_{key}.npz', penalty=fit['penalty'], upsilon=fit['upsilon'],
                weights_digest=b.array_digest(fit['weights']),
                components=[float(Pa[:-2].sum()), float(Pa[-2]), float(Pa[-1])])


def test_lambda_reaches_subsample_and_full_solves_and_lambda1_is_the_archived_fit():
    mats = library()
    ds = datasets(mats)
    mod, calls = model()
    plain = b.checked_fit(mod, mats, ds, {})
    calls.clear()
    one = r.refit(mod, mats, ds, 1.)
    assert (one['penalty'], one['upsilon'], one['weights_digest']) == \
        (plain['penalty'], plain['upsilon'], b.array_digest(plain['weights']))
    calls.clear()
    res = r.refit(mod, mats, ds, .3)
    probes, final = [c for c in calls if not c['details']], [c for c in calls if c['details']]
    assert len(final) == 1 and final[0]['n'] == N and np.all(final[0]['reg'] == 2*.3*N)
    assert probes and {c['n'] for c in probes} == {1000} and all(np.all(c['reg'] == 2*.3*1000) for c in probes)
    assert res['xpenq'] == {'1000': 2*.3*1000, '4000': 2*.3*N} and res['probes'] == len(probes)
    assert res['penalty'] != one['penalty'] and res['upsilon'] != one['upsilon']
    neff = [r.refit(mod, mats, ds, lam)['n_eff'] for lam in (.1, 1., 10.)]
    assert neff[0] < neff[1] < neff[2] <= N


def test_xpenq_check_rejects_an_unscaled_branch():
    mod, _ = model()
    good = {(1000, 2*3.*1000), (N, 2*3.*N)}
    assert r.check_xpenq(good, mod, N, 3.) == {'1000': 6000., '4000': 24000.}
    for bad in ({(1000, 2000.), (N, 2*3.*N)}, {(N, 2*3.*N)}):
        with pytest.raises(ValueError, match='xpenq'):
            r.check_xpenq(bad, mod, N, 3.)


def test_control_is_one_full_solve_at_archived_upsilon_with_the_fit_inputs():
    mats = library()
    ds = datasets(mats)
    mod, calls = model()
    row = history_row(mod, mats, ds)
    final = [c for c in calls if c['details']][-1]
    calls.clear()
    rec = r.control(mod, mats, ds, row)
    assert len(calls) == 1 and calls[0]['details'] and calls[0]['ups'] == row['upsilon'] and rec['probes'] == 0
    assert calls[0]['mult'] == final['mult'] and np.array_equal(calls[0]['reg'], final['reg'])
    assert all(np.array_equal(a, c) for a, c in zip(calls[0]['rhs'] + calls[0]['pen_cons'],
                                                     final['rhs'] + final['pen_cons']))
    r.check_control(rec, row)
    assert rec['xpenq'] == {'4000': 2.*N} and rec['upsilon_at_bound'] is None
    for change in (dict(penalty=row['penalty']+2e-8), dict(weights_digest='0'*64),
                   dict(components=[row['components'][0]+1e-6, *row['components'][1:]])):
        with pytest.raises(ValueError, match='control'):
            r.check_control(rec, dict(row, **change))


def test_residuals_are_signed_model_minus_target_in_fixed_order_and_sum_to_getpenalty():
    mats = library()
    ds = datasets(mats)
    w = weights_for(N, 2.*N)
    raw = w @ mats[1]
    k = ds[1]
    gh = k.getGHMoments(raw, .7)
    k.ghm_val = gh.copy()
    k.ghm_val[2, 0] -= .03                     # model V above target in aperture 3
    k.ghm_val[25, 3] += .02                    # model h4 below target in the ring
    k.aperture_mass = raw.reshape(NA, -1) @ k.response.integrals
    k.aperture_mass[24] *= .9                  # model mass above target in aperture 25
    Z, Pa, ref = r.residuals(k, mats[1], w, .7)
    assert Z.shape == (26, 7) and r.COMPONENTS[0] == 'V' and r.COMPONENTS[-1] == 'mass'
    assert Z[2, 0] == pytest.approx(3.) and Z[25, 3] == pytest.approx(-2.) and Z[24, 6] > 0
    assert np.count_nonzero(np.abs(Z) > 1e-6) == 3
    assert np.allclose(Pa, (Z*Z).sum(axis=1)) and np.isclose(Pa.sum(), k.getPenalty(raw, .7).sum())
    assert ref[-1] == pytest.approx(Z[24, 6]**2)       # getPenalty's leading mass term moved last
    k.offset = 1e-3
    with pytest.raises(ValueError, match='getPenalty'):
        r.residuals(k, mats[1], w, .7)


def setup_run(tmp_path, fail_lambda=None, lambdas=(1., .1, 3.)):
    mats = library()
    ds = datasets(mats)
    mod, calls = model(fail_lambda)
    row = history_row(model()[0], mats, ds)
    manifest = dict(lambdas=list(lambdas), num_orbits=N, models=dict(k1=dict(ref=row, origin='compact',
                                                                               params=dict(Q=.26))))
    out = tmp_path/'run'
    (out/'pairs').mkdir(parents=True)
    loads = []
    load = lambda: loads.append(1) or mats
    go = lambda done: r.run_model('k1', row, load, mod, ds, list(lambdas), out, rl.digest(manifest), done)
    return go, out, manifest, loads, row


def test_failed_refit_is_recorded_and_resume_skips_only_verified_pairs(tmp_path):
    go, out, manifest, loads, _ = setup_run(tmp_path, fail_lambda=3.)
    recs = go({})
    assert [x['status'] for x in recs] == ['ok', 'ok', 'failed'] and 'synthetic' in recs[2]['error']
    assert sorted(p.name for p in (out/'pairs').iterdir()) == \
        ['k1_lambda0.1.json', 'k1_lambda1.json', 'k1_lambda3.json']
    done = r.read_pairs(out, manifest)
    assert set(done) == {('k1', 1.), ('k1', .1), ('k1', 3.)} and done['k1', 3.]['penalty'] is None
    go(done)                                   # everything recorded: no new pair, no overwrite
    assert len(loads) == 2 and len(list((out/'pairs').iterdir())) == 3
    with pytest.raises(FileExistsError):
        r.publish(out/'pairs'/'k1_lambda1.json', dict(x=1))
    (out/'pairs'/'k1_lambda3.json').unlink()
    (out/'pairs'/'.half.tmp').write_text('{')  # interrupted write leftover is ignored
    again = go(r.read_pairs(out, manifest))
    assert again[2]['status'] == 'failed' and len(list((out/'pairs').glob('*.json'))) == 3


def test_resume_refuses_tampered_foreign_or_orphan_pairs(tmp_path):
    go, out, manifest, _, _ = setup_run(tmp_path)
    go({})
    path = out/'pairs'/'k1_lambda0.1.json'
    rec = json.loads(path.read_text())
    for change, why in ((dict(penalty=rec['penalty']+1.), 'inconsistent'), (dict(manifest_sha256='x'), 'foreign')):
        path.write_text(json.dumps(dict(rec, **change)))
        with pytest.raises(ValueError, match=why):
            r.read_pairs(out, manifest)
    path.write_text(json.dumps(rec))
    (out/'pairs'/'k1_lambda1.json').unlink()
    with pytest.raises(ValueError, match='without its control'):
        r.read_pairs(out, manifest)
    (out/'pairs'/'k9_lambda1.json').write_text('{}')
    with pytest.raises(ValueError, match='unknown'):
        r.read_pairs(out, manifest)


def test_control_mismatch_stops_before_any_refit(tmp_path):
    go, out, manifest, _, row = setup_run(tmp_path)
    row['upsilon'] += 1e-3
    with pytest.raises(ValueError, match='control'):
        go({})
    assert list((out/'pairs').iterdir()) == []


def test_selection_and_pilot_keys():
    hist = {k: dict(penalty=p, sources=[f'/a/orblib_ghcheck/{o}/x.npz']) for k, p, o in
            (('c1', 10., 'localsearch_compact_1'), ('q5', 11.5, 'qprofile/Q050'), ('c2', 14., 'localsearch_compact_1'),
             ('s1', 15., 'localsearch_nearsph_1'), ('far', 60., 'qprofile/Q050'))}
    p0, keep, drop = r.select(hist, 5.)
    assert p0 == 10. and list(keep) == ['c1', 'q5', 'c2', 's1'] and drop == dict(far=dict(delta_p=50., origin='Q050'))
    assert len(r.select(hist, None)[1]) == 5
    models = {k: dict(origin=r.va.origin(row), delta_p=row['penalty']-p0) for k, row in keep.items()}
    assert r.pilot_keys(models) == ['c1', 'q5', 's1']
    assert r.parse_lambdas('1,0.1,0.3,3,10') == [1., .1, .3, 3., 10.]
    for bad in ('0.1,1', '1,1', '1,-2'):
        with pytest.raises(Exception):
            r.parse_lambdas(bad)


def test_summary_ranks_contrasts_and_fixed_pair_decomposition():
    lams = [1., .1]
    meta = dict(c=dict(origin='compact', params=dict(Q=.26, gh=.1, rh=4., rho0=60., alpha=1.)),
                q=dict(origin='Q050', params=dict(Q=.5, gh=.1, rh=4., rho0=60., alpha=1.)),
                bad=dict(origin='compact', params=dict(Q=.3, gh=.1, rh=4., rho0=60., alpha=1.)))
    manifest = dict(lambdas=lams, models=meta, selection=dict(rule='P - P_min <= 5', max_delta_p=5.),
                    compact_rule='Q < 0.375')

    def pair(P, U, a, m, x):
        Z = np.zeros((26, 7))
        Z[a, m] = x
        Z[0, 0] = np.sqrt(P - x*x)
        return dict(status='ok', penalty=P, upsilon=U, n_eff=100., upsilon_at_bound=None, residuals=Z.tolist())
    pairs = {('c', 1.): pair(20., .75, 25, 3, 1.), ('c', .1): pair(19., .78, 25, 3, 1.),
             ('q', 1.): pair(21., .70, 25, 3, 2.), ('q', .1): pair(18.5, .72, 25, 3, 1.),
             ('bad', 1.): pair(19.9, .7, 0, 1, 0.), ('bad', .1): dict(status='failed', penalty=None)}
    s, arrays = r.summarize(manifest, pairs)
    assert s['models_complete'] == 2 and s['failed_pairs'] == [['bad', .1]]
    assert [c['best'] for c in s['per_lambda']] == ['c', 'q'] and s['per_lambda'][1]['rank_of_lambda1_best'] == 2
    assert s['contrasts']['Q050-compact'] == {'1': 1., '0.1': -.5}
    d = s['decomposition']['Q050-compact']
    assert d['pair'] == ['q', 'c'] and d['per_lambda']['0.1']['change'] == pytest.approx(-1.5)
    assert d['per_lambda']['0.1']['change_by_component']['h4'] == pytest.approx(-3.)
    assert d['per_lambda']['0.1']['change_by_aperture_group']['26'] == pytest.approx(-3.)
    assert d['per_lambda']['0.1']['top_cells'][0] == dict(aperture=26, component='h4', change=pytest.approx(-3.))
    assert s['cut_check'] == dict(reference='c', max_gap_reduction=pytest.approx(1.5), model='q', lam=.1,
                                  threshold=2.5, ok=True)
    assert arrays['residuals'].shape == (2, 2, 26, 7)
    json.dumps(s, allow_nan=False)
    assert 'Q050-compact fixed pair q - c' in r.summary_text(s)


def test_pilot_gate_needs_every_pilot_pair_ok_and_the_cut_check():
    meta = dict(c=dict(origin='compact', params=dict(Q=.26, gh=.1, rh=4., rho0=60., alpha=1.)),
                q=dict(origin='Q050', params=dict(Q=.5, gh=.1, rh=4., rho0=60., alpha=1.)),
                rest=dict(origin='compact', params=dict(Q=.3, gh=.1, rh=4., rho0=60., alpha=1.)))
    manifest = dict(lambdas=[1., .1], models=meta, pilot=['c', 'q'], compact_rule='Q < 0.375',
                    selection=dict(rule='P - P_min <= 5', max_delta_p=5.))

    def pair(P):
        Z = np.zeros((26, 7))
        Z[0, 0] = np.sqrt(P)
        return dict(status='ok', penalty=P, upsilon=.7, n_eff=10., upsilon_at_bound=None, residuals=Z.tolist())
    pairs = {('c', 1.): pair(20.), ('c', .1): pair(19.), ('q', 1.): pair(21.), ('q', .1): pair(19.5)}
    why, s = r.pilot_gate(manifest, pairs)
    assert why == [] and s['models_complete'] == 2      # the non-pilot model is not required
    assert 'missing' in r.pilot_gate(manifest, {k: p for k, p in pairs.items() if k != ('q', .1)})[0][0]
    assert 'failed' in r.pilot_gate(manifest, {**pairs, ('q', .1): dict(status='failed')})[0][0]
    why, _ = r.pilot_gate(manifest, {**pairs, ('q', .1): pair(15.)})      # gap shrinks by 3 > 2.5
    assert why and 'cut check' in why[0]


def test_float32_gh_control_matches_archive_and_survives_json_resume(tmp_path):
    """Real GH outputs are float32; the original synthetic fixture was all float64."""
    mats = library()
    ds = datasets(mats)[1]
    rng = np.random.default_rng(53)
    gh = rng.normal(size=(26, 6)).astype(np.float32)
    ds.ghm_val = rng.normal(size=(26, 6)).astype(np.float32)
    ds.ghm_err = rng.uniform(.2, 1., size=(26, 6)).astype(np.float32)
    ds.getGHMoments = lambda raw, ups: gh
    mod, _ = model()
    w = weights_for(N, 2. * N)
    ups = .7
    archive = b.observables(ds, mats[1], w, ups)
    rec = r.record(mod, ds, mats[1], w, ups, archive['kinematic'], N)
    assert rec['components'] == archive['by_group']
    ref = dict(parent='orblib_k1.npz', upsilon=ups, penalty=archive['kinematic'],
               weights_digest=b.array_digest(w), components=archive['by_group'])
    r.check_control(rec, ref)
    # Reproduce the bug: casting GH to float64 before squaring changes aggregates.
    promoted = (np.asarray(rec['residuals'])**2).sum(axis=1)
    assert abs(promoted[:24].sum() - rec['components'][0]) > 1e-8
    manifest = dict(lambdas=[1.], num_orbits=N, models=dict(k1=dict(ref=ref)))
    rec.update(schema=r.SCHEMA, manifest_sha256=rl.digest(manifest), key='k1', lam=1.)
    (tmp_path/'pairs').mkdir()
    r.publish(r.pair_path(tmp_path, 'k1', 1.), rec)
    assert r.read_pairs(tmp_path, manifest)['k1', 1.]['components'] == archive['by_group']
    rec['aperture_penalty'][0] += .1
    with pytest.raises(ValueError, match='inconsistent'):
        r.check_pair(rec, manifest, rl.digest(manifest), 'k1', 1.)
