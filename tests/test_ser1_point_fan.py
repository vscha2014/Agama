"""Point fan routing, trajectory replay, fail-closed gates and launcher; no AGAMA."""
import json
import os
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'py'))
import run_ser1_point_fan as fan
import test_regul_ser0 as fixture


def view(i):
    beta = np.deg2rad(i)
    def sky_target(sample):
        xv, mass = sample
        y = np.cos(beta)*xv[:, 1] + np.sin(beta)*xv[:, 2]
        vlos = -np.sin(beta)*xv[:, 4] + np.cos(beta)*xv[:, 5]
        return np.array([mass @ y, mass @ vlos])
    ds = [NS(target=lambda sample: np.array([sum(sample[1])])), NS(target=sky_target, fold_matrix=lambda x: x)]
    return NS(mod=NS(incl=i, datasets=ds, agama=NS(setNumThreads=lambda _: nullcontext()),
                     fold_losvd=lambda x, *args: x), ring=sky_target, g=NS(signs=[1]))


def test_replay_rotates_intrinsic_phase_points_and_uses_time_weights():
    t = np.array([[0., 1., 4.]])
    xv = np.zeros((1, 3, 6))
    xv[0, :, 1:3] = [[0, 1], [1, 3], [4, 9]]
    xv[0, :, 4:6] = [1, 2]
    for step in (1, 2):
        den, kin = fan.project(view(90), t, xv, step)
        np.testing.assert_allclose(den, [[1.]])
        np.testing.assert_allclose(kin, [[5., -1., 5., -1.]])
        _, kin = fan.project(view(0), t, xv, step)
        np.testing.assert_allclose(kin, [[2., 2., 2., 2.]])
    with pytest.raises(ValueError, match='timestamps'):
        fan.weights([0., .4, .4])


def test_only_one_control_and_no_fictitious_projections():
    plans = fan.expected(dict(r_fit=20))
    assert len(plans) == 2058 and sum(fan.use_control(*p) for p in plans.values()) == 1
    for k, i, r, lam in plans.values():
        p = fan.spec(k, i)
        assert p['i_constraints'] == p['i_requested'] == i
        assert p['i_projection'] == (90 if k == 'A' else i)
        assert p['i_orbit'] == (i if k == 'C' else 90)
    assert 'C90_r0_L1' not in plans


def test_sealed_chunks_resume_refuses_changed_input_and_missing_data(tmp_path, monkeypatch):
    (tmp_path/'trajectories').mkdir()
    calls = []
    def fake_integrate(w, pot, ic, duration, intervals):
        calls.append(1)
        return [], np.array([np.linspace(0, d, intervals+1) for d in duration]), np.repeat(ic[:, None], intervals+1, 1)
    monkeypatch.setattr(fan, 'integrate', fake_integrate)
    monkeypatch.setattr(fan, 'ensure_space', lambda *a: None)
    state = None, np.arange(18.).reshape(3, 6), np.full(3, 2.)
    m = dict(intervals=2, num_orbits=3)
    a = fan.trajectory(tmp_path, 70, None, state, m, 'manifest')
    assert a == fan.trajectory(tmp_path, 70, None, state, m, 'manifest') and calls == [1]
    with pytest.raises(ValueError, match='binding'):
        fan.trajectory(tmp_path, 70, None, (None, state[1][::-1], state[2]), m, 'manifest')
    fan.chunk_path(tmp_path, 70, 0).unlink()
    with pytest.raises(ValueError, match='missing sealed'):
        fan.trajectory(tmp_path, 70, None, state, m, 'manifest')
    assert calls == [1]


def test_chain_failed_pilot_never_enters_full_run(tmp_path, monkeypatch):
    for sub in ('fits', 'observations'):
        (tmp_path/sub).mkdir()
    m = dict(num_orbits=5, intervals=2, parent={'upsilon': .7, 'penalty': 2., 'weights_digest': 'w',
             'components': [1., .5, .5], 'parent': 'archive'}, r_fit=1)
    views = {i: NS(sky='same') for i in fan.ANGLES}
    monkeypatch.setattr(fan, 'archive_mats', lambda *args: 'archive')
    monkeypatch.setattr(fan, 'observation', lambda *args: (None, 'oid', 'vel'))
    monkeypatch.setattr(fan, 'initial', lambda *args: None)
    calls = []
    def fitted(w, ds, mats, lam, control):
        calls.append((mats, lam, control))
        return dict(status='ok', **m['parent'])
    monkeypatch.setattr(fan, 'fitted', fitted)
    def pilot(out, m, mh, sources, orbit, state, dispatch):
        report = {k: dict(fits={v: dict(dP=.051, dU=0, max_abs_dz=0) for v in ('1', '0.03', '30')})
                  for k in ('coarse', 'fine')}
        return dict(manifest=mh, cases={k: report for k in sources})
    monkeypatch.setattr(fan, 'pilot_group', pilot)
    monkeypatch.setattr(fan, 'trajectory', lambda *a: pytest.fail('computed full library after failed gate'))
    with pytest.raises(ValueError, match='projection gate'):
        fan.run(tmp_path, m, m['parent'], dict(params={}, path='parent'), None, views, False)
    assert calls == [('archive', 1., m['parent'])] and (tmp_path/'pilot.json').is_file()
    f = tmp_path/'pilot.json'
    corrupt = json.loads(f.read_text())
    corrupt['data']['cases']['C70']['fine']['fits']['1']['dP'] = 0
    f.write_text(json.dumps(corrupt))
    with pytest.raises(ValueError, match='checksum'):
        fan.gate(tmp_path, m)


def test_launcher_resolves_relative_dir_before_cd_without_launching(tmp_path):
    fake = tmp_path/'taskset'
    fake.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    fake.chmod(0o700)
    run = subprocess.run(['bash', str(fan.LOGS/'launch_ser1_point_fan.sh'), '--dry-run', 'logs/pointfan_ser1_t'],
        cwd=fan.LOGS.parent, check=True, capture_output=True, text=True,
        env={**os.environ, 'PATH': str(tmp_path)+':'+os.environ['PATH']})
    assert 'preflight\n'+str(fan.LOGS/'pointfan_ser1_t')+'\n' in run.stdout
    assert '--workers\n8\n' in run.stdout


def fake_fit_view():
    mod, _ = fixture.model()
    mod.incl, mod.agama = 90, NS(setNumThreads=lambda _: nullcontext())
    den, ds = fixture.datasets(fixture.library())
    ds.num_cons, ds.num_bsplines, ds.mod_degree = 6, fixture.NB, 2
    ds.mod_gridv, ds.ghbasis, ds.response.kernels = np.arange(fixture.NB), np.zeros((26, 3)), ()
    mod.datasets = [den, ds]
    return NS(mod=mod, ds=ds)


def setup_synthetic():
    # This initializer runs in fresh spawn interpreters; no inherited mock state.
    fit_view = fake_fit_view()
    fan.b.VelocityResponse = lambda *args: fixture.Response()
    fan.worker_view = lambda i: fit_view if i == 90 else view(i)


def pinned_worker(_):
    time.sleep(.15)
    return os.getpid(), tuple(os.sched_getaffinity(0))


def test_spawn_projects_into_disjoint_rows_and_shares_readonly_fits(tmp_path):
    (tmp_path/'trajectories').mkdir()
    n = fan.CHUNK+3
    t = np.tile([0., 1., 4.], (n, 1))
    xv = np.random.default_rng(3).normal(size=(n, 3, 6))
    for start in range(0, n, fan.CHUNK):
        stop = min(n, start+fan.CHUNK)
        np.savez(fan.chunk_path(tmp_path, 90, start), orbit_id=np.arange(start, stop),
                 t=t[start:stop], xv=xv[start:stop])
    w = view(70)
    w.mod.datasets[0].target = SizedTarget(w.mod.datasets[0].target)
    w.ds = NS(num_aper=2, num_bsplines=2)
    serial = fan.project(w, t, xv)
    fit_view, mats = fake_fit_view(), fixture.library()
    reference = fixture.history_row(fit_view.mod, mats, fit_view.mod.datasets)
    ds = fit_view.ds
    expected = dict(fan.fit_batch([('ctl', (fit_view, ds, mats, 1., reference)),
                                   ('new', (fit_view, ds, mats, .3, None))], None))
    with fan.parallel.workers(2, setup_synthetic) as dispatch:
        pids = dict(v for _, v in dispatch(pinned_worker, range(12)))
        assert len(pids) == len(set(pids.values())) == 2 and all(len(s) == 1 for s in pids.values())
        with fan.projected(tmp_path, 90, w, {'num_orbits': n}, range(0, n, fan.CHUNK), 1, dispatch) as dest:
            with dest.open() as actual:
                for a, e in zip(actual, serial):
                    np.testing.assert_array_equal(a, e.astype(np.float32))
        with fan.supply(mats, dispatch) as shared:
            with shared.open() as attached:
                assert all(not m.flags.writeable for m in attached)
            got = dict(fan.fit_batch([('ctl', (fit_view, ds, shared, 1., reference)),
                                      ('new', (fit_view, ds, shared, .3, None)),
                                      ('bad', (fit_view, ds, shared, 1., dict(reference, penalty=1e9)))], dispatch))
    assert not Path(shared.path).exists() and got['bad']['status'] == 'failed'
    for key in expected:
        assert expected[key]['status'] == got[key]['status'] == 'ok'
        assert {k: v for k, v in got[key].items() if k != 'times'} == {
            k: v for k, v in expected[key].items() if k != 'times'}


class SizedTarget:
    def __init__(self, target):
        self.target = target

    def __call__(self, sample):
        return self.target(sample)

    def __len__(self):
        return 1


def test_full_gate_before_perturbed_parallel_jobs_on_resume(tmp_path, monkeypatch):
    # Resume with all A fits and a partially populated B90 gate. Force one of
    # the remaining B90 controls to fail, returning results in reverse order.
    (tmp_path/'fits').mkdir()
    ref = dict(upsilon=.7, penalty=2., weights_digest='w', components=[1., .5, .5])
    row = dict(ref, parent='archive')
    rec = dict(ref, status='ok')
    m = dict(parent=row, r_fit=1, num_orbits=4)
    rows = {fan.name('A', 90, r, lam): rec for r in (0, 1) for lam in fan.LAM}
    rows[fan.name('B', 90, 0, 1.)] = rec
    fan.put(tmp_path/'pilot.json', {})
    monkeypatch.setattr(fan, 'read_fits', lambda *args: rows.copy())
    monkeypatch.setattr(fan, 'gate', lambda *args: None)
    monkeypatch.setattr(fan, 'initial', lambda *args: None)
    monkeypatch.setattr(fan, 'trajectory', lambda *args: 'digest')
    monkeypatch.setattr(fan, 'projected', lambda *args: nullcontext('projected'))
    monkeypatch.setattr(fan, 'observation', lambda *args: (None, 'obs', 'vel'))
    submitted = []
    def reversed_fits(jobs, dispatch):
        for key, (_, _, mats, lam, _) in reversed(list(jobs)):
            submitted.append(key)
            yield key, dict(rec, penalty=2.1 if mats == 'projected' and lam == 30 else 2.)
    monkeypatch.setattr(fan, 'fit_batch', reversed_fits)
    with pytest.raises(ValueError, match='full 90-degree replay'):
        fan._run(tmp_path, m, row, dict(params={}, path='parent'), {90: NS(ds=None, sky='same')},
                 False, 'archive', object())
    assert submitted[0] == 'control'
    assert set(submitted[1:]) == {fan.name('B', 90, 0, lam) for lam in fan.LAM if lam != 1}
    assert sorted(submitted[1:]) == sorted(p.stem for p in (tmp_path/'fits').glob('*.json'))
