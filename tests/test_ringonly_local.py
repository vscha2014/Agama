"""Local ring batch: exercise two-phase publication and restart without orbit integration."""
import contextlib
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'py'))
import run_ringonly_local as r


@pytest.fixture
def batch(tmp_path, monkeypatch):
    root, artifacts, out = (tmp_path/k for k in ('parents', 'bench', 'out'))
    root.mkdir()
    artifacts.mkdir()
    calls = []
    ring = np.array([[1., 2.], [3., 4.]], dtype='<f4')
    gates = []
    def sample(n, potential):
        gates.append(potential.i)
        return np.full((n, 6), float(potential.i)), None
    mod = NS(numOrbits=2, incl=90., GEOM_HASH='old', SER_ID=1, POT_TAG='_l24n184',
             gridv=np.arange(3), datasets=[None, NS(num_bsplines=2)], densityStars=NS(sample=sample))
    ctx = NS(mod=mod, g=NS(digest='geo', signs=[1]), scheme='scheme', refs={}, target='ring target',
             tag=r.TAG)
    params = dict(Q=.4, gh=.1, rh=3., rho0=40., alpha=1.1)
    points = {}
    for i in range(4):
        path = root/f'orblib_{i}.npz'
        np.savez(path, ic=np.full((2, 6), float(i)), inttime=np.array([200., 400.]))
        point = dict(path=path, params={**params, 'Q': .4+.1*i}, stamps={str(path): r.stamp(path)},
                     alpha_implicit=False)
        points[path.name] = point
        if i < 2:
            side = artifacts/f'control{i}.npz'
            _, _, binding = r.inputs(point, ctx)
            r.b.save_delta(side, ring, binding)
            ctx.refs[path.name] = dict(source=path, path=side, sha256=r.b.file_digest(side),
                                       fit=dict(upsilon=.7, penalty=3.))

    def orbit(**kw):
        assert kw['targets'] == [ctx.target]
        assert np.all(kw['ic'] == kw['ic'][0, 0]) and list(kw['time']) == [200., 400.]
        assert kw['potential'].i == int(kw['ic'][0, 0])   # the gated potential is integrated
        calls.append(('orbit', int(kw['ic'][0, 0])))
        return [ring.copy()]

    mod.agama = NS(setRandomSeed=lambda _: None, setNumThreads=lambda _: contextlib.nullcontext(), orbit=orbit)
    mod.fold_losvd = lambda m, n, signs: m
    monkeypatch.setattr(r.b, 'potential', lambda mod, p: NS(
        i=round((p['Q']-.4)/.1), Tcirc=lambda ic: np.array([1., 2.])))
    def joint(point, ctx, arr, clocks):
        np.testing.assert_array_equal(ring, arr)
        calls.append(('fit', point['path'].stem))
        return dict(upsilon=.7, penalty=3., weights_digest='weights', probes=8)

    monkeypatch.setattr(r, 'prepare', lambda *a: ctx)
    monkeypatch.setattr(r, 'inventory', lambda *a: points)
    monkeypatch.setattr(r, 'joint', joint)
    monkeypatch.setattr(r.os, 'sched_getaffinity', lambda n: set(range(8)))
    monkeypatch.setattr(r.shutil, 'disk_usage', lambda p: NS(free=80*r.GIB))
    state = NS(scheme='ser1')
    def run(apply=False, resume=False, limit=None, old_control=()):
        r.run(NS(parents=root, artifacts=artifacts, output=out, expected_parents=4, scheme=state.scheme,
                 apply=apply, dry_run=not apply, resume=resume, limit=limit, old_control=list(old_control)))
    def rows():
        tag = r.PROFILES[state.scheme].tag
        with contextlib.closing(sqlite3.connect(out/(tag+'.sqlite'))) as db:
            return db.execute('SELECT parent,upsilon,penalty,alpha,alpha_implicit FROM fits '
                              'ORDER BY parent').fetchall()
    return NS(run=run, rows=rows, calls=calls, ctx=ctx, points=points, out=out, joint=joint, gates=gates,
              state=state, root=root)


def test_dry_pilot_resume_and_repeat(batch):
    batch.run()
    assert not batch.out.exists() and not batch.calls and batch.gates == [0, 1, 2, 3]
    batch.run(apply=True, limit=1)
    assert len(batch.rows()) == 3 and len(list(batch.out.glob('ringdelta_*.npz'))) == 1
    assert batch.calls[:2] == [('fit', 'orblib_0'), ('fit', 'orblib_1')]
    batch.run(apply=True, resume=True)
    rows = batch.rows()
    assert len(rows) == 4 and all(row[1:] == (.7, 3., 1.1, 0) for row in rows)
    batch.run(apply=True, resume=True)
    assert batch.rows() == rows and [i for op, i in batch.calls if op == 'orbit'] == [2, 3]
    # Each parent is gated once per invocation until its joint row exists, never afterwards.
    assert batch.gates == [0, 1, 2, 3] + [0, 1, 2] + [3]


def test_ic_gate_mismatch_stops_before_integration(batch):
    with np.load(batch.points['orblib_2.npz']['path']) as z:
        ic, times = z['ic'].copy(), z['inttime'].copy()
    ic[1, 3] = np.nextafter(ic[1, 3], 1)
    np.savez(batch.points['orblib_2.npz']['path'], ic=ic, inttime=times)
    batch.points['orblib_2.npz']['stamps'] = {str(p): r.stamp(Path(p)) for p in batch.points['orblib_2.npz']['stamps']}
    with pytest.raises(ValueError, match='IC gate rows'):
        batch.run()
    with pytest.raises(ValueError, match='IC gate rows'):
        batch.run(apply=True, limit=1)
    assert len(batch.rows()) == 2 and not any(op == 'orbit' for op, _ in batch.calls)


def test_ser0_profile_tags_store_and_alpha_implicit(batch):
    batch.state.scheme = 'ser0'
    batch.ctx.tag = r.PROFILES['ser0'].tag
    point = batch.points['orblib_3.npz']
    point['params']['alpha'], point['alpha_implicit'] = 2., True
    batch.run(apply=True, limit=1)
    batch.run(apply=True, resume=True)
    assert (batch.out/(r.PROFILES['ser0'].tag+'.sqlite')).is_file()
    assert not (batch.out/(r.TAG+'.sqlite')).exists()
    assert batch.rows()[-1] == ('orblib_3.npz', .7, 3., 2., 1)


def test_old_control_replays_inventory_copy(batch, monkeypatch, tmp_path):
    state = tmp_path/'search_state.json'
    params = batch.points['orblib_2.npz']['params']
    state.write_text(r.json.dumps(dict(evaluations=[dict(id=84, status='ok', seed=42, params=params,
        library=dict(name='orblib_2.npz'), penalty=21.5, upsilon=.75)])))
    seen = []
    def control(mod, point):
        seen.append((point['path'].name, point['ref']))
        return dict(penalty=21.5, upsilon=.75), {}
    monkeypatch.setattr(r.b, 'control', control)
    batch.run(old_control=[f'{state}:84'])
    assert seen == [('orblib_2.npz', dict(penalty=21.5, upsilon=.75))]
    params['rh'] += 1
    with pytest.raises(ValueError, match='not in inventory'):
        batch.run(old_control=[f'{state}:84'])


def test_failed_solve_resumes_from_published_delta(batch, monkeypatch):
    def fail(point, *args):
        if point['path'].name not in batch.ctx.refs:
            raise ValueError('solver failed')
        return batch.joint(point, *args)
    monkeypatch.setattr(r, 'joint', fail)
    with pytest.raises(ValueError, match='solver failed'):
        batch.run(apply=True, limit=1)
    assert len(batch.rows()) == 2
    side, = batch.out.glob('ringdelta_*.npz')
    original = r.stamp(side)
    monkeypatch.setattr(r, 'joint', batch.joint)
    batch.run(apply=True, resume=True, limit=1)
    assert len(batch.rows()) == 3 and r.stamp(side) == original
    assert [i for op, i in batch.calls if op == 'orbit'] == [2]


def test_control_failure_prevents_new_integrations(batch):
    next(iter(batch.ctx.refs.values()))['fit']['penalty'] += .1
    with pytest.raises(ValueError, match='benchmark control failed'):
        batch.run(apply=True, limit=1)
    assert batch.rows() == [] and not any(op == 'orbit' for op, _ in batch.calls)


def test_wrong_existing_delta_is_not_overwritten(batch):
    batch.run(apply=True, limit=1)
    side, = batch.out.glob('ringdelta_*.npz')
    side.write_bytes(next(iter(batch.ctx.refs.values()))['path'].read_bytes())
    before = r.stamp(side)
    with pytest.raises(ValueError, match='not bound'):
        batch.run(apply=True, resume=True)
    assert r.stamp(side) == before and len(batch.rows()) == 3


def test_low_disk_fails_before_writing(batch, monkeypatch):
    monkeypatch.setattr(r.shutil, 'disk_usage', lambda _: NS(free=r.FLOOR))
    with pytest.raises(ValueError, match='GiB free'):
        batch.run(apply=True, limit=1)
    assert not batch.out.exists() and not batch.calls


def test_conflicting_parent_copies_fail_before_work(tmp_path):
    for i in range(2):
        d = tmp_path/str(i)
        d.mkdir()
        (d/r.PARENT_GLOB.replace('*', 'deadbeef10')).write_bytes(bytes([i]))
    with pytest.raises(ValueError, match='conflicting parent copies'):
        r.inventory(tmp_path, None, 1)
