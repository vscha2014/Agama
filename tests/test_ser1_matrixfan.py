"""Exercise native block routing/checkpoints and fit publication without AGAMA."""
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'py'))
import run_ser1_matrixfan as mf


def test_native_group_recovers_only_uncommitted_block_and_checks_seal(tmp_path,monkeypatch):
    calls = []
    stop = [True]
    def orbit(ic, targets, **kw):
        assert 'trajsize' not in kw
        assert targets == [(1,), (90,), (-90,), (70,), (-70,)]
        calls.append(int(ic[0,0]))
        if stop[0] and ic[0,0] == 2:
            raise ValueError('interrupted')
        return [(ic[:,:1]+t[0]).astype('f4') for t in targets]
    n = 5
    views = {}
    for i in (90,70):
        den = NS(target=(1,),target_params={'gridr':[1]})
        kin = NS(target=(i,),fold_matrix=lambda a:a)
        views[i] = NS(mod=NS(numOrbits=n,datasets=(den,kin),fold_losvd=lambda r,*a:r,
                             agama=NS(setNumThreads=lambda _:nullcontext(),orbit=orbit)),
                      ds=NS(num_aper=2,num_bsplines=1),ring=(-i,),g=NS(signs=[1]))
    ic = np.arange(n).reshape(n,1)
    archive = [(ic+1).astype('f4'),np.concatenate((ic+90,ic-90),axis=1).astype('f4')]
    state = lambda *args:(None,ic,np.ones(n))
    monkeypatch.setattr(mf.fan,'initial',state)
    monkeypatch.setattr(mf,'BLOCK',2)
    args = tmp_path,'m','B',90,(90,70),views,dict(params={},path=None),archive
    with pytest.raises(ValueError,match='interrupted'):
        mf.matrix_group(*args)
    stop[0] = False
    mats, seal = mf.matrix_group(*args)
    assert calls == [0,2,2,4]
    with mats[70].open() as (den,kin):
        np.testing.assert_equal(den,archive[0])
        np.testing.assert_equal(kin,np.concatenate((ic+70,ic-70),axis=1))
    assert mf.matrix_group(*args)[1] == seal and calls == [0,2,2,4]
    with open(mats[70].path,'r+b') as f:
        f.write(b'bad!')
    with pytest.raises(ValueError,match='sealed'):
        mf.matrix_group(*args)


def test_each_fit_publishes_residuals_and_only_identical_edge_case_is_reused(tmp_path,monkeypatch):
    (tmp_path/'fits').mkdir()
    calls = []
    z = np.arange(26*7,dtype=float).reshape(26,7)-9
    def batch(jobs,_):
        for key,args in jobs:
            calls.append(key)
            yield key, dict(residuals=z.tolist(), aperture_penalty=(z*z).sum(1).tolist(),
                            penalty=float((z*z).sum()),status='ok')
    monkeypatch.setattr(mf.fan,'fit_batch',batch)
    monkeypatch.setattr(mf.fan.reg,'check_control',lambda *a:None)
    monkeypatch.setattr(mf.fan,'LAM',(1.,.03))
    def score(k,sha):
        mf.score(tmp_path,'m',k,90,None,dict(files={'90':sha}),lambda i,r:(None,'obs','v'),
                 None,dict(parent='p'),0,None)
    score('B','a')
    with pytest.raises(ValueError,match='not an identical'):
        score('C','b')
    # Separate run dir for the successful independent control and reuse.
    mf.score(tmp_path,'m','C',70,None,dict(files={'70':'c'}),lambda i,r:(None,'obs','v'),
             None,dict(parent='p'),0,None)
    rec = mf.fan.get(tmp_path/'fits/C70_r0_L1.json')
    np.testing.assert_equal(rec['aperture_component_penalty'],z*z)
    other=tmp_path/'ok'
    (other/'fits').mkdir(parents=True)
    for branch in ('B','C'):
        mf.score(other,'m',branch,90,None,dict(files={'90':'a'}),lambda i,r:(None,'obs','v'),
                 None,dict(parent='p'),0,None)
    rec=mf.fan.get(other/'fits/C90_r0_L1.json')
    assert rec['branch']=='C' and rec['reused_fit']=='B90_r0_L1' and 'C90_r0_L1' not in calls


def test_no_hidden_orbit_reuse_for_separate_dynamics():
    plan=mf.groups('both')
    assert len(plan)==6 and plan[0]==('B',90,(90,85,80,75,70))
    assert plan[1:]==[('C',i,(i,)) for i in (90,85,80,75,70)]
