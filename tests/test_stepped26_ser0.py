"""Archived ser0 harness and benchmark sources: SHA pin, implicit alpha, parents copy; no AGAMA."""
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'py'))
import run_stepped26_ser0 as b0


def test_archived_harness_is_sha_pinned(monkeypatch):
    b0.harness_file.cache_clear()
    path = b0.harness_file()
    assert b0.b.file_digest(path) == b0.HARNESS_SHA256 and "scaleRst  =  sc*16.4/60" in path.read_text()
    b0.harness_file.cache_clear()
    monkeypatch.setattr(b0.subprocess, 'run', lambda *a, **kw: NS(stdout=b'changed'))
    with pytest.raises(ValueError, match='different SHA-256'):
        b0.harness_file()
    b0.harness_file.cache_clear()


def library(path, params, **extra):
    scalars = dict(incl=90., double=0, n_bin=109, ser_id=0, numOrbits=2, trajsize=0, intTime=200.,
                   degree=2, ghorder=6, dsym_code=321)
    np.savez(path, **{k: np.float64(v) for k, v in params.items()}, **scalars, **extra,
             gridv=np.arange(3.), matrix_dens=np.zeros((2, 3)), matrix_kinem=np.zeros((2, 50)),
             ic=np.zeros((2, 6)), inttime=np.ones(2))


@pytest.fixture
def setup(tmp_path):
    mod = NS(incl=90., VELOCITY_ERRORS='mixture', GEOM_HASH='g', HISTORY_ID='h_ser0', numOrbits=2,
             datasets=[NS(target=[0]*3), NS(kernel_hash='k', num_bsplines=2)], alphah=2.0, DSYM_CODE=321,
             DOUBLE=0, N_BIN=109, SER_ID=0, intTime=100., degree=2, ghorder=6, gridv=np.arange(3.),
             orblib_key=lambda **kw: (f"lib_{'alpha' in kw}_{kw['Q']}.npz",))
    origin, parents = tmp_path/'report_libs', tmp_path/'parents'
    origin.mkdir()
    (parents/'a').mkdir(parents=True)
    pts = dict(compact=dict(Q=.27, gh=.0004, rh=2.6, rho0=91.), nearsph=dict(Q=.99, gh=0., rh=29.9, rho0=36., alpha=2.9))
    report = dict(status='ok', incl=90., args=dict(subsample_seed=b0.b.SUBSEED),
                  variants={b0.b.VARIANT: dict(geom_hash='g', history_id='h_ser0', kernel_hash='k')},
                  control=dict(variant=b0.b.VARIANT, ic_seed=42, int_time=200., mode='mixture',
                               points={n: dict(penalty=1., upsilon=.5) for n in pts}), points={})
    for name, p in pts.items():
        path = origin/mod.orblib_key(**p)[0]
        library(path, p)
        shutil.copy(path, parents/'a'/path.name)
        report['points'][name] = dict(params=dict(p, alpha=p.get('alpha', 2.0)), seed=42, source=name,
                                      runs={'T200_s42': dict(control='ok', ic=dict(ic_identical=True,
                                                                                    ic_library=str(path)))})
    return NS(mod=mod, report=report, parents=parents, origin=origin, pts=pts)


def test_sources_implicit_alpha_and_parents_copy(setup):
    points = b0.sources(setup.report, setup.mod, setup.parents)
    assert points['compact']['alpha_implicit'] and not points['nearsph']['alpha_implicit']
    assert points['compact']['params']['alpha'] == 2.0 and points['compact']['path'].parent == setup.parents/'a'
    assert points['compact']['path'].name == 'lib_False_0.27.npz'


def test_sources_refuse_changed_copy_and_20p1_libraries(setup):
    copy = setup.parents/'a'/'lib_True_0.99.npz'
    copy.write_bytes(copy.read_bytes() + b'\0')
    with pytest.raises(ValueError, match='no identical copy'):
        b0.sources(setup.report, setup.mod, setup.parents)
    library(setup.origin/'lib_True_0.99.npz', setup.pts['nearsph'], sersic_re_arcmin=20.1)
    with pytest.raises(ValueError, match='incompatible archive metadata'):
        b0.sources(setup.report, setup.mod, setup.parents)
