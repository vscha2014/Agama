"""Velocity-error pilot: catalogue draws, resume rows and paired summary; no AGAMA."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'py'))
import run_velnoise_ser0 as v


def full():
    stars = np.zeros(4, dtype=[('vl', float), ('err_v', float), ('src', int)])
    stars['vl'], stars['err_v'], stars['src'] = [1., 2., 3., 4.], [.1, .2, 0., .4], [2, 0, 3, 1]
    return NS(xy_a2vleP_P21=stars, P21=np.zeros((4, 3)))


def test_catalogue_one_deviate_per_source_and_reproducible():
    f = full()
    zero, d0 = v.catalogue(f, 0, 7)
    np.testing.assert_array_equal(zero.xy_a2vleP_P21['vl'], f.xy_a2vleP_P21['vl'])
    one, d1 = v.catalogue(f, 1, 7)
    z = np.random.Generator(np.random.PCG64(np.random.SeedSequence([7, 1]))).standard_normal(4)
    np.testing.assert_array_equal(one.xy_a2vleP_P21['vl'], [1+.1*z[2], 2+.2*z[0], 3., 4+.4*z[1]])
    assert v.catalogue(f, 1, 7)[1] == d1 != d0 != v.catalogue(f, 2, 7)[1]
    assert np.array_equal(f.xy_a2vleP_P21['vl'], [1., 2., 3., 4.])   # input untouched


def manifest(n=2):
    return dict(catalogues=n, compact=['C1', 'C2'], models={k: dict(key=k*5, params=dict(Q=.3))
                                                             for k in ('C1', 'C2', 'M')})


def test_summary_is_paired_within_catalogue():
    p = {0: dict(C1=1., C2=1.1, M=2.), 1: dict(C1=3., C2=2.9, M=2.5), 2: dict(C1=1., C2=1.2, M=2.)}
    rows = [dict(r=r, role=k, penalty=val, upsilon=.5+.01*r) for r, d in p.items() for k, val in d.items()]
    s = v.summarize(manifest(), rows)
    c = s['contrasts']['M-C1']
    assert (c['unperturbed'], c['negative'], c['n'], c['min']) == (1., 1, 2, -.5)
    assert s['compact_leader'] == dict(C1=1, C2=1) and s['beats_all_compact'] == dict(M=1)
    assert s['best_of_all'] == dict(C1=1, C2=0, M=1) and s['models']['M']['upsilon_shift']['max'] == pytest.approx(.02)
    with pytest.raises(ValueError, match='incomplete'):
        v.summarize(manifest(), rows[:-1])


def test_rows_refuse_duplicates_and_unknown_roles(tmp_path):
    path = tmp_path/'fits.jsonl'
    path.write_text(json.dumps(dict(r=0, role='C1')) + '\n' + json.dumps(dict(r=0, role='C1')) + '\n')
    with pytest.raises(ValueError, match='duplicate'):
        v.read_rows(path, manifest())
    path.write_text(json.dumps(dict(r=3, role='C1')) + '\n')
    with pytest.raises(ValueError, match='unknown'):
        v.read_rows(path, manifest())
