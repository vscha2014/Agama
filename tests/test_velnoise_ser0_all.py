"""All-parent velocity-error run: origins and the per-catalogue summary; no AGAMA."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'py'))
import run_velnoise_ser0_all as a


def test_origin_labels():
    row = lambda d: dict(sources=[f'/x/py/orblib_ghcheck/{d}/orblib_k.npz', '/other'])
    assert a.origin(row('localsearch_compact_A25q_T200_1')) == 'compact'
    assert a.origin(row('qprofile_A25q_T200_2/Q050')) == 'Q050'
    assert a.origin(row('localsearch_nearsph_x')) == 'nearsph' and a.origin(row('mockcal2_libs')) == 'mock'


def manifest():
    m = dict(c1=(.26, 'compact'), c2=(.27, 'compact'), m=(.5, 'Q050'), s=(.85, 'nearsph'), bad=(.3, 'compact'))
    return dict(catalogues=2, models={k: dict(origin=o, params=dict(Q=q, gh=.1, rh=4., rho0=60., alpha=1.))
                                      for k, (q, o) in m.items()})


def rows(failed=True):
    P = {0: dict(c1=1., c2=1.1, m=2., s=3., bad=.5), 1: dict(c1=2., c2=1.9, m=2.5, s=1.8, bad=.1),
         2: dict(c1=1., c2=1.2, m=2., s=2., bad=.2)}
    out = [dict(r=r, key=k, status='ok', penalty=p, upsilon=.7) for r, d in P.items() for k, p in d.items()]
    if failed:
        out[-1] = dict(r=2, key='bad', status='failed', penalty=None, upsilon=None)
    return out


def test_summary_excludes_failed_models_and_counts_noncompact_wins():
    s = a.summarize(manifest(), rows())
    assert s['failed_models'] == ['bad'] and s['models_complete'] == 4 and s['r0_best'] == 'c1'
    assert [c['best'] for c in s['per_catalogue']] == ['c1', 's', 'c1']
    assert s['best_counts'] == dict(s=1, c1=1) and s['best_group_counts'] == dict(nearsph=1, compact=1)
    c = s['contrasts']['noncompact-compact']
    assert (c['unperturbed'], c['negative'], c['n']) == (1., 1, 2) and c['min'] == pytest.approx(-.1)
    assert s['contrasts']['Q050-compact']['negative'] == 0
    assert s['per_catalogue'][1]['rank_of_r0_best'] == 3
    assert 'best Q' in a.summary_text(s)


def test_incomplete_model_is_ignored():
    s = a.summarize(manifest(), [r for r in rows(False) if not (r['key'] == 'm' and r['r'] == 2)])
    assert s['models_complete'] == 4 and 'Q050-compact' not in s['contrasts']


def test_single_model_summary_is_finite_json():
    one = [r for r in rows(False) if r['key'] == 'c1']
    s = a.summarize(manifest(), one)
    assert s['spearman_vs_r0'] is None and s['contrasts'] == {}
    a.json.dumps(s, allow_nan=False)
    assert '-' in a.summary_text(s)
