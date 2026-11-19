from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'py'))
import run_velocity_pair as pair


def test_pair_refuses_incompatible_controls():
    v = dict(data_sym='bi', model_sym='a', target_gamma='zero', rings='quantile', apertures=25,
             r_max=2.1, history_id='example_psf0_ser0', velocity_errors='none')
    r = dict(int_time=200, library='example.npz')
    frozen = {f: {'Q': i, 'alpha': 2.9} for i, f in enumerate(pair.FAMILIES)}
    report = dict(args={'subsample_seed': 20261001}, variants={pair.VARIANT: v}, points={
        f: dict(params=dict(p), seed=42, runs={'T200': {'results': {pair.VARIANT: r}}})
        for f, p in frozen.items()})
    pair.check_source(report, frozen)
    for field, changed in [('history_id', 'old_ser0'), ('velocity_errors', 'mixture')]:
        old, v[field] = v[field], changed
        with pytest.raises(ValueError, match='none-control'):
            pair.check_source(report, frozen)
        v[field] = old
    del report['points']['nearsph']['params']['alpha']
    with pytest.raises(ValueError, match='frozen finalist'):
        pair.check_source(report, frozen)
