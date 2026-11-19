"""--data-sym none/point/bi, --model-sym, --target-gamma of the harness (DECISIONS 2026-11-15).

No AGAMA: the configuration block and the folding helpers are executed from the AST of the
harness; polygons and the fold operator are checked on small arrays.
"""
import argparse
import ast
import hashlib
import os
import socket
import sys
from pathlib import Path

import numpy
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'py/Fornax_P21_PCA_w3Sersic_orblib_exp.py'
TREE = ast.parse(SCRIPT.read_text())
HELPERS = ('fold_stars', 'sector_index', 'quantile_ring_counts', 'partition_folded', 'choose_n_bin', '_arc',
           'aperture_polygons', 'mirror_polygons', 'fold_losvd')
Q_AP = 0.69


def configuration(monkeypatch, tmp_path, *args):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, 'argv', [str(SCRIPT), *args])
    start = next(i for i, node in enumerate(TREE.body)
                 if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == 'parser')
    end = next(i for i, node in enumerate(TREE.body)
               if isinstance(node, ast.Import) and node.names[0].name == 'agama')
    namespace = dict(argparse=argparse, numpy=numpy, os=os, socket=socket, hashlib=hashlib)
    exec(compile(ast.Module(body=TREE.body[start:end], type_ignores=[]), str(SCRIPT), 'exec'), namespace)
    return namespace


def helpers():
    body = [n for n in TREE.body if (isinstance(n, ast.FunctionDef) and n.name in HELPERS) or
            (isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) in ('FOLD_IMAGES', 'FOLD_SECTORS'))]
    namespace = dict(numpy=numpy)
    exec(compile(ast.Module(body=body, type_ignores=[]), str(SCRIPT), 'exec'), namespace)
    return namespace


H = helpers()


def stars(n=2900, seed=1):
    rng = numpy.random.default_rng(seed)
    return rng.normal(size=(n, 2)) * [0.6, 0.4], rng.uniform(0.5, 1.0, n)


# --------------------------------------------------------------------------
# Configuration and identifiers
# --------------------------------------------------------------------------
def test_legacy_defaults_unchanged(monkeypatch, tmp_path):
    cfg = configuration(monkeypatch, tmp_path, '--l24')
    assert cfg['psf2'] == 0.01
    assert (cfg['DATA_SYM'], cfg['TARGET_GAMMA'], cfg['DSYM_TAG'], cfg['N_BIN'], cfg['DOUBLE']) == \
        ('legacy', 'posang', '', 250, True)
    assert cfg['HISTORY_ID'] == 'd1_nb250_gh0_l24n184_ser0'
    zero = configuration(monkeypatch, tmp_path, '--l24', '--gh-id', '3', '--target-gamma', 'zero')
    assert zero['HISTORY_ID'] == 'd1_nb250_gh3_tg0_l24n184_ser0' and zero['MODEL_SYMMETRY'] == 't'


@pytest.mark.parametrize('mode', ['none', 'point', 'bi'])
@pytest.mark.parametrize('sym', ['t', 'a'])
def test_new_modes_identity(monkeypatch, tmp_path, mode, sym):
    cfg = configuration(monkeypatch, tmp_path, '--l24', '--data-sym', mode, '--model-sym', sym)
    assert (cfg['DATA_SYMMETRY'], cfg['MODEL_SYMMETRY'], cfg['TARGET_GAMMA'], cfg['DOUBLE']) == ('n', sym, 'zero', False)
    assert cfg['N_BIN'] is None and cfg['N_APERTURES'] == 25
    assert cfg['psf2'] == 0.0
    plain = configuration(monkeypatch, tmp_path, '--l24', '--data-sym', mode, '--model-sym', sym,
                          '--velocity-errors', 'none')
    assert cfg['HISTORY_ID'] == f'd0_nbA25_gh0_ds{mode}v1_ms{sym}_psf0_vemix1_l24n184_ser0'
    assert plain['HISTORY_ID'] == cfg['HISTORY_ID'].replace('_vemix1', '')
    for c in (plain, cfg):
        c.update(incl=90., GEOM_HASH='00000000')
    assert plain['orblib_key'](.7, 0, 2, 3) == cfg['orblib_key'](.7, 0, 2, 3)
    assert all(f'_ds{mode}v1_ms{sym}_' in p for p in cfg['storage_patterns'] + cfg['host_patterns'])
    explicit = configuration(monkeypatch, tmp_path, '--data-sym', mode, '--model-sym', sym, '--n-bin', '120')
    assert explicit['N_BIN'] == 120 and explicit['HISTORY_ID'].startswith('d0_nb120_gh0_')


def test_rings_and_r_max_flags(monkeypatch, tmp_path):
    base = ('--l24', '--data-sym', 'bi', '--model-sym', 'a', '--velocity-errors', 'none')
    default = configuration(monkeypatch, tmp_path, *base)
    assert (default['RINGS'], default['MAX_R']) == ('greedy', 2.1)
    assert configuration(monkeypatch, tmp_path, *base, '--r-max', '2.1')['HISTORY_ID'] == default['HISTORY_ID']
    cfg = {extra: configuration(monkeypatch, tmp_path, *base, *extra) for extra in (
        ('--rings', 'quantile'), ('--r-max', 'none'), ('--r-max', '2.5'), ('--rings', 'quantile', '--r-max', 'None'),
        ('--n-apertures', '12'), ('--n-apertures', '50', '--rings', 'quantile'))}
    assert cfg[('--r-max', 'none')]['MAX_R'] == float('inf')
    assert [c['HISTORY_ID'] for c in cfg.values()] == [
        'd0_nbA25_gh0_dsbiv1_msa_rq_psf0_l24n184_ser0', 'd0_nbA25_gh0_dsbiv1_msa_rmaxnone_psf0_l24n184_ser0',
        'd0_nbA25_gh0_dsbiv1_msa_rmax2.5_psf0_l24n184_ser0', 'd0_nbA25_gh0_dsbiv1_msa_rq_rmaxnone_psf0_l24n184_ser0',
        'd0_nbA12_gh0_dsbiv1_msa_psf0_l24n184_ser0', 'd0_nbA50_gh0_dsbiv1_msa_rq_psf0_l24n184_ser0']
    legacy = configuration(monkeypatch, tmp_path, '--l24')
    assert (legacy['RINGS'], legacy['MAX_R'], legacy['DSYM_TAG']) == ('greedy', 2.1, '')


@pytest.mark.parametrize('extra', [
    ('--rings', 'quantile'), ('--r-max', '3'),                                    # legacy geometry is fixed
    ('--data-sym', 'bi', '--model-sym', 'a', '--r-max', '0'),
    ('--data-sym', 'bi', '--model-sym', 'a', '--r-max', 'far'),
    ('--data-sym', 'bi', '--model-sym', 'a', '--rings', 'equal'),
])
def test_invalid_geometry_flags(monkeypatch, tmp_path, extra):
    with pytest.raises(SystemExit):
        configuration(monkeypatch, tmp_path, *extra)


def test_dsym_codes_are_distinct(monkeypatch, tmp_path):
    codes = {configuration(monkeypatch, tmp_path, '--data-sym', m, '--model-sym', s)['DSYM_CODE']
             for m in ('none', 'point', 'bi') for s in ('t', 'a', 'n')}
    codes.add(configuration(monkeypatch, tmp_path, '--target-gamma', 'zero')['DSYM_CODE'])
    assert len(codes) == 10


@pytest.mark.parametrize('extra', [
    ('--data-sym', 'bi'),                                            # model symmetry required
    ('--velocity-errors', 'mixture'),
    ('--model-sym', 'a'),                                            # legacy: gh_id decides
    ('--data-sym', 'bi', '--model-sym', 'a', '--gh-id', '3'),
    ('--data-sym', 'bi', '--model-sym', 'a', '--no-double'),
    ('--data-sym', 'bi', '--model-sym', 'a', '--Q1'),
    ('--data-sym', 'bi', '--model-sym', 'a', '--target-gamma', 'posang'),
    ('--data-sym', 'twofold', '--model-sym', 'a'),
])
def test_invalid_combinations(monkeypatch, tmp_path, extra):
    with pytest.raises(SystemExit):
        configuration(monkeypatch, tmp_path, *extra)


def test_orblib_key_marks_the_definition():
    node = next(n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name == 'orblib_key')
    def key(**extra):
        ns = dict(dict(numpy=numpy, hashlib=hashlib, os=os, incl=90.0, DOUBLE=False, N_BIN=120, SER_ID=0,
                       GEOM_HASH='0a6d7143', ORBLIB_DIR='orblib', POT_TAG='_l24n184', MODEL_SYMMETRY='t'), **extra)
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(SCRIPT), 'exec'), ns)
        return ns['orblib_key'](0.27, 0.0, 2.6, 91.0)[0]
    names = {key(), key(DSYM_TAG='_tg0'), key(DSYM_TAG='_dsbiv1_mst'), key(DSYM_TAG='_dsbiv1_msa', MODEL_SYMMETRY='a'),
             key(DSYM_TAG='_dspointv1_mst')}
    assert len(names) == 5
    assert key(DSYM_TAG='') == key()


# --------------------------------------------------------------------------
# Folding helpers
# --------------------------------------------------------------------------
def test_fold_signs_in_all_quadrants():
    uw = numpy.array([[1., 2.], [-1., 2.], [1., -2.], [-1., -2.], [0., -2.]])
    point, sp = H['fold_stars'](uw, 'point')
    bi, sb = H['fold_stars'](uw, 'bi')
    none, sn = H['fold_stars'](uw, 'none')
    assert numpy.array_equal(point, [[1, 2], [1, -2], [1, -2], [1, 2], [0, -2]]) and list(sp) == [1, -1, 1, -1, 1]
    assert numpy.array_equal(bi, [[1, 2], [1, 2], [1, 2], [1, 2], [0, 2]]) and list(sb) == [1, -1, 1, -1, 1]
    assert numpy.array_equal(none, uw) and list(sn) == [1] * 5


def test_images_are_the_admissible_symmetries():
    assert H['FOLD_IMAGES']['point'] == ((1, 1, 1), (-1, -1, -1))
    assert set(H['FOLD_IMAGES']['bi']) == {(1, 1, 1), (-1, 1, -1), (1, -1, 1), (-1, -1, -1)}
    for images in H['FOLD_IMAGES'].values():            # velocity flips with u, never with w alone
        assert all(sv == su for su, sw, sv in images)


@pytest.mark.parametrize('mode, expected', [('none', 8), ('point', 5), ('bi', 3)])
def test_sectors_cover_the_fold_region(mode, expected):
    sectors = H['FOLD_SECTORS'][mode]
    assert len(sectors) == expected
    t = numpy.linspace(-numpy.pi, numpy.pi, 2001)
    uw = numpy.column_stack((numpy.cos(t), Q_AP * numpy.sin(t)))
    folded, _ = H['fold_stars'](uw, mode)
    index = H['sector_index'](folded, mode, Q_AP)
    assert (index >= 0).all()
    major = numpy.abs(numpy.arctan2(folded[:, 1] / Q_AP, folded[:, 0])) < numpy.pi / 8 - 1e-9
    assert (index[major] == 0).all()                  # [0] = major axis, as legacy sector 1


@pytest.mark.parametrize('mode', ['none', 'point', 'bi'])
def test_partition_counts_each_star_once(mode):
    uw, prob = stars()
    part = H['partition_folded'](uw, prob, mode, 120, Q_AP, 2.1)
    r = numpy.hypot(uw[:, 0], uw[:, 1] / Q_AP)
    assert numpy.isclose(sum(part['aperture_weights']), prob[r < 2.1].sum())
    assert sum(part['counts']) == (r < 2.1).sum()
    assert part['n_apertures'] == len(part['aperture_weights'])
    assert min(part['aperture_weights'][1:]) >= 0.5 * 120 - 1          # remainders merged
    for edges in part['bounds']:
        assert edges[0] == part['central'] and all(b > a for a, b in zip(edges, edges[1:]))


@pytest.mark.parametrize('mode', ['none', 'point', 'bi'])
def test_choose_n_bin_hits_the_aperture_count(mode):
    uw, prob = stars()
    n_bin = H['choose_n_bin'](uw, prob, mode, Q_AP, 2.1, 25)
    assert H['partition_folded'](uw, prob, mode, n_bin, Q_AP, 2.1)['n_apertures'] == 25
    assert H['partition_folded'](uw, prob, mode, n_bin + 1, Q_AP, 2.1)['n_apertures'] != 25   # the largest


@pytest.mark.parametrize('mode', ['point', 'bi'])
def test_quantile_rings_are_equal_and_count_each_star_once(mode):
    uw, prob = stars()
    r = numpy.hypot(uw[:, 0], uw[:, 1] / Q_AP)
    greedy = H['partition_folded'](uw, prob, mode, 120, Q_AP, 2.1)
    part = H['partition_folded'](uw, prob, mode, 120, Q_AP, 2.1, 'quantile')
    assert numpy.isclose(sum(part['aperture_weights']), prob[r < 2.1].sum())
    assert sum(part['counts']) == (r < 2.1).sum()
    assert part['bounds'][0][0] == greedy['bounds'][0][0]                  # same central aperture
    offset = 1
    for edges in part['bounds']:
        rings = part['aperture_weights'][offset:offset + len(edges) - 1]
        offset += len(edges) - 1
        assert all(b > a for a, b in zip(edges, edges[1:]))
        assert max(rings) - min(rings) <= 2.0 + 1e-9                     # equal up to one star (prob <= 1)
        assert abs(numpy.mean(rings) / 120 - 1) <= 0.5 / len(rings) + 1e-9 or len(rings) == 1
    w = greedy['aperture_weights']
    assert max(w) - min(w) > max(part['aperture_weights'][1:]) - min(part['aperture_weights'][1:])


@pytest.mark.parametrize('n_ap', [12, 25, 50])
def test_choose_n_bin_quantile_hits_the_count_with_even_weights(n_ap):
    uw, prob = stars()
    n_bin = H['choose_n_bin'](uw, prob, 'bi', Q_AP, 2.1, n_ap, 'quantile')
    part = H['partition_folded'](uw, prob, 'bi', n_bin, Q_AP, 2.1, 'quantile', n_ap)
    assert part['n_apertures'] == n_ap
    w = numpy.array(part['aperture_weights'])
    assert w.max() / w.min() < 1.25
    assert H['choose_n_bin'](uw, prob, 'bi', Q_AP, 2.1, 25) == H['choose_n_bin'](uw, prob, 'bi', Q_AP, 2.1, 25, 'greedy')


def test_no_r_max_cut_keeps_every_star():
    uw, prob = stars()
    uw = numpy.vstack((uw, [[3.0, 0.1], [-0.2, -2.5]]))
    prob = numpy.append(prob, [1.0, 1.0])
    part = H['partition_folded'](uw, prob, 'bi', 120, Q_AP, float('inf'), 'quantile')
    assert sum(part['counts']) == len(uw) and numpy.isclose(sum(part['aperture_weights']), prob.sum())
    r_far = numpy.hypot(-0.2, -2.5 / Q_AP)
    assert max(b[-1] for b in part['bounds']) == pytest.approx(r_far + 0.01)
    n_bin = H['choose_n_bin'](uw, prob, 'bi', Q_AP, float('inf'), 25, 'quantile')
    assert H['partition_folded'](uw, prob, 'bi', n_bin, Q_AP, float('inf'), 'quantile', 25)['n_apertures'] == 25


def test_quantile_ring_counts_apportion_exactly():
    counts = H['quantile_ring_counts']
    assert list(counts([721., 1307., 733.], 113)) == [6, 12, 6]                 # round(W/n_bin)
    for n_ap in (4, 12, 25, 50, 51):
        k = counts([721., 1307., 733.], 113, n_ap)
        assert k.sum() == n_ap - 1 and (k >= 1).all()
    assert list(counts([721., 1307., 733.], 113, 25)) == [6, 11, 7]                # largest remainder
    assert list(counts([10., 1000., 10.], 50, 6)) == [1, 3, 1]                   # every sector keeps a ring
    with pytest.raises(RuntimeError):
        counts([1., 1., 1.], 10, 3)


def polygon_area(p):
    x, y = numpy.asarray(p).T
    return 0.5 * numpy.sum(x * numpy.roll(y, -1) - numpy.roll(x, -1) * y)


def inside(p, points):
    from matplotlib.path import Path as MPath
    return MPath(numpy.asarray(p)).contains_points(points)


@pytest.mark.parametrize('mode', ['none', 'point', 'bi'])
def test_mirrored_polygons_tile_the_ellipse(mode):
    uw, prob = stars()
    part = H['partition_folded'](uw, prob, mode, 120, Q_AP, 2.1)
    base = H['aperture_polygons'](part, mode, Q_AP)
    images, signs = H['mirror_polygons'](base, mode)
    assert len(base) == part['n_apertures'] and len(images) == len(base) * len(signs)
    assert all(polygon_area(p) > 0 for p in images)                      # orientation kept
    total = sum(polygon_area(p) for p in images)
    outer = max(b[-1] for b in part['bounds'])
    assert total <= numpy.pi * outer ** 2 * Q_AP * 1.001
    folded, _ = H['fold_stars'](uw, mode)
    r = numpy.hypot(uw[:, 0], uw[:, 1] / Q_AP)
    use = r < 0.95 * min(b[-1] for b in part['bounds'])
    hits = numpy.array([inside(p, uw[use]) for p in images]).sum(axis=0)
    assert (hits == 1).mean() > 0.99                                   # each star in exactly one image
    base_hits = numpy.array([inside(p, folded[use]) for p in base]).sum(axis=0)
    assert (base_hits == 1).mean() > 0.99


def test_fold_losvd_flips_velocity_of_reversed_images():
    nb, n = 4, 2
    raw = numpy.arange(2 * n * nb, dtype=float).reshape(1, -1)        # images (+1, -1)
    folded = H['fold_losvd'](raw, n, (1, -1))
    cube = raw.reshape(2, n, nb)
    assert numpy.array_equal(folded.reshape(n, nb), cube[0] + cube[1][:, ::-1])
    assert H['fold_losvd'](raw, n, None) is raw
    matrix = numpy.random.default_rng(0).random((3, 4 * n * nb)).astype(numpy.float32)
    out = H['fold_losvd'](matrix, n, (1, -1, 1, -1))
    assert out.shape == (3, n * nb) and out.dtype == numpy.float32


def test_harness_wiring():
    source = SCRIPT.read_text()
    assert "fold_losvd(target((xv_P21,prob_P21)), len(sectAPP), FOLD_V_SIGNS)" in source
    assert "matrices = [d.fold_matrix(m) if hasattr(d, 'fold_matrix') else m" in source
    assert "gamma    = gamma2 if TARGET_GAMMA == 'posang' else 0.0" in source
    assert "_meta_exp['intTime'] = float(intTime)" in source
    assert "**({'dsym_code': DSYM_CODE} if globals().get('DSYM_TAG') else {})" in source
