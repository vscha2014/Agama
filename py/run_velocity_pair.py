#!/usr/bin/env python3
"""Paired real-data refits, Ba-A25-q at i90/T200. Never integrates in refit mode."""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import time
from types import SimpleNamespace

import numpy as np

import ghid_check as gc
import orblib_storage
import run_datasym_compare as dc
import run_mock_calibration as mc


HERE = Path(__file__).resolve().parent
VARIANT = 'Ba-A25-q'
FAMILIES = ('nearsph', 'compact')
MODES = ('none', 'mixture')


def points(path):
    report = json.loads(path.read_text())
    if report['status'] != 'ok' or report['incl'] != 90 or set(report['points']) != set(FAMILIES):
        raise ValueError('expected a successful i90 report with both finalists')
    return report, {f: report['points'][f]['params'] for f in FAMILIES}


def check_source(report, frozen):
    v = report['variants'][VARIANT]
    if (report['args']['subsample_seed'] != 20261001 or
        (v['data_sym'], v['model_sym'], v['target_gamma'], v['rings'], v['apertures'], v['r_max'])
            != ('bi', 'a', 'zero', 'quantile', 25, 2.1) or
        '_psf0_' not in v['history_id'] or v.get('velocity_errors') != 'none'):
        raise ValueError('need a Ba-A25-q psf=0 none-control report, not an old 10 pc scan')
    for f in FAMILIES:
        p = report['points'][f]
        if p['params'] != frozen[f] or p['seed'] != 42:
            raise ValueError(f'{f}: not the frozen finalist and seed')
        r = p['runs']['T200']['results'][VARIANT]
        if not r.get('library') or r['int_time'] != 200:
            raise ValueError(f'{f}: missing saved T200 library')


def build(args, template, frozen):
    # Only an explicit --build reaches the integrating driver. Freeze the input rows,
    # including optional alpha/beta, instead of reselecting minima from evolving tables.
    libs = args.state_dir / 'libraries'
    da = dc.parse_args(['--incl', '90', '--int-times', '200', '--variants', VARIANT,
                        '--velocity-errors', 'none', '--save-orblib', '--orblib-dir', str(libs),
                        '--state-dir', str(args.state_dir), '--n_threads', str(args.n_threads)])
    rows = {}
    for f, p in frozen.items():
        entry = template['points'][f]
        if entry['seed'] != 42:
            raise ValueError(f'{f}: expected IC seed 42')
        rows[f] = {'alpha': None, 'beta': None, **p}
        rows[f].update(penalty=entry['reference_penalty'], seed=42, source=entry['source'], library_path=None)
    return dc.run(da, dict(points=rows))


def paired(args, source, frozen):
    check_source(source, frozen)
    info = source['variants'][VARIANT]
    mods = {}
    gh_id, extra = dc.variant_config(VARIANT)
    for mode in MODES:
        a = SimpleNamespace(incl=90., suffix=f'velp_{mode}', n_threads=args.n_threads, orblib_dir=str(args.state_dir))
        mod = mods[mode] = gc.load_harness(a, gh_id, reuse=False, extra=(*extra, '--velocity-errors', mode),
                                          name=f'velp_{mode}')
        if (mod.psf2, mod.velpsf, mod.GEOM_HASH, mod.N_BIN, mod.VELOCITY_ERRORS) != (
                0., 0., info['geom_hash'], info['n_bin'], mode):
            raise ValueError(f'{mode}: scoring or geometry mismatch')
    base = mods['none']
    if base.HISTORY_ID != info['history_id']:
        raise ValueError('none control history ID mismatch')
    for field in ('ghm_val_P21', 'ghm_err_P21', 'xy_a2vleP_P21'):
        np.testing.assert_array_equal(getattr(base, field), getattr(mods['mixture'], field))
    paths = {}
    for f, p in frozen.items():
        path = HERE / source['points'][f]['runs']['T200']['results'][VARIANT]['library']
        for m in mods.values():
            if path.name != m.orblib_key(**p)[0]:
                raise ValueError(f'{f}: library key mismatch: {path}')
        meta = orblib_storage.metadata(path, deep=False)
        expected = dict(incl=90, numOrbits=100000, intTime=200, double=0, ser_id=0, n_bin=base.N_BIN,
                        degree=base.degree, ghorder=base.ghorder, dsym_code=base.DSYM_CODE,
                        gridv_md5=hashlib.md5(base.gridv.tobytes()).hexdigest(), **p)
        if any(meta.get(k) != val for k, val in expected.items()) or any(
                k in meta and k not in p for k in ('alpha', 'beta')):
            raise ValueError(f'{f}: library metadata mismatch: {path}')
        paths[f] = path

    output = dict(status='started', variant=VARIANT, psf=0., incl=90, int_time=200, ic_seed=42,
                  subsample_seed=20261001, threads=args.n_threads, source_report=str(args.source_report),
                  geom_hash=base.GEOM_HASH, kernel_hash=mods['mixture'].datasets[1].kernel_hash, points={})
    dest = str(args.state_dir / 'report_pair.json')
    mc.write_json(dest, output)
    for f in FAMILIES:
        mats = mc.load_matrices(paths[f])
        if [m.shape for m in mats] != [(100000, len(base.datasets[0].target)),
                                       (100000, 25 * base.datasets[1].num_bsplines)]:
            raise ValueError(f'{f}: matrix shape mismatch')
        entry = output['points'][f] = dict(params=frozen[f], library=str(paths[f]), fits={})
        for mode, mod in mods.items():
            start = time.perf_counter()
            fit = mc.fit(mod, mats, mod.datasets, 20261001, details=True)
            del fit['weights']
            if not all(np.isfinite(fit[k]) for k in ('penalty', 'upsilon')):
                raise ValueError(f'{f}/{mode}: non-finite fit')
            fit['seconds'] = time.perf_counter() - start
            entry['fits'][mode] = fit
            mc.write_json(dest, output)
            if mode == 'none':
                ref = source['points'][f]['runs']['T200']['results'][VARIANT]
                if not (np.isclose(fit['penalty'], ref['penalty'], rtol=mc.TOL_P_REL, atol=0) and
                        abs(fit['upsilon'] - ref['upsilon']) <= mc.TOL_UPS):
                    raise ValueError(f'{f}: none does not reproduce the source report')
            print(f'{f} {mode}: P={fit["penalty"]:.9f} Ups={fit["upsilon"]:.6f}', flush=True)
        entry['mixture_minus_none'] = {k: entry['fits']['mixture'][k] - entry['fits']['none'][k]
                                       for k in ('penalty', 'upsilon')}
        del mats
    gaps = {mode: output['points']['compact']['fits'][mode]['penalty'] -
            output['points']['nearsph']['fits'][mode]['penalty'] for mode in MODES}
    output.update(status='ok', compact_minus_nearsph=gaps, gap_change=gaps['mixture']-gaps['none'],
                  process_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    mc.write_json(dest, output)
    print(f'P_compact - P_nearsph: {gaps}; change={output["gap_change"]:+.6f}\n{dest}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--points-report', type=Path, required=True, help='original scan fixing the two points')
    parser.add_argument('--state-dir', type=Path, required=True, help='new directory; never overwrite results')
    parser.add_argument('--n_threads', type=int, default=8)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--source-report', type=Path, help='psf=0 none-control report with saved libraries')
    group.add_argument('--build', action='store_true', help='explicitly integrate and save two new control libraries')
    args = parser.parse_args()
    args.state_dir = args.state_dir.resolve()
    template, frozen = points(args.points_report)
    if args.source_report:
        source, _ = points(args.source_report)
        check_source(source, frozen)
    args.state_dir.mkdir(parents=True, exist_ok=False)
    if args.build:
        return build(args, template, frozen)
    paired(args, source, frozen)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
