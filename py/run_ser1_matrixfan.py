"""Native matrix-only inclination experiment at the single verified ser1 minimum."""
import argparse
import functools
import os
import shutil
import tempfile
from contextlib import closing
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

import run_ser1_point_fan as fan

b, parallel = fan.b, fan.parallel
BLOCK = 1024


def groups(mode):
    common = [('B', 90, fan.ANGLES)]
    separate = [('C', i, (i,)) for i in fan.ANGLES]
    return {'common': common, 'separate': separate, 'both': common+separate}[mode]


def shapes(n, view):
    return ((n, len(view.mod.datasets[0].target)), (n, view.ds.num_aper*view.ds.num_bsplines))


def descriptor(folder, i, n, view):
    return parallel.Matrices(str(folder/f'i{i}.f32'), shapes(n, view), np.dtype('float32').str)


def nbytes(desc):
    return int(sum(np.prod(s) for s in desc.shapes))*4


def check_native_path(out, mh, point, views, archive):
    # Native-only method: check target packing and ordering on both endpoint
    # orientations before accepting the more expensive multi-target integration.
    with np.load(point['path'], allow_pickle=False) as z:
        ids = np.array([0, len(z['inttime'])//2, len(z['inttime'])-1])
        ic, times = z['ic'][ids], z['inttime'][ids]
    w = views[90]
    pot = b.potential(w.mod,point['params'])
    all_targets = [fan.targets(w)[0]] + [t for i in fan.ANGLES for t in fan.targets(views[i])[1:]]
    kw = dict(ic=ic,time=times,potential=pot,accuracy=1e-8,Omega=0.)
    with w.mod.agama.setNumThreads(b.THREADS):
        raw = w.mod.agama.orbit(**kw,targets=all_targets)
        for a,ref in zip(fan.fold(w,*raw[:3]),archive,strict=True):
            b.compare_arrays(a,ref[ids],'native pilot B90 vs archive')
        j = fan.ANGLES.index(70)
        direct = w.mod.agama.orbit(**kw,targets=fan.targets(views[70]))
        for a,ref in zip((raw[0],*raw[1+2*j:3+2*j]),direct,strict=True):
            b.compare_arrays(a,ref,'native pilot B70 multi vs single angle')
    fan.put(out/'native_gate.json',dict(manifest=mh,ids=ids.tolist(),raw_digest=b.array_digest(*raw)))


def matrix_group(out, mh, branch, orbit, angles, views, point, archive):
    """Commit disjoint orbit blocks; workers see matrices only after the group is sealed."""
    n = views[orbit].mod.numOrbits
    folder = out/f'{branch}_orbit{orbit}'
    folder.mkdir(exist_ok=True)
    descs = {i:descriptor(folder, i, n, views[i]) for i in angles}
    signature = dict(manifest=mh, branch=branch, orbit=orbit, angles=list(angles), n=n)
    seal = folder/'complete.json'
    if seal.exists():
        record = fan.get(seal)
        b.require(record['group'] == signature and all(
            b.file_digest(d.path) == record['files'][str(i)] for i,d in descs.items())
            and b.file_digest(folder/'inputs.npz') == record['inputs_sha'], 'sealed matrix group changed')
        return descs, record

    pot, ic, times = fan.initial(views[orbit], point['params'], point['path'])
    inputs = folder/'inputs.npz'
    if not inputs.exists():
        with tempfile.NamedTemporaryFile(dir=folder) as tmp:
            np.savez(tmp, ic=ic, duration=times)
            tmp.flush()
            os.fsync(tmp.fileno())
            os.link(tmp.name, inputs)
    with np.load(inputs, allow_pickle=False) as z:
        b.require(np.array_equal(z['ic'], ic) and np.array_equal(z['duration'], times), 'IC/time changed')
    for d in descs.values():
        path = Path(d.path)
        if not path.exists():
            # Allocate before publishing even the empty backing file.
            with tempfile.NamedTemporaryFile(dir=folder) as tmp:
                os.posix_fallocate(tmp.fileno(), 0, nbytes(d))
                os.link(tmp.name, path)
        b.require(path.stat().st_size == nbytes(d), f'{path}: wrong matrix size')
    first = views[angles[0]].mod.datasets[0]
    for i in angles:
        p, q = first.target_params, views[i].mod.datasets[0].target_params
        b.require(p.keys() == q.keys() and all(np.array_equal(p[k], q[k]) for k in p),
                  'density Target basis differs: cannot share native density accumulation')
    targets = [first.target] + [t for i in angles for t in fan.targets(views[i])[1:]]
    for start in range(0,n,BLOCK):
        sl = slice(start,min(start+BLOCK,n))
        marker = folder/f'block_{start:06}.json'
        if marker.exists():
            hashes = {}
            for i,d in descs.items():
                with d.open() as rows:
                    hashes[str(i)] = b.array_digest(*(a[sl] for a in rows))
            b.require(fan.get(marker) == dict(group=signature,start=start,stop=sl.stop,hashes=hashes),
                      f'{marker}: committed block changed')
            continue
        with views[orbit].mod.agama.setNumThreads(b.THREADS):
            raw = views[orbit].mod.agama.orbit(potential=pot, ic=ic[sl], time=times[sl],
                                              Omega=0., accuracy=1e-8, targets=targets)
        b.require(len(raw) == len(targets), 'wrong number of native targets')
        hashes = {}
        for j,i in enumerate(angles):
            folded = fan.fold(views[i],raw[0],*raw[1+2*j:3+2*j])
            d = descs[i]
            with d.open(write=True) as dst:
                for a,s in zip(folded,dst,strict=True):
                    b.require(a.shape == s[sl].shape and a.dtype == s.dtype and np.isfinite(a).all(),
                              'invalid native matrix block')
                    s[sl] = a
            if i == orbit == 90:
                for a,ref in zip(folded,archive,strict=True):
                    b.compare_arrays(a,ref[sl],'native 90 vs archive')
            with open(d.path,'rb') as f:
                os.fsync(f.fileno())
            hashes[str(i)] = b.array_digest(*folded)
        fan.put(marker,dict(group=signature,start=start,stop=sl.stop,hashes=hashes))
        print(f'{branch} orbit {orbit}: {sl.stop}/{n}',flush=True)
    record = dict(group=signature, files={str(i):b.file_digest(d.path) for i,d in descs.items()},
                  inputs_sha=b.file_digest(inputs), format='density then folded LOSVD, C-order float32',
                  shapes={str(i):[list(s) for s in d.shapes] for i,d in descs.items()})
    fan.put(seal,record)
    return descs, record


def validate_score(rec):
    z = np.asarray(rec['residuals'])
    pa = np.asarray(rec['aperture_penalty'])
    b.require(z.shape == (26,7) and pa.shape == (26,) and np.isfinite(z).all()
              and np.allclose((z*z).sum(1),pa,rtol=2e-6,atol=1e-8)
              and np.isclose(pa.sum(),rec['penalty'],rtol=2e-6,atol=1e-8), 'bad aperture decomposition')


def score(out, mh, branch, i, mat, seal, obs, view, row, r_fit, dispatch):
    source = seal['files'][str(i)]
    def batch(tasks):
        metadata = {}
        def jobs():
            for r,lam,ctl in tasks:
                key = f'{branch}{i}_control' if ctl else fan.name(branch,i,r,lam)
                path = out/'fits'/f'{key}.json'
                ds, oid, vel = obs(i,r)
                b.require(vel == obs(90,r)[2], 'unpaired catalogues')
                meta = dict(manifest=mh, parent=row['parent'], **fan.spec(branch,i),
                            matrix_sha256=source, observations=oid, r=r, lam=lam, archive_control=ctl)
                if path.exists():
                    rec = fan.get(path)
                    b.require(all(rec[k] == v for k,v in meta.items()) and rec['status']=='ok', f'{key}: bad fit')
                    validate_score(rec)
                    if ctl:
                        fan.reg.check_control(rec,row)
                    continue
                if i == 90 and not ctl:
                    other = fan.name('C' if branch=='B' else 'B',i,r,lam)
                    other_path = out/'fits'/f'{other}.json'
                    if other_path.exists():
                        same = fan.get(other_path)
                        b.require(same['status']=='ok' and all(same[k] == v for k,v in meta.items()
                                  if k != 'branch'), f'{other}: not an identical 90-degree fit')
                        validate_score(same)
                        fan.put(path,same | meta | dict(reused_fit=other))
                        continue
                metadata[key] = meta
                yield key, (view,ds,mat,lam,row if ctl else None)
        with closing(fan.fit_batch(jobs(),dispatch)) as results:
            for key, result in results:
                rec = metadata[key] | result
                if rec['status']=='ok':
                    validate_score(rec)
                    rec['aperture_component_penalty'] = np.square(rec['residuals']).tolist()
                fan.put(out/'fits'/f'{key}.json',rec)
                b.require(rec['status']=='ok',f"{key}: {rec.get('error')}")
                print(f"{key}: P={rec['penalty']:.8f}",flush=True)
    if i==90:
        batch([(0,1.,True)])  # separate from the free-Upsilon r0 lambda=1 fit
    batch((r,lam,False) for r in range(r_fit+1) for lam in fan.LAM)


def paired(out, mh, r_fit):
    for i in fan.ANGLES:
        pairs = []
        for r in range(r_fit+1):
            for lam in fan.LAM:
                left,right = [fan.get(out/'fits'/f'{fan.name(k,i,r,lam)}.json') for k in 'BC']
                b.require(left['manifest']==right['manifest']==mh and
                          left['observations']==right['observations'], 'unpaired fit')
                if i==90:
                    b.require(all(left[k]==right[k] for k in ('penalty','upsilon','weights_digest','residuals')),
                              'independent B90/C90 fits disagree')
                pairs.append(dict(r=r,lam=lam,dP=left['penalty']-right['penalty'],
                                  dU=left['upsilon']-right['upsilon'], dNeff=left['n_eff']-right['n_eff'],
                                  dP_aperture=(np.array(left['aperture_penalty'])-right['aperture_penalty']).tolist(),
                                  dz=(np.array(left['residuals'])-right['residuals']).tolist()))
        fan.put(out/f'B_minus_C_{i}.json',dict(manifest=mh,incl=i,pairs=pairs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('plan','common','separate','both'))
    parser.add_argument('out',type=Path)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--r-fit',type=int,default=20)
    args = parser.parse_args()
    out = args.out.resolve()
    b.require(out.parent==fan.LOGS and out.name.startswith('matrixfan_ser1_'), 'unexpected output path')
    parallel.worker_cpus(args.workers)
    row,point,ring,views = fan.read_inputs()
    manifest_file = out/'manifest.json'
    old = fan.get(manifest_file) if manifest_file.exists() else None
    r_fit = old['r_fit'] if old else args.r_fit
    b.require(r_fit>=0, 'negative catalogue count')
    m = fan.manifest(row,views,None,r_fit)
    for key in ('intervals','quadrature','projection_limit','aliases'):
        del m[key]
    m.update(schema='ser1-native-matrixfan-v1',block=BLOCK,method='direct native Targets only')
    m['files'][str(Path(__file__).resolve())] = b.file_digest(__file__)
    b.require(old is None or old==m,'manifest changed: use a new run directory')
    plan = groups('both' if args.mode=='plan' else args.mode)
    required = sum(nbytes(descriptor(out,i,m['num_orbits'],views[i])) for _,_,angles in plan for i in angles)
    available = shutil.disk_usage(out.parent).free
    already = sum(Path(d.path).stat().st_size for k,o,angles in plan for i in angles
                  for d in [descriptor(out/f'{k}_orbit{o}',i,m['num_orbits'],views[i])] if Path(d.path).is_file())
    b.require(available>=max(0,required-already)+fan.rl.FLOOR+fan.rl.GIB,'disk reserve incl. fits and ICs')
    ncases = sum(len(a) for _,_,a in plan)
    print(f'{fan.KEY}: {plan}; {ncases} matrices ({required/2**30:.2f} GiB), '
          f'{ncases*(1+r_fit)*len(fan.LAM)} fit cases (identical 90-degree fits reused), '
          f'1 archive + {sum(o==90 for _,o,_ in plan)} native controls; '
          f'workers={args.workers}, orbit threads={b.THREADS}',flush=True)
    if args.mode=='plan':
        print('PLAN only: no IC sampling, orbit, solve, or output')
        return
    out.mkdir(exist_ok=True,mode=0o700)
    with fan.rl.lock_dir(out):
        b.require(manifest_file.exists() or not any(out.iterdir()),'foreign output directory')
        fan.put(manifest_file,m)
        for sub in ('fits','observations'):
            (out/sub).mkdir(exist_ok=True)
        mh = fan.rl.digest(m)
        archive = fan.archive_mats(point,ring)
        obs = functools.lru_cache(None)(lambda i,r: fan.observation(out,views[i],r))
        with parallel.workers(args.workers,fan.init_worker,({i:fan.worker_config(w) for i,w in views.items()},)) as dispatch:
            with fan.supply(archive,dispatch) as shared:
                (_,control), = fan.fit_batch([('archive',(views[90],views[90].ds,shared,1.,row))],dispatch)
                fan.reg.check_control(control,row)
                validate_score(control)
                if not (out/'archive_control.json').exists():
                    fan.put(out/'archive_control.json',dict(control,manifest=mh))
                else:
                    previous = fan.get(out/'archive_control.json')
                    fan.reg.check_control(previous,row)
                    b.require(previous['manifest']==mh, 'foreign archive control')
            check_native_path(out,mh,point,views,archive)
            for branch,orbit,angles in plan:
                descs,seal = matrix_group(out,mh,branch,orbit,angles,views,point,archive)
                for i in angles:
                    score(out,mh,branch,i,descs[i],seal,obs,views[i],row,r_fit,dispatch)
        if args.mode=='both' or (out/f'{"common" if args.mode=="separate" else "separate"}_done.json').exists():
            paired(out,mh,r_fit)
        fan.put(out/f'{args.mode}_done.json',dict(manifest=mh,mode=args.mode))


if __name__=='__main__':
    with threadpool_limits(limits=1,user_api='blas'):
        main()
