"""Choose Gaussian MPC penalties by held-out first-hit rate, then freeze and test."""
from lift_hybrid import Rolling, bounds, beam, N
from beam_stage2 import metadata
from beam_stage1 import summary, write_json
import numpy as np
import hashlib
from pathlib import Path
import argparse


def rollout(b,noise,model,factor,plant=None):
    ctrl=Rolling(b,bounds(b,'nominal'),N,model)
    # Scale the quadratic terms, so the ratio of hinge penalty to other costs
    # is multiplied by factor. The original simulator still reports original cost.
    for p in ctrl.plans:
        p.H/=factor
        p.L/=factor
    if plant is None:
        plant=b
    raw=plant.simulate(noise,lambda k,x:ctrl(k,x[:,:b.d]))
    err=max(p.worst for p in ctrl.plans)
    assert err<2.01e-8
    return raw,dict(**summary(raw),model=model,factor=factor,projected_grad=err)


def main(argv):
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--validation',type=int,default=812973)
    p.add_argument('--calpaths',type=int,default=1536)
    p.add_argument('--factors',type=float,nargs='+',default=[1,3,10,30,100,300,1000])
    p.add_argument('--models',nargs='+',default=['gauss','cov'])
    p.add_argument('--transfer',type=Path)
    args=p.parse_args(argv)
    if args.transfer:
        import json
        from beam_modes import ModalBeam
        plant=ModalBeam(64)
        noise=plant.noise(4096,964703)
        args.out.mkdir(parents=True,exist_ok=False)
        meta=dict(**metadata(),seed=964703,hash=hashlib.sha256(noise.tobytes()).hexdigest(),rows={})
        for model in args.models:
            ref=json.loads((args.transfer/('calibration_'+model)/'run.json').read_text())
            for d in [4,8,64]:
                tag=f'{model}_{d}'
                raw,row=rollout(ModalBeam(d),noise,model,ref['chosen'][model],plant)
                meta['rows'][tag]=row
                np.savez_compressed(args.out/f'{tag}.npz',**{k:v for k,v in raw.items() if k!='states'})
                write_json(args.out/'run.json',meta)
                print(tag,row['hit'],row['effort'],flush=True)
        return
    b=beam('middle')
    args.out.mkdir(parents=True,exist_ok=False)
    val=b.noise(args.calpaths,args.validation)
    meta=dict(**metadata(),validation=args.validation,calpaths=args.calpaths,
              grid=[],chosen={},tests={},solver_hash=hashlib.sha256(Path(__file__).with_name('lift_hybrid.py').read_bytes()).hexdigest())
    for model in args.models:
        for w in args.factors:
            raw,row=rollout(b,val,model,w)
            meta['grid'].append(row)
            print(model,w,row['hit'],row['effort'],flush=True)
            write_json(args.out/'run.json',meta)
        winner=min([r for r in meta['grid'] if r['model']==model],key=lambda r:(r['hit'],r['effort']))
        meta['chosen'][model]=winner['factor']
    for batch,seed,n in [('primary',964703,4096),('fresh',527541,8192)]:
        noise=b.noise(n,seed)
        out=dict(hash=hashlib.sha256(noise.tobytes()).hexdigest(),seed=seed,n=n,rows={})
        meta['tests'][batch]=out
        for model in args.models:
            for name,w in [(model+'_base',1),(model+'_tuned',meta['chosen'][model])]:
                raw,row=rollout(b,noise,model,w)
                out['rows'][name]=row
                np.savez_compressed(args.out/f'{batch}_{name}.npz',**{k:v for k,v in raw.items() if k!='states'})
                write_json(args.out/'run.json',meta)
                print(batch,name,w,row['hit'],row['effort'],flush=True)
