"""Optional action-cost tie breaking calibrated on separate paths, no refit of exit values."""
from beam_exit import Steps, vec, load_net
from beam_stage1 import Beam, summary, write_json
from beam_stage2 import metadata, SEEDS, N
from pathlib import Path
import json, argparse, hashlib
import numpy as np
import torch


def main(argv):
    p=argparse.ArgumentParser()
    for key in ['nets','out','mpc']:
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--calibration',type=Path)
    args=p.parse_args(argv)
    torch.set_float32_matmul_precision('highest')
    args.out.mkdir(exist_ok=False,parents=True)
    b=Beam(4,.36,1.10,N,8)
    ctrl=Steps(b,128,25,598123)
    ref=json.loads((args.mpc/'run.json').read_text())
    bound=next(r['effort'] for r in ref['grid'] if r['factor']==ref['chosen']['cov'])
    prices=[0.,.0003,.001,.003,.01,.03,.1]
    meta=dict(**metadata(),device=torch.cuda.get_device_name(0),cuda=torch.version.cuda,
              target_effort=bound,prices=prices,calibration=[],tests={})
    weights={seed:load_net(args.nets/f'net_{seed}.npz',64,4) for seed in SEEDS}
    def run(noise,prices):
        count=noise.shape[1]
        price=vec(np.repeat(prices,count))
        tiled=np.tile(noise,(1,len(prices),1))
        for seed,f in weights.items():
            def policy(k,x):
                return ctrl.policy(k,vec(x),f[k+1],price)[:,1].cpu().numpy().astype(float).clip(-b.cap,b.cap)
            raw=b.simulate(tiled,policy)
            for i,pen in enumerate(prices):
                cut={k:v.take(range(i*count,(i+1)*count),axis=0 if v.ndim==1 else 1)
                     for k,v in raw.items() if k!='states'}
                yield dict(seed=seed,price=pen,**summary(cut)),cut
    n=ref['calpaths']
    meta.update(cal_seed=ref['validation'],calpaths=n)
    if args.calibration:
        prev=json.loads((args.calibration/'run.json').read_text())
        assert prev['cal_seed']==ref['validation'] and prev['prices']==prices and prev['target_effort']==bound
        meta['calibration']=prev['calibration']
    else:
        for row,raw in run(b.noise(n,ref['validation']),prices):
            meta['calibration'].append(row)
    choices=[]
    for pen in prices:
        rows=[r for r in meta['calibration'] if r['price']==pen]
        effort=np.mean([r['effort'] for r in rows])
        hit=np.mean([r['hit'] for r in rows])
        if effort<=bound:
            choices.append((hit,effort,pen))
    best=min(choices)[-1]
    meta['chosen']=best
    print('chosen',best,'valid',choices,flush=True)
    write_json(args.out/'run.json',meta)
    for batch in ['primary','fresh']:
        spec=ref['tests'][batch]
        noise=b.noise(spec['n'],spec['seed'])
        # Check exact byte identity against the CUDA-environment run, then
        # replay all saved controls in a common CPU environment for comparison.
        digest=hashlib.sha256(noise.tobytes()).hexdigest()
        assert digest==json.loads((args.nets.parent/batch/'run.json').read_text())['hash']
        meta['tests'][batch]=dict(seed=spec['seed'],n=spec['n'],hash=digest,rows=[])
        for row,raw in run(noise,[best]):
            meta['tests'][batch]['rows'].append(row)
            np.savez_compressed(args.out/f"{batch}_{row['seed']}.npz",**raw)
            print(batch,row['seed'],row['hit'],row['effort'],flush=True)
            write_json(args.out/'run.json',meta)
