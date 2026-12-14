"""Independent, frozen test. Only the noise seed changes, no controller selection."""
from beam_modes import ModalBeam, Beam, N, metadata, write_json
from beam_stage2 import SEEDS
from beam_exit import Steps, load_net, vec
from beam_exit_eval import rollout
from beam_findings import compare, sha, save_csv
from beam_stage1 import summary
from pathlib import Path
import argparse, torch, numpy as np, hashlib, time


def main(argv):
    p=argparse.ArgumentParser()
    for key in ('out','nets'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--seed',type=int,default=6918421)
    p.add_argument('--paths',type=int,default=8192)
    args=p.parse_args(argv)
    torch.set_float32_matmul_precision('highest')
    args.out.mkdir(exist_ok=False,parents=True)
    plan={4:[4],64:[4,8,64]}
    meta=dict(**metadata(),plan=plan,n=args.paths,test=args.seed,seeds=SEEDS,cov_factor=300,
              price=.001,quad=128,actions=25,rule=598123,device=torch.cuda.get_device_name(0),
              solver_sha=hashlib.sha256(Path(__file__).with_name('lift_hybrid.py').read_bytes()).hexdigest(),
              cuda=torch.version.cuda,weights={},hashes={},statistics={})
    write_json(args.out/'run.json',meta)
    rows,pairs=[],[]
    tic=time.perf_counter()
    for full,dims in plan.items():
        plant=ModalBeam(64) if full==64 else Beam(4,.36,1.1,N,8)
        noise=plant.noise(args.paths,args.seed)
        meta['hashes'][full]=sha(noise)
        records={}
        def save(label,raw):
            data={k:v for k,v in raw.items() if v.ndim==1}
            assert np.isfinite(data['cost']).all() and np.max(abs(raw['actions']))<=1.100001
            np.savez_compressed(args.out/f'{full}_{label}.npz',**data,actions=raw['actions'])
            meta['statistics'][f'{full}_{label}']=summary(raw)
            write_json(args.out/'run.json',meta)
            print(full,label,data['hit'].mean(),data['effort'].mean(),round(time.perf_counter()-tic,1),flush=True)
            return data
        for d in dims:
            b=ModalBeam(d) if d>4 else Beam(4,.36,1.1,N,8)
            if d==full or d==8:
                tag=f'cov{d}'
                raw,r=rollout(b,noise,'cov',300,plant)
                records[tag]=save(tag,raw)
            folder=args.nets/('primary' if d==4 else f'plant64_d{d}')
            ev=Steps(b,128,25,598123)
            price=vec(np.full(args.paths,.001))
            vals=[]
            for seed in SEEDS:
                tag=f'priced{d}_{seed}'
                w=folder/f'net_{seed}.npz'
                meta['weights'][tag]=hashlib.sha256(w.read_bytes()).hexdigest()
                net=load_net(w,64,d)
                def ctrl(k,x):
                    arr=ev.policy(k,vec(x[:,:d]),net[k+1],price)
                    return arr[:,1].cpu().numpy().astype(float).clip(-b.cap,b.cap)
                vals.append(save(tag,plant.simulate(noise,ctrl)))
            records[f'priced{d}']={k:np.mean([v[k] for v in vals],axis=0) for k in vals[0]}
        for tag,data in records.items():
            rows.append(dict(plant=full,method=tag,**summary(data)))
            if not tag.startswith('priced'):
                continue
            for ref,other in records.items():
                if ref!=tag:
                    pairs.append(dict(plant=full,method=tag,ref=ref,**compare(data,other)))
        save_csv(args.out/'results.csv',rows)
        save_csv(args.out/'paired.csv',pairs)
