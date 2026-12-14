"""Log-value fit on the nested plant of section 6, with replayed baselines."""
import time,sys,json,argparse,hashlib
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from beam_modes import ModalBeam,verify
from beam_logloss import fit,pack,SEEDS,metadata,write_json
from beam_ceiling import OLD,cert64,sha
from lift_hybrid import Network,bounds
import numpy as np

def worker(args):
    out,seed=args
    folder=out/f'seed{seed}'
    folder.mkdir()
    ref=json.loads((OLD/'primary'/'run.json').read_text())
    ns=argparse.Namespace(width=80,iterations=400,points=6144,batch=512)
    full=ModalBeam(64)
    noise=full.noise(ref['n'],ref['seed'])
    assert hashlib.sha256(noise.tobytes()).hexdigest()==ref['hash']
    report=dict(**metadata(),settings=vars(ns),seed=seed,noise_hash=ref['hash'],test=ref['seed'],trials={})
    for d in (64,4,8,16,32):
        b=ModalBeam(d)
        t=time.perf_counter()
        layers,stats=fit(b,seed,ns)
        seconds=time.perf_counter()-t
        tag=f'd{d}_s{seed}'
        f=folder/(tag+'.npz')
        np.savez_compressed(f,**pack(layers))
        ctrl=Network(b,layers,bounds(b,'nominal'),'one')
        data=full.simulate(noise,lambda k,x:ctrl(k,np.ascontiguousarray(x[:,:d])))
        np.savez_compressed(out/'primary'/(tag+'.npz'),**{k:v for k,v in data.items() if k!='states'})
        report['trials'][tag]=dict(train_s=seconds,layers=stats,weights_sha=sha(f),cost=data['cost'].mean(),success=1-data['hit'].mean())
        if d==64:
            lower,check=cert64(full,noise,layers,data)
            np.savez_compressed(folder/'dual.npz',lower=lower)
            report['audit']=check
        write_json(folder/'run.json',report)
        print('log',d,seed,seconds,data['cost'].mean(),1-data['hit'].mean(),flush=True)

def main(argv):
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--worker',type=int,choices=SEEDS)
    a=p.parse_args(argv)
    if a.worker:
        worker((a.out,a.worker))
        return
    verify()
    (a.out/'primary').mkdir(parents=True,exist_ok=False)
    write_json(a.out/'meta.json',dict(**metadata(),seeds=SEEDS))
    def start(seed):
        subprocess.run([sys.executable,'experiments/compare.py','--beam-logdims','--out',str(a.out),'--worker',str(seed)],check=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(start,SEEDS))
