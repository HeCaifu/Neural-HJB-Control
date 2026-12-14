"""Test all truncations on the same 32-mode plant and quantify omitted motion."""
from beam_modes import ModalBeam, verify, metadata, write_json, summary, unpack, N
from lift_hybrid import Network, bounds, choice
from beam_stage2 import SEEDS
import numpy as np
from pathlib import Path
import argparse
import hashlib
import time


def evaluate(argv):
    p=argparse.ArgumentParser()
    p.add_argument('--nets',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--paths',type=int,default=4096)
    p.add_argument('--test',type=int,default=964703)
    p.add_argument('--sub',type=int,default=8)
    args=p.parse_args(argv)
    verify()
    args.out.mkdir(exist_ok=False,parents=True)
    full=ModalBeam(64,args.sub)
    noise=full.noise(args.paths,args.test)
    meta=dict(**metadata(),seed=args.test,n=args.paths,sub=args.sub,hash=hashlib.sha256(noise.tobytes()).hexdigest(),
              actuation=full.b[1::2].tolist(),freq=full.omega.tolist(),noise=full.sd.tolist(),records={},
              solver_hash=hashlib.sha256(Path(__file__).with_name('lift_hybrid.py').read_bytes()).hexdigest())
    write_json(args.out/'run.json',meta)

    def save(tag,d,ctrl,net=None,sha=None):
        tic=time.perf_counter()
        b=ModalBeam(d,args.sub)
        data=full.simulate(noise,lambda k,x:ctrl(k,np.ascontiguousarray(x[:,:d])))
        assert (abs(data['actions'])<=full.cap+1e-9).all()
        # The modal dynamics are block-diagonal. With identical inputs the
        # truncated model reproduces exactly the first d components.
        if d==64:
            own=data
        else:
            own=b.simulate(noise[:,:,:d],lambda k,x:data['actions'][k])
            np.testing.assert_allclose(own['states'],data['states'][:,:,:d],atol=1e-9)
        rec=dict(d=d,**summary(data),native=summary(own),hash=sha)
        rec['flipped']=float(np.mean(data['hit']!=own['hit']))
        if net is not None:
            w,t,a,lin,c=net[0]
            rec['V0']=float(b.offset[0]+b.sig**2*(np.maximum(t,0.)**2@a+c))
            rec['J_minus_V0']=rec['native']['cost']-rec['V0']
            rec['mc_se']=float(own['cost'].std(ddof=1)/np.sqrt(args.paths))
        if hasattr(ctrl,'plans'):
            rec['worst']=max(p.worst for p in ctrl.plans)
            assert rec['worst']<=2.01e-8
        if tag=='cov_16_lq_64':
            states=data['states']
            s=states@full.C[:2].T
            rec['omitted_signal_ratio']={d:float(np.linalg.norm(s-states[:,:,:d]@full.C[:2,:d].T)/np.linalg.norm(s))
                                         for d in [4,8,16,32,64]}
        np.savez_compressed(args.out/(tag+'.npz'),**{k:v for k,v in data.items() if k!='states'},
                            native_hit=own['hit'],native_cost=own['cost'])
        rec['seconds']=time.perf_counter()-tic
        meta['records'][tag]=rec
        write_json(args.out/'run.json',meta)
        print(tag,round(rec['cost'],7),round(rec['hit'],5),round(rec['flipped'],5),round(rec['seconds'],1),flush=True)

    for d in [4,8,16,32,64]:
        b=ModalBeam(d,args.sub)
        for seed in SEEDS:
            tag=f'd{d}_s{seed}'
            path=args.nets/f'seed{seed}'/(tag+'.npz')
            with np.load(path) as src:
                net=unpack(src)
            save(tag,d,Network(b,net,bounds(b,'nominal'),'one'),net,hashlib.sha256(path.read_bytes()).hexdigest())
    for d in [4,8,16,32,64]:
        b=ModalBeam(d,args.sub)
        for method in (['cov_16_lq','gauss_16_lq','lqr'] if d in (4,64) else ['cov_16_lq']):
            save(method+'_'+str(d),d,choice(b,bounds(b,'nominal'),method,None))
