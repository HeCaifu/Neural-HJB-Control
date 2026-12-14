"""Additional stochastic MPC comparator: propagate covariance under future LQR feedback."""
from beam_stage1 import (SIGMAS,CAPS,Beam,T, R, PENALTY, condensed, write_json,
                         summary, expected_positive)
import json, hashlib, sys, argparse, platform, time, subprocess
from pathlib import Path
import numpy as np
import scipy


class CovarianceMPC:
    def __init__(self,b):
        self.b=b
        self.stats=[]
        self.prior=None

    def __call__(self,k,x):
        b=self.b
        H,L,C,Z,_,w,margin=condensed(b,k)
        # Mean inputs satisfy the actuator bound. Only a forecast of future variance
        # uses unsaturated feedback. Reoptimize after every realized observation.
        S=np.zeros_like(b.W)
        sd=[]
        for i in range(k,b.N):
            Fcl=b.F-np.outer(b.D,b.K[i])
            S=Fcl@S@Fcl.T+b.W
            sd.extend(np.sqrt((b.C@S@b.C.T).diagonal()))
        sd=np.asarray(sd)
        weighted=Z*w[:,None]
        M=x@C.T-margin
        f=x@L
        lip=np.linalg.eigvalsh(H+Z.T@weighted)[-1]
        mu=b.h*R
        beta=(np.sqrt(lip)-np.sqrt(mu))/(np.sqrt(lip)+np.sqrt(mu))
        def gradient(u,idx):
            return u@H+f[idx]+expected_positive(M[idx]+u@Z.T,sd)@weighted
        v=np.zeros_like(f) if k==0 else self.prior[:,1:]
        sol=np.empty_like(f)
        idx=np.arange(len(x))
        y=v
        gap=np.empty(len(x))
        for step in range(1,501):
            u=np.clip(y-gradient(y,idx)/lip,-b.cap,b.cap)
            y=u+beta*(u-v)
            v=u
            if step%10==0:
                g=gradient(u,idx)
                dv=np.clip(u-g/mu,-b.cap,b.cap)-u
                err=-np.sum(dv*(g+.5*mu*dv),1)
                done=(err<1e-9)|(step==500)
                sol[idx[done]]=u[done]
                gap[idx[done]]=err[done]
                if done.all():
                    break
                idx,v,y=idx[~done],u[~done],y[~done]
        self.stats.append(float(gap.max()))
        self.prior=sol
        return sol[:,0]


def main(argv):
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--seed',type=int,default=964703)
    parser.add_argument('--steps',type=int,default=16)
    parser.add_argument('--sub',type=int,default=8)
    parser.add_argument('--paths',type=int,default=4096)
    parser.add_argument('--sigmas',type=float,nargs='+',default=SIGMAS)
    parser.add_argument('--caps',type=float,nargs='+',default=CAPS)
    args=parser.parse_args(argv)
    args.out.mkdir(parents=True,exist_ok=False)
    time0=time.perf_counter()
    meta=dict(seed=args.seed,paths=args.paths,steps=args.steps,sub=args.sub,T=T,R=R,penalty=PENALTY,
        command=subprocess.list2cmdline(['python',*sys.argv]),python=sys.version,system=platform.platform(),
        numpy=np.__version__,scipy=scipy.__version__,threads=1,
        source={k:hashlib.sha256((Path(__file__).parent/k).read_bytes()).hexdigest()
                     for k in ['beam_stage1.py','lift_mpc.py']},results={})
    for sig in args.sigmas:
        for cap in args.caps:
            b=Beam(4,sig,cap,args.steps,args.sub)
            noise=b.noise(args.paths,args.seed)
            start=time.perf_counter()
            ctrl=CovarianceMPC(b)
            data=b.simulate(noise,ctrl)
            name=f'd4_s{sig:g}_c{cap:g}'
            rec=dict(**summary(data),max_solver_gap=max(ctrl.stats),elapsed_s=time.perf_counter()-start,
                     noise_hash=hashlib.sha256(noise.tobytes()).hexdigest())
            print(name,round(rec['cost'],8),round(rec['hit'],5),round(rec['elapsed_s'],2),flush=True)
            np.savez_compressed(args.out/(name+'.npz'),**{k:v for k,v in data.items() if v.ndim==1})
            meta['results'][name]=rec
            meta['total_s']=time.perf_counter()-time0
            write_json(args.out/'run.json',meta)
