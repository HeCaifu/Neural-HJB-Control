"""Parametric numerical comparison. Cache RK4 results for the five profile coordinates."""
from hjb_sweep import (T, LEVEL, DIMS, SEEDS, info, metrics, system)
from hjb_family import neural, batched_rk, integrate
from hjb_sweep_eval import median_time
from pathlib import Path
import argparse
import json
import sys
import subprocess
import hashlib
import time
import numpy as np


def snapshot(d,signal,steps):
    A,g,m=system(d)
    n=d//2
    P=np.diag(g)
    r=g*m
    c=.5*m@r
    def field(triple,t):
        P,r,c=triple
        rho=LEVEL**2*np.interp(t,[0,.25,.5,.75,1],signal)
        U=P[:,n:]
        L=P@A
        return (L.T+L-rho*(U@U.T), A.T@r-rho*(U@r[n:]),
                .5*rho*(np.trace(P[n:,n:])-r[n:]@r[n:]))
    state=(P,r,c)
    h=1/steps
    def add(k,scale):
        return tuple(x+scale*h*T*u for x,u in zip(state,k))
    for i in range(steps):
        k1=field(state,i*h)
        k2=field(add(k1,.5),(i+.5)*h)
        k3=field(add(k2,.5),(i+.5)*h)
        k4=field(add(k3,1.),(i+1)*h)
        state=add(tuple(l+2*a+2*b+e for l,a,b,e in zip(k1,k2,k3,k4)),1/6)
    return state


def surrogate(d,steps):
    # First-order response surface. Ten axial solves plus the center.
    center=np.ones(5)
    cols=[snapshot(d,center,steps)]
    for v in np.eye(5)*.5:
        plus=snapshot(d,center+v,steps)
        minus=snapshot(d,center-v,steps)
        cols.append(tuple(a-b for a,b in zip(plus,minus)))
    P,r,c=map(np.stack,zip(*cols))
    mats=P.transpose(1,0,2).copy().reshape(d,6*d)
    def query(x,f):
        alpha=np.concatenate((np.ones((len(x),1)),f-1),axis=1)
        px=(x@mats).reshape(len(x),6,d)
        xp=np.einsum('ni,nij->nj',alpha,px)
        v=alpha@r
        z=np.einsum('ij,ij->i',v,x)
        return (.5*np.einsum('ij,ij->i',x,xp)+alpha@c-np.logaddexp(z,-z)+np.log(2),
                xp-np.tanh(z)[:,None]*v)
    return query,mats.nbytes+r.nbytes+c.nbytes


def main(argv):
    a=argparse.ArgumentParser()
    a.add_argument('--structured',type=Path,required=True)
    a.add_argument('--out',type=Path,required=True)
    args=a.parse_args(argv)
    args.out.mkdir(parents=True,exist_ok=False)
    stats=info(subprocess.list2cmdline(['python',*sys.argv]))
    for k in ('clock','profiles','test_seed','samples_per_time'):
        stats.pop(k)
    stats.update(rows=[],seed='28314+d',n=256,tau=1.,
                 source_hash_surrogate=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    log=json.loads((args.structured/'deeponet/results.json').read_text())
    for d in DIMS:
        rng=np.random.default_rng(28314+d)
        x=rng.uniform(-1,1,(256,d))
        f=rng.uniform(.5,1.5,(256,5))
        ref=integrate(d,16)[0](x,f)
        for m in ['linear4','linear16','covariance','struct_deeponet']:
            for seed in (SEEDS if m=='struct_deeponet' else [0]):
                if seed:
                    q=neural(args.structured/'deeponet',d,seed,True)
                    meta=log['runs'][f'deeponet_{d}_{seed}']
                    setup=meta['setup_s']
                    store=meta['storage_bytes']
                else:
                    build=(lambda:integrate(d,6)) if m=='covariance' else (lambda:surrogate(d,int(m[6:])))
                    setup=median_time(build,3)
                    q,store=build()
                if m.startswith('linear'):
                    trial=batched_rk(d,int(m[6:]))[0](x[:5],np.ones((5,5)))
                    val=q(x[:5],np.ones((5,5)))
                    assert max(np.max(abs(a-b)) for a,b in zip(val,trial))<1.e-10
                row=metrics(q(x,f),ref)
                row.update(d=d,seed=seed,method=m,setup_s=setup,storage_bytes=store,
                           query1_us=1e6*median_time(lambda:q(x[:1],f[:1]),51),
                           query64_us=1e6*median_time(lambda:q(x[:64],f[:64]),21))
                stats['rows'].append(row)
        (args.out/'surrogate.json').write_text(json.dumps(stats,indent=2),encoding='utf8')
        print(d,flush=True)
