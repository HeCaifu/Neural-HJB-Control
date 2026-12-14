"""Different known intensity curves at every query, full horizon. No repeated PDE profile."""
from hjb_sweep import (DIMS, LEVEL, T, SEEDS, system, metrics, info, exact, mixture, Trial)
from hjb_structured import CoeffPINN
from hjb_sweep_eval import median_time
from pathlib import Path
from scipy.linalg import expm
import numpy as np
import torch
import argparse
import json
import subprocess
import sys
import time
import hashlib


def integrate(d,order):
    # C(f) is linear in the five intensity samples. Reuse five matrix moments.
    A,g,m=system(d)
    cov=np.zeros((5,d,d))
    grid,wt=np.polynomial.legendre.leggauss(order)
    for j in range(4):
        for z,w in zip(grid,wt):
            t=(z+1)/2
            M=expm(A*T*(j+t)/4)[:,d//2:]
            c=M @ M.T*(w*T*LEVEL**2/8)
            cov[j]+=(1-t)*c
            cov[j+1]+=t*c
    F=expm(A*T)
    ginv=np.diag(1/g)
    def query(x,f):
        C=ginv+(f @ cov.reshape(5,-1)).reshape(len(f),d,d)
        mean=x @ F.T
        # Only two right hand sides are needed, irrespective of d.
        y=np.stack([mean,np.broadcast_to(m,mean.shape)],axis=2)
        G=np.linalg.solve(C,y)
        px=G[:,:,0]
        r=G[:,:,1]
        z=(mean*r).sum(1)
        c=.5*(np.linalg.slogdet(C)[1]+np.log(g).sum()+(m*r).sum(1))
        vals=c+.5*(mean*px).sum(1)-np.logaddexp(z,-z)+np.log(2.)
        grads=(px-r*np.tanh(z)[:,None]) @ F
        return vals,grads
    return query,sum(a.nbytes for a in [F,cov,g,ginv,m])


def batched_rk(d,steps):
    A,g,mu=system(d)
    n=d//2
    state=np.zeros((d+1,d+1))
    state[:d,:d]=np.diag(g)
    state[:d,d]=state[d,:d]=g*mu
    state[d,d]=mu@(g*mu)
    op=np.pad(A,((0,1),(0,1)))
    def rhs(u,rho):
        z=u@op
        du=z+z.transpose(0,2,1)-rho[:,None,None]*(u[:,:,n:d]@u[:,n:d,:])
        du[:,d,d]+=rho*np.trace(u[:,n:d,n:d],axis1=1,axis2=2)
        return T*du
    def query(x,f):
        u=np.broadcast_to(state,(len(x),d+1,d+1))
        for i in range(steps):
            j=int(4*i/steps)
            alpha=4*i/steps-j
            a=LEVEL**2*((1-alpha)*f[:,j]+alpha*f[:,j+1])
            df=LEVEL**2*(4/steps)*(f[:,j+1]-f[:,j])
            k1=rhs(u,a)
            k2=rhs(u+.5/steps*k1,a+.5*df)
            k3=rhs(u+.5/steps*k2,a+.5*df)
            k4=rhs(u+1./steps*k3,a+df)
            u=u+(k1+2*k2+2*k3+k4)/(6*steps)
        r=u[:,:d,d]
        px=(u[:,:d,:d]@x[:,:,None]).squeeze(-1)
        z=(x*r).sum(1)
        val=.5*(u[:,d,d]+(px*x).sum(1))-np.logaddexp(z,-z)+np.log(2.)
        return val,px-r*np.tanh(z)[:,None]
    return query,op.nbytes+state.nbytes


def neural(folder,d,seed,structured):
    model=(CoeffPINN if structured else Trial)(d,True)
    model.load_state_dict(torch.load(folder/f'deeponet_{d}_{seed}.pt',weights_only=True))
    model.eval().requires_grad_(False)
    def query(x,f):
        xx=torch.as_tensor(x,dtype=torch.float32)
        signal=torch.as_tensor(f,dtype=torch.float32)
        v,g=model(xx,xx.new_ones(len(x),1),signal)
        return v.numpy(),g.numpy()
    return query


def main(argv):
    parser=argparse.ArgumentParser()
    for arg in ('raw','structured','out'):
        parser.add_argument('--'+arg,type=Path,required=True)
    args=parser.parse_args(argv)
    args.out.mkdir(parents=True,exist_ok=False)
    stats=info(subprocess.list2cmdline(['python', *sys.argv]))
    for k in ('clock','profiles','test_seed','samples_per_time'):
        stats.pop(k)
    stats.update(family_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                 n=256, seed='28314+d', tau=1., rows=[], ref_check={})
    for d in DIMS:
        rng=np.random.default_rng(28314+d)
        x=rng.uniform(-1,1,(256,d))
        f=rng.uniform(.5,1.5,(256,5))
        ref=integrate(d,16)[0](x,f)
        check=mixture(x[:1],*exact(d,f[0],clock=[1])[0])
        cross=max(np.max(abs(v[:1]-w)) for v,w in zip(ref,check))
        assert cross<1.e-10
        stats['ref_check'][d]=float(cross)
        def record(q,m,s,setup,store):
            pred=q(x,f)
            row=metrics(pred,ref)
            row.update(method=m,d=d,seed=s,setup_s=setup,storage_bytes=store,
                       query1_us=median_time(lambda:q(x[:1],f[:1]),21)*1e6,
                       query64_us=median_time(lambda:q(x[:64],f[:64]),7)*1e6)
            stats['rows'].append(row)
        for m,fn in [('RK4',lambda:batched_rk(d,4)),('RK16',lambda:batched_rk(d,16)),
                     ('covariance',lambda:integrate(d,6))]:
            setup=median_time(fn,5)
            q,store=fn()
            record(q,m,0,setup,store)
        for folder,flag in [(args.raw,False),(args.structured,True)]:
            path=folder/'deeponet'
            log=json.loads((path/('results.json' if flag else 'fit.json')).read_text())
            for seed in SEEDS:
                meta=log['runs'][f'deeponet_{d}_{seed}']
                q=neural(path,d,seed,flag)
                record(q,'struct_deeponet' if flag else 'deeponet',seed,
                       meta['setup_s' if flag else 'seconds'],meta['storage_bytes' if flag else 'saved_bytes'])
        (args.out/'family.json').write_text(json.dumps(stats,indent=2),encoding='utf8')
        print('new-profile comparison finished',d,flush=True)
