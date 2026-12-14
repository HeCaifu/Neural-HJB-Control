"""Martingale estimates for box constraints and a deterministic open-loop comparator."""
from hjb_box import CAP, actuators, manifest
from hjb_sweep import T, LEVEL, system, DIMS, PROFILES, CLOCK, testing, logcosh
from pathlib import Path
import time
import argparse
import hashlib
import json
import numpy as np
from scipy.linalg import expm
from scipy.stats import qmc
from scipy.special import ndtri

GH, GW=np.polynomial.hermite.hermgauss(24)
GH*=np.sqrt(2)
GW/=np.sqrt(np.pi)


def sample(d,states):
    return testing(d)[:,:states]


def gauss_data(d,case,tau,steps,profile):
    A,g,m=system(d)
    n=d//2
    active=actuators(d,case)
    h=T*tau/steps
    F=expm(A*T*tau)
    E=expm(h*A)
    D=expm(.5*h*A)[:,n:]*LEVEL
    parts=[]
    for i in range(steps):
        rho=np.interp((i+.5)*tau/steps,np.arange(5)/4,profile)
        parts.append(D*np.sqrt(rho))
        D=E@D
    parts=parts[::-1]  # earliest action first, projected to terminal coordinates
    H=np.stack([b[:,active] for b in parts])
    stack=H.transpose(0,2,1).reshape(-1,d)
    return F,g,m,g*m,h,parts,H,stack


def deterministic(data,x,cap,iters=12):
    F,g,m,b,h,parts,H,stack=data
    y=x@F.T
    S=sum(D @ D.T for D in parts)*h
    gauss=GH*np.sqrt(b@S@b)
    avg=y.copy()
    for _ in range(iters):
        pv=avg*g-(np.tanh((avg@b)[:,None]+gauss)@GW)[:,None]*b
        action=np.clip(-pv @ stack.T,-cap,cap)
        avg=y+h*(action@stack)
    q=(avg@b)[:,None]+gauss
    v=.5*((avg**2)@g+(g*m)@m+g@S.diagonal()+h*(action**2).sum(1))-logcosh(q)@GW
    grad=(avg*g-(np.tanh(q)@GW)[:,None]*b)@F
    return v,grad,avg,action


def make_sample(data,case,paths,seed):
    F,g,m,b,h,parts,H,stack=data
    d=len(g)
    n=d//2
    count=len(parts)
    raw=ndtri(qmc.Sobol(count*n,scramble=True,seed=seed).random_base2(int(np.log2(paths))-1))
    raw=np.concatenate([raw,-raw]).reshape(paths,count,n)*np.sqrt(h)
    # Linear noise response only constructs a martingale, not a claim of linear feedback.
    S=np.zeros((d,d))
    K=[]
    var=[0.]
    for D,W in zip(reversed(parts),reversed(H)):
        k=np.linalg.solve(np.eye(d)+(.5 if 'B' in case else 1.)*S*g,D)
        K.append(k)
        var.append(var[-1]+h*np.linalg.norm(b@k)**2)
        S+=h*W@W.T
    var=var[::-1]
    K=K[::-1]
    w0=np.zeros((paths,d))
    w1=w0.copy()
    states=[]
    for j in range(count):
        states.append(w1)
        w0+=raw[:,j]@parts[j].T
        w1=w1+raw[:,j]@K[j].T
    kappa=np.linalg.norm(b@stack.T)**2*h
    alpha=1-kappa
    assert alpha>0
    # ||F' Hess(g) H|| is maximized at an endpoint of the Hessian's line segment.
    op=max(np.linalg.norm((F.T@(np.diag(g)-a*np.outer(b,b))) @ S @
                          ((np.diag(g)-a*np.outer(b,b))@F),ord=2)**.5 for a in (0,1))
    return states,w0,w1,var,alpha,S,op


def prepare_path(data,case,paths,seed):
    pack=make_sample(data,case,paths,seed)
    grid=np.linspace(-18,18,7201)
    tables=[np.tanh(grid[:,None]+GH*np.sqrt(v))@GW for v in pack[3][:-1]]
    return pack,grid,tables


def adjoint(data,x,case,paths,seed,cached=None):
    """Value by a feasible policy. Gradient by envelope with an a posteriori residual."""
    cap=CAP if 'B' in case else np.inf
    F,g,m,b,h,parts,H,stack=data
    _,_,mean,_=deterministic(data,x,cap)
    pack,grid,tables=prepare_path(data,case,paths,seed) if cached is None else cached
    states,w0,w1,var,alpha,S,op=pack
    ns=len(x)
    d=len(g)
    terminal=x@F.T
    control=np.empty((ns,paths,len(H),H.shape[2]))
    mean_b=mean@b
    for j,(Z,W) in enumerate(zip(states,H)):
        arg=mean_b[:,None]+(Z@b)[None,:]
        # Conditional expectation of tanh of the scalar Gaussian projection.
        # Interpolate a 1D table built by Gauss-Hermite integration.
        coef=np.interp(arg,grid,tables[j])
        h0=(mean*g)@W
        hz=(Z*g)@W
        u=(coef[:,:,None]*(b@W))-(h0[:,None]+hz)
        control[:,:,j]=np.clip(u,-cap,cap)
    u=control.reshape(ns,paths,-1)
    Y0=terminal[:,None]+w0
    Y=Y0+h*(u@stack)
    Yp=mean[:,None]+w1
    base_var=sum((b@D)@(b@D) for D in parts)*h
    base_trace=h*sum(g@(D*D).sum(1) for D in parts)
    mean0=.5*(terminal**2@g+g@m**2+base_trace)-logcosh((terminal@b)[:,None]+np.sqrt(base_var)*GH)@GW
    val=mean0+(.5*((Y-Y0)*(Y+Y0)@g+h*(u*u).sum(2))-logcosh(Y@b)+logcosh(Y0@b)).mean(1)
    e=(Y-Yp)*g-(np.tanh(Y@b)-np.tanh(Yp@b))[:,:,None]*b
    p0=mean*g-(np.tanh(mean_b[:,None]+np.sqrt(var[0])*GH)@GW)[:,None]*b
    grad=(p0+e.mean(1))@F
    eps2=((e@S)*e).sum(2).mean(1).clip(min=0.)
    return dict(value=val,grad=grad,gap=eps2/(2*alpha),
                grad_bound=op*np.sqrt(eps2)/alpha,alpha=np.full(ns,alpha))


def main(argv):
    a=argparse.ArgumentParser()
    a.add_argument('--out',type=Path,required=True)
    a.add_argument('--steps',type=int,default=48)
    a.add_argument('--paths',type=int,default=1024)
    a.add_argument('--states',type=int,default=16)
    a.add_argument('--seed',type=int,default=81003)
    a.add_argument('--profile',choices=list(PROFILES),default='flat')
    a.add_argument('--dims',nargs='+',type=int,default=DIMS)
    a.add_argument('--cases',nargs='+',default=['B','BC','C'])
    args=a.parse_args(argv)
    args.out.mkdir(exist_ok=False,parents=True)
    doc=manifest()
    doc.update(ref_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               clocks=CLOCK,steps=args.steps,paths=args.paths,states=args.states,seed=args.seed,
               selected=args.profile,seconds={})
    assert args.paths>=2 and not args.paths&(args.paths-1)
    for d in args.dims:
        for case in args.cases:
            name=f'{case}_{d}'
            start=time.perf_counter()
            res=[]
            for idx,(tau,xx) in enumerate(zip(CLOCK,sample(d,args.states))):
                data=gauss_data(d,case,tau,args.steps,PROFILES[args.profile])
                res.append(adjoint(data,xx,case,args.paths,args.seed+100*d+idx))
            pack={k:np.stack([r[k] for r in res]) for k in res[0]}
            assert all(np.isfinite(x).all() for x in pack.values())
            np.savez_compressed(args.out/(name+'.npz'),**pack)
            doc['seconds'][name]=time.perf_counter()-start
            (args.out/'reference.json').write_text(json.dumps(doc,indent=2),encoding='utf8')
            print(name,round(doc['seconds'][name],2),
                  round(100*np.linalg.norm(pack['gap'])/np.linalg.norm(pack['value']),4),
                  round(100*np.linalg.norm(pack['grad_bound'])/np.linalg.norm(pack['grad']),3),flush=True)
