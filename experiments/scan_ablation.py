"""Hold-out evaluation of non-neural Bellman regression and independent replanning."""
import numpy as np
import torch
import time
from scan import s,stats

# Piecewise quadratic basis. Terms start at knot locations 0.5 m apart.
def basis(t):
    k=torch.arange(-5.,5.1,.5,dtype=torch.double)
    r=torch.relu(t[...,None]-k)
    return torch.cat((t[...,None],r.square()),-1),torch.cat((torch.ones_like(t[...,None]),2*r),-1)

def regression(x,v,g,ridge):
    t=torch.tensor(x)
    b,d=t.shape
    # Node term is even.
    p,dp=basis(torch.diff(t))
    e,de=basis(torch.stack([t[:,0],-t[:,-1]],1))
    m,dm=basis(t)
    l,dl=basis(-t)
    cols=p.shape[-1]
    A=torch.zeros(b,d+1,1+3*cols,dtype=torch.double)
    A[:,0,0]=1
    f,h,a=A[:,:,1:].split(cols,-1)
    f[:,0]=p.sum(1)
    f[:,1:-1]-=dp
    f[:,2:]+=dp
    h[:,0]=e.sum(1)
    h[:,1]=de[:,0]
    h[:,-1]=-de[:,1]
    a[:,0]=(m+l).sum(1)/2
    a[:,1:]=(dm-dl)/2
    mat=A.flatten(0,1)
    rhs=torch.tensor(np.column_stack([v,g])).ravel()
    return torch.linalg.solve(mat.T@mat+ridge*torch.eye(mat.shape[1],dtype=torch.double),mat.T@rhs)

def tabulate(coef,d):
    f=basis(torch.tensor(s.TABLE))[0]
    r=(f@coef[1:].reshape(3,-1).T).numpy()
    p,e,a=s.tables()[:3]
    p+=r[:,0]
    e+=r[:,1]
    a+=(r[:,2]+r[::-1,2])*.5+coef[0].item()/d
    return p,e,a,*(np.gradient(t,.001) for t in (p,e,a))

def fitted(a,seed):
    rng=np.random.default_rng(seed)
    tabs=[None,s.tables()]
    weights=[]
    t=time.perf_counter()
    for k in range(2,a.n+1):
        z=rng.normal(size=(4096,a.d))*rng.uniform(.35,1.55,(4096,1))
        v,g=s.targets(z,tabs[-1],rng,8)
        c=regression(z,v,g,a.ridge)
        tabs.append(tabulate(c,a.d))
        weights.append(c.tolist())
    return tabs,weights,time.perf_counter()-t

def experiment(a):
    result={"coefficients":{},"fit_seconds":{}}
    models={}
    for seed in a.seeds:
        tabs,coef,dt=fitted(a,seed)
        result["coefficients"][seed]=coef
        result["fit_seconds"][seed]=dt
        print(seed,dt,flush=True)
        models["spline"+str(seed)]=tabs
        models["net"+str(seed)]=s.load(a.out/f"net{seed}.npz",a.n)
    models["myopic"]=[None]+[s.tables()]*a.n
    models["track"]=None
    # Same test set across all fitted models. One-step uses the identical chain routine.
    rng=np.random.default_rng(a.seed)
    x0=rng.normal(0,s.SD0,(a.paths,a.d))
    sub=16
    eps=rng.normal(0,np.sqrt(s.H/sub),(a.n,sub,a.paths,a.d))
    out={}
    latency={}
    for key,tabs in models.items():
        x=x0.copy()
        y=np.zeros((a.paths,4))
        for j in range(a.n):
            if tabs is not None: u=s.choose(x,tabs[a.n-j])[1]
            else: u=np.clip(np.rint(-x/s.STEP),-1,1)*s.STEP
            y[:,3]+=np.abs(u).sum(1)
            for r in range(sub):
                x+=u/sub+eps[j,r]
                area=s.geometric(x)*s.DS
                y[:,1]+=area/sub
                if r%2:y[:,2]+=2*area/sub
            y[:,0]+=area
        out[key]=y
        print(key,y.mean(0),flush=True)
    # Interleave implementations. The table layout and evaluator are identical.
    times={key:[] for key in models}
    for j in range(560):
        for key in rng.permutation(list(models)):
            x=x0[j%a.paths:j%a.paths+1]
            t=time.perf_counter_ns()
            if key=="track":u=np.clip(np.rint(-x/s.STEP),-1,1)*s.STEP
            else:u=s.choose(x,models[key][a.n-j%a.n])[1]
            if j>=48:times[key].append((time.perf_counter_ns()-t)/1e3)
    result["latency_us"]={k:np.percentile(t,[50,95]).tolist() for k,t in times.items()}
    result["summary"]={k:[stats(q) for q in y.T] for k,y in out.items()}
    result["paired"]={k+"-"+m:[stats(q) for q in (y-out[m]).T] for k,y in out.items() for m in out if k!=m}
    return result
