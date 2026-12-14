"""Independent numerical checks of grid DP, exact local enumeration and held-out residual."""
import itertools,time
import numpy as np
from scipy.signal import fftconvolve
from scipy.ndimage import map_coordinates
from scan import s,stats

def grid(dx,x0,inc,net):
    start=time.perf_counter()
    m=round(16/dx)
    c=np.arange(-m,m+1)*dx
    a=c[:,None]
    sd=np.sqrt(s.H)
    one=s.plus(a-s.M/2,sd)+s.plus(-a.T-s.M/2,sd)+s.plus(a.T-a-s.M,np.sqrt(2)*sd)
    p=np.exp(-.5*(c/sd)**2)
    p=p/p.sum()
    p=p[np.abs(c)<7]
    r=round(s.STEP/dx)
    def interp(f,x):
        return map_coordinates(f,(x.T/dx+m),order=1,mode="nearest")
    v=np.zeros_like(one)
    tables=[]
    for k in range(len(inc)):
        q=one+fftconvolve(fftconvolve(v,p[:,None],mode="same"),p[None,:],mode="same")
        tables.append(q.astype(np.float32))
        for ax in [0,1]:
            q=np.minimum(q,np.minimum(np.roll(q,r,axis=ax),np.roll(q,-r,axis=ax)))
        v=q
    pred=s.DS*interp(v,x0)
    elapsed=time.perf_counter()-start
    rows=np.arange(len(x0))
    shifts=np.array(list(itertools.product(s.ACTIONS,repeat=2)))
    res={}
    allcost=[]
    for key in ["grid","net","one","track"]:
        x=x0.copy()
        loss=np.zeros(len(x))
        for k,noise in zip(range(len(inc),0,-1),inc):
            if key=="grid":
                score=np.stack([interp(tables[k-1],x+u) for u in shifts],1)
                u=shifts[score.argmin(1)]
            if key=="net":u=s.choose(x,net[k])[1]
            if key=="one":u=s.choose(x,net[1])[1]
            if key=="track":u=np.clip(np.rint(-x/s.STEP),-1,1)*s.STEP
            x+=u+noise
            loss+=s.DS*s.geometric(x)
        allcost.append(loss)
        res[key]=stats(loss)
        res[key+"-grid"]=stats(loss-allcost[0])
    tab=tables[-1]
    est,grad=s.valgrad(x0,net[-1])
    ref=interp(tab,x0)
    gg=np.stack([interp(v,x0) for v in np.gradient(tab,dx)],1)
    res.update(mean_pred=stats(pred),seconds=elapsed,rmse_q=float(np.mean(((est-ref)*s.DS)**2)**.5),
               rmse_grad=float(np.mean(((grad-gg)*s.DS)**2)**.5),grad_rms=float(np.mean((gg*s.DS)**2)**.5))
    return res

def check(a):
    rng=np.random.default_rng(a.seed)
    out={}
    net=s.load(a.out/f"net{a.seeds[0]}.npz",a.n)
    if a.d==2:
        x0=rng.normal(0,s.SD0,(a.paths,2))
        inc=rng.normal(0,np.sqrt(s.H),(a.n,a.paths,2))
        for dx in [.1,.05,.025]:
            out[dx]=grid(dx,x0,inc,net)
            print(dx,out[dx],flush=True)
        return out
    x=rng.normal(size=(20,4))
    acts=np.array(list(itertools.product(s.ACTIONS,repeat=4)))
    q=s.valgrad((x[:,None,:]+acts).reshape(-1,4),net[-1])[0].reshape(len(x),-1)
    out["enumeration_error"]=float(np.max(np.abs(q.min(1)-s.choose(x,net[-1])[0])))
    x=rng.normal(size=(16,3))
    for h in [1,2,3]:
        seq=np.array(list(itertools.product(s.ACTIONS,repeat=h*3))).reshape(-1,h,3)
        z=x[:,None,None,:]+seq.cumsum(1)
        m=s.gap(z)-np.array([s.M/2,s.M,s.M,s.M/2])
        sd=np.sqrt(s.H*np.arange(1,h+1)[:,None]*np.array([1,2,2,1]))
        q=s.plus(m,sd).sum((2,3))
        sel=s.mpc(x,s.plan_tables(h))
        cond=(seq[None,:,0,:]==sel[:,None,:]).all(2)
        out["mpc_regret_"+str(h)]=float(np.max(np.where(cond,q,np.inf).min(1)-q.min(1)))
    z=rng.normal(0,.9,(256,a.d))
    res={}
    for k in [2,4,8,a.n]:
        target,der=s.targets(z,net[k-1],rng,256)
        v,g=s.valgrad(z,net[k])
        base,gb=s.valgrad(z,net[1])
        err=(v-base-target)*s.DS
        ge=(g-gb-der)*s.DS
        res[k]=dict(mean=stats(err),rmse=float(np.mean(err**2)**.5),
                    grad_rmse=float(np.mean(ge**2)**.5),grad_rms=float(np.mean(((gb+der)*s.DS)**2)**.5))
    out["residual"]=res
    # Relax all actuation bounds. Conditional sum of pre-innovation gap offsets is -d*M.
    sd_sum=np.sqrt(s.H)*(2+np.sqrt(2)*(a.d-1))
    out["unconstrained_lower_proxy"]=float(a.n*s.DS*s.plus(-a.d*s.M,sd_sum))
    return out
