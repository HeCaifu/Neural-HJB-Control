"""Path maximum and effort in the sampled stochastic Bellman recursion."""
from three_models import route, PROFILES, ModalBeam, save, write_json, verify
from beam_stage2 import metadata
from beam_exit import Steps, vec, model
from pathlib import Path
from scipy.special import ndtri
import numpy as np
import argparse, hashlib, time, json, sys
import torch
from torch import nn

D0=.02
COST=.01
FIRST=[(.1,.25,.2),(.1,.25,.6),(.1,.25,1.5),(1.,.25,.4),(.05,1.,.6)]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def channel(v,m):
    # Rows of the neural input use scaled displacement/velocity and peak.
    return torch.cat((v,m/D0,(m>0).to(v.dtype)),dim=-1)


def increment(m,z,a,b):
    # Never subtract two large squared peaks. The record increment is nonnegative.
    p=(z-m).clamp_min(0.)/D0
    return a*((m==0)&(z>0)).to(m.dtype)+p*(1.+b*(2.*m/D0+p))


def value(net,x,m):
    z=net(channel(x,m)).squeeze(-1)
    return COST*torch.expm1(z.clamp(0.,16.))


class Joint(Steps):
    def __init__(self,b,p,na,seed,weights):
        super().__init__(b,p,na,seed)
        self.bounds=vec(b.fine)
        self.a,self.b2,self.rho=weights[:3]
        self.area=weights[3] if len(weights)>3 else 0.

    @torch.no_grad()
    def choose(self,k,x,m,future):
        a=self.actions
        noise,end=self.quad[k]
        answers=[]
        m=m.reshape(-1)
        width=max(32,393216//(len(a)*len(noise)))
        pos=0
        for v in x.split(width):
            r=m[pos:pos+len(v),None,None]
            pos+=len(v)
            xu=torch.cat((v[:,None,:].expand(-1,len(a),-1),
                          a[None,:,None].expand(len(v),-1,1)),2)
            mean=xu@self.signal-self.bounds[k]
            excess=mean[:,:,None,:]+noise
            z=excess.amax(-1).clamp_min_(0.)
            cost=increment(r,z,self.a,self.b2)
            if self.area:
                trace=excess.unflatten(-1,(8,4)).amax(-1).clamp_min_(0.)
                cost+=self.area*(trace/D0).square().mean(-1)
            if future is not None:
                nxt=(xu@self.next)[:,:,None,:]+end
                mp=torch.maximum(r,z)
                c=value(future,nxt.reshape(-1,self.b.d),mp.reshape(-1,1))
                cost+=c.reshape_as(z)
            q=cost.mean(-1)+(.009*self.rho)*a.square()
            y,j=q.min(1)
            answers.append(torch.stack((y,a[j]),1))
        return torch.cat(answers)


def bank(b,n,seed):
    rng=np.random.default_rng(seed)
    L=np.linalg.cholesky(b.W)
    x=rng.normal(size=(n,b.d))*b.sig*.46*b.sample_scale
    for k in range(b.N):
        z=x.copy()
        z[n//2:]=rng.normal(size=(n-n//2,b.d))*b.sig*.72*b.sample_scale
        ratio=(z@b.C.T/b.edges[k]).max(1)
        # Keep some outside states for the recovery branch.
        inside=(ratio>=1)&(rng.random(n)<.68)
        z[inside]*=(rng.uniform(.60,.999,inside.sum())/ratio[inside])[:,None]
        g=np.maximum(0.,(z@b.C.T-b.edges[k]).max(1))
        m=np.where(rng.random(n)<.24,rng.exponential(.022,n).clip(max=.14),0.)
        m=np.maximum(g,m)
        yield z,m
        u=np.clip(-x@b.K[k]+rng.normal(size=n)*.30,-b.cap,b.cap)
        x=x@b.F.T+u[:,None]*b.D+rng.normal(size=x.shape)@L.T


def weight_id(coef):
    return '_'.join(format(i,'g') for i in coef)


def train(a,coef,step_class=Joint):
    root=a.out/weight_id(coef)
    root.mkdir()
    write_json(root/'settings.json',dict(weights=coef,seed=a.seed,points=a.points,
             steps=a.steps,actions=17,quad=64,width=64,d0=D0,scale=COST))
    for j in range(3):
        start=time.perf_counter()
        b=route(8,j)
        seed=a.seed+23*j+104
        torch.manual_seed(seed)
        states=list(bank(b,a.points,seed))
        step=step_class(b,64,17,seed+2300,coef)
        raw={}
        info=[]
        future=None
        # W_0 is not needed when the external MPC takes the fork decision.
        for k in reversed(range(1,b.N)):
            z,m=map(vec,states[k])
            y=step.choose(k,z,m,future)[:,0]
            xx=channel(z/b.sig,m[:,None])
            t=torch.log1p(y/COST)
            f=model(64,10)
            opt=torch.optim.Adam(f.parameters(),lr=.006,fused=True)
            for i in range(a.steps):
                ids=torch.randint(len(xx),(768,),device='cuda')
                opt.param_groups[0]['lr']=.00025+.00575*.5*(1+np.cos(np.pi*i/a.steps))
                loss=(f(xx[ids])[:,0]-t[ids]).square().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            with torch.no_grad():
                p=f(xx)[:,0]
                assert torch.isfinite(p).all() and torch.isfinite(y).all() and y.min()>=0
                info.append(dict(k=k,mean=float(y.mean()),rmse_log=float((p-t).square().mean().sqrt()),
                                 max_log=float(p.max()),after=float((m>0).float().mean())))
            future=f.eval()
            for s,w in f.state_dict().items():raw[f'{k}_{s}']=w.detach().cpu().numpy()
        np.savez_compressed(root/f'r{j}.npz',**raw)
        save(root/f'fit{j}.csv',info)
        print('trained',coef,j,round(time.perf_counter()-start,2),flush=True)


def check():
    verify()
    # Peak increments telescope, including a record tied after a prior alarm.
    levels=torch.tensor([[0.,.01,.003,.01,.02],[.04,.01,.005,.02,.006],[0.]*5],dtype=torch.float64)
    m=torch.zeros(3,dtype=torch.float64)
    y=m.clone()
    for z in levels.T:
        y+=increment(m,z,.4,.5)
        m=torch.maximum(m,z)
    torch.testing.assert_close(y,.4*(m>0).double()+m/D0+.5*(m/D0)**2)
    # Independent direct physical rollout for a small quadrature with a nonzero tail.
    b=route(8,1)
    q=Joint(b,8,5,1132,(.4,.5,.6))
    x=np.random.default_rng(44).normal(size=(17,8))*.30
    peak=np.linspace(0,.03,17)
    peak[:9]=0
    from scipy.stats import qmc
    k=4
    normals=ndtri(qmc.Sobol(64,scramble=True,seed=1132+103*k).random_base2(3).clip(1e-12,1-1e-12))
    def tail(z):
        return .2+z[:,:1].square()+.10*z[:,8:9]+.15*z[:,9:]
    allq=[]
    area=[]
    for u in np.linspace(-1.1,1.1,5):
        p=x[:,None,:]
        high=peak[:,None]
        total=0.
        for i in range(8):
            p=p@b.Fs.T+b.Ds*u+normals[:,8*i:8*(i+1)]@b.Ls.T
            high=np.maximum(high,(p@b.C.T-b.fine[k,i*4:i*4+4]).max(-1))
            g=(p@b.C.T-b.fine[k,i*4:i*4+4]).max(-1).clip(min=0)
            total=total+(g/D0)**2/8
        area.append(total.mean(1))
        def G(m):return .4*(m>0)+m/D0+.5*(m/D0)**2
        t=COST*np.expm1((.2+(p[:,:,0]/b.sig)**2+.10*high/D0+.15*(high>0)).clip(0,16))
        allq.append((G(high)-G(peak[:,None])+t).mean(1)+.009*.6*u*u)
    result=q.choose(k,vec(x),vec(peak),tail).cpu().numpy()
    np.testing.assert_allclose(result[:,0],np.min(allq,0),atol=2e-5,rtol=1.e-5)
    np.testing.assert_allclose(result[:,1],np.linspace(-1.1,1.1,5)[np.argmin(allq,0)],atol=1e-6)
    q.area=1.
    result=q.choose(k,vec(x),vec(peak),tail).cpu().numpy()
    np.testing.assert_allclose(result[:,0],np.min(np.add(allq,area),0),atol=2.e-5,rtol=1.e-5)
    print('peak, flags, rolling dynamics, terminal and action checks passed',flush=True)


def main(argv):
    parser=argparse.ArgumentParser()
    parser.add_argument('task',choices=['train','test','calibrate','baseline','archive','report','check','audit'])
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--seed',type=int,default=194)
    parser.add_argument('--test',type=int,default=450861)
    parser.add_argument('--points',type=int,default=12288)
    parser.add_argument('--steps',type=int,default=700)
    parser.add_argument('--paths',type=int,default=8192)
    parser.add_argument('--weights',type=Path,nargs='+')
    parser.add_argument('--data',type=Path)
    parser.add_argument('--old',type=Path)
    parser.add_argument('--coef',type=float,nargs='+',action='append')
    parser.add_argument('--subsample',type=int,default=3072)
    parser.add_argument('--cache',type=Path)
    parser.add_argument('--contrast',type=Path)
    a=parser.parse_args(argv)
    for c in a.coef or []:
        assert len(c) in (3,4) and min(c)>=0 and c[2]>0
    a.out.mkdir(exist_ok=False,parents=True)
    t=time.perf_counter()
    meta=metadata()
    meta.update(seed=a.seed,test=a.test,gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None)
    for f in Path(__file__).parent.glob('*.py'):
        if f.name.startswith(('three_','compare','lift_hybrid')):meta['sha256'][f.name]=digest(f)
    write_json(a.out/'meta.json',meta)
    torch.set_float32_matmul_precision('highest')
    if a.task in ('check','train'):
        check()
        if a.task=='train':
            for c in a.coef or FIRST:train(a,c)
    else:
        import beam_peak_eval
        getattr(beam_peak_eval,a.task)(a)
    meta['elapsed_s']=time.perf_counter()-t
    write_json(a.out/'meta.json',meta)
