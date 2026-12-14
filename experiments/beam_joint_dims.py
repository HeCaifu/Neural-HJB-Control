"""Fixed objective experiment on the 32-mode beam. See theory/beam_joint_dims.md."""
from beam_four import bs, vec, read, record, readjson, route, inputs, save, write_json, digest, metadata, U
from beam_peak import Joint, COST, channel, model, increment
from beam_modes import ModalBeam
from pathlib import Path
import argparse, time, sys, hashlib, json, csv
from functools import lru_cache
import numpy as np
import torch
from scipy.special import ndtri
from scipy.stats import qmc
DIMS=[8,16,32,64]
TEST=[17395101+1009*i for i in range(4)]
COEF=(1.,.25,.4,0.)
QUAD=51008
SEED=194
COUNT=12288
METHODS=['value','policy','dense','mpc']
PROT=Path('theory/beam_joint_dims.md')

@lru_cache(None)
def beam(d,r):
    return route(d,r)

@lru_cache(maxsize=128)
def normals(seed):
    # Same Sobol projection for the lower modes regardless of controller order.
    z=qmc.Sobol(512,scramble=True,seed=seed).random_base2(9)
    return ndtri(z.clip(1.e-12,1-1.e-12)).reshape(512,8,8,8).transpose(0,2,1,3).reshape(512,8,64)

def shocks(b,n,seed):
    return normals(seed)[:n,:,:b.d]@b.Ls.T

def initstep(q,b,n,na,seed):
    q.b=b
    q.actions=vec(np.linspace(-b.cap,b.cap,na))
    A,D=np.eye(b.d),np.zeros(b.d)
    signal=[]
    for j in range(8):
        A,D=b.Fs@A,b.Fs@D+b.Ds
        signal.append(b.C@np.column_stack((A,D)))
    q.signal=vec(np.vstack(signal).T)
    q.next=vec(np.column_stack((b.F,b.D)).T/b.sig)
    q.bounds=vec(b.fine)
    q.quad=[]
    for k in range(b.N):
        w=np.zeros((n,b.d))
        dis=[]
        for z in shocks(b,n,seed+103*k).transpose(1,0,2):
            w=w@b.Fs.T+z
            dis.append(w@b.C.T)
        q.quad.append((vec(np.hstack(dis)),vec(w/b.sig)))
    q.a,q.b2,q.rho,q.area=COEF

class Step(Joint):
    def __init__(self,b,n=128,na=25,seed=QUAD):
        initstep(self,b,n,na,seed)

def states(b,n,seed):
    # Draw all modes in the same order. The truncation only sees its own measurements.
    rng=np.random.default_rng(seed)
    def norm(n0):
        return rng.normal(size=(n0,64))[:,:b.d]
    L=np.linalg.cholesky(b.W)
    x=norm(n)*b.sig*.46*b.sample_scale
    for k in range(b.N):
        z=x.copy()
        z[n//2:]=norm(n-n//2)*b.sig*.72*b.sample_scale
        ratio=(z@b.C.T/b.edges[k]).max(1)
        inside=(ratio>=1)&(rng.random(n)<.68)
        z[inside]*=(rng.uniform(.60,.999,n)[inside]/ratio[inside])[:,None]
        g=np.maximum(0.,(z@b.C.T-b.edges[k]).max(1))
        m=np.where(rng.random(n)<.24,rng.exponential(.022,n).clip(max=.14),0.)
        yield z,np.maximum(g,m)
        u=np.clip(-x@b.K[k]+rng.normal(size=n)*.30,-b.cap,b.cap)
        x=x@b.F.T+u[:,None]*b.D+norm(n)@L.T

def regulator(b,scale=150.,center=.5):
    P=b.G.copy()
    p=np.zeros(b.d)
    gains=[]
    for k in reversed(range(b.N)):
        edge=b.edges[k+1]
        pos=b.C[:2]
        w=scale*np.exp(-(np.minimum(edge[:2],edge[2:])-.06)/.035)
        Q=b.Q+pos.T@(w[:,None]*pos)
        ref=center*(edge[:2]-edge[2:])/2
        P=P+b.weights[k+1]*Q
        p=p-b.weights[k+1]*pos.T@(w*ref)
        den=.15*.12+b.D@P@b.D
        K=b.D@P@b.F/den
        a=-b.D@p/den
        gains.insert(0,(K,a))
        p=b.F.T@(p+P@b.D*a)
        P=b.F.T@P@(b.F-np.outer(b.D,K))
    return np.stack([k for k,a in gains]),np.array([a for k,a in gains])

def fitnet(x,t,d):
    f=model(64,d+2)
    lr=torch.tensor(.006,device='cuda')
    opt=torch.optim.Adam(f.parameters(),lr=lr,fused=True,capturable=True)
    def update():
        ids=torch.randint(len(x),(768,),device='cuda')
        loss=(f(x[ids])[:,0]-t[ids]).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    st=torch.cuda.Stream()
    st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):
        for i in range(6):update()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=st):update()
        for i in range(6,1200):
            lr.fill_(.00025+.00575*.5*(1+np.cos(np.pi*i/1200)))
            graph.replay()
    torch.cuda.current_stream().wait_stream(st)
    return f.eval()

def train(a):
    for d in a.dims:
        for j in range(3):
            start=time.perf_counter()
            b=beam(d,j)
            seed=SEED+23*j+104
            torch.manual_seed(seed)
            samples=list(states(b,COUNT,seed))
            step=Step(b,64,17,seed+2300)
            raw={}
            info=[]
            future=None
            for k in reversed(range(1,b.N)):
                z,m=map(vec,samples[k])
                y=step.choose(k,z,m,future)[:,0]
                xx=channel(z/b.sig,m[:,None])
                t=torch.log1p(y/COST)
                f=fitnet(xx,t,d)
                with torch.no_grad():
                    p=f(xx)[:,0]
                    assert torch.isfinite(p).all() and torch.isfinite(y).all() and y.min()>=0
                    info.append(dict(k=k,mean=float(y.mean()),rmse_log=float((p-t).square().mean().sqrt()),
                         max_log=float(p.max()),after=float((m>0).float().mean())))
                future=f
                for s,w in f.state_dict().items():raw[f'{k}_{s}']=w.detach().cpu().numpy()
            record(a.out,f'd{d}_r{j}',raw)
            save(a.out/f'fit{d}_{j}.csv',info)
            print('value',d,j,'seconds',round(time.perf_counter()-start,1),flush=True)

class Value:
    def __init__(self,root,d):
        self.d=d
        self.step,self.layers=[],[]
        for j in range(3):
            b=beam(d,j)
            raw=read(root/'value'/f'd{d}_r{j}.npz')
            layers=[None]*(b.N+1)
            for k in range(1,b.N):
                f=model(64,d+2)
                f.load_state_dict({s:vec(raw[f'{k}_{s}']) for s in f.state_dict()})
                layers[k]=f.eval()
            self.layers.append(layers)
            self.step.append(Step(b))
    def action(self,r,k,x,m):
        return self.step[r].choose(k,vec(x[:,:self.d]),vec(m),self.layers[r][k+1])[:,1].cpu().numpy()

def main(argv):
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('mode')
    p.add_argument('--tag')
    p.add_argument('--dims',type=int,nargs='+',default=DIMS)
    p.add_argument('--parts',type=int,nargs='+',default=[0,1,2,3])
    p.add_argument('--methods',nargs='+',default=METHODS)
    a=p.parse_args(argv)
    a.out=a.root/(a.tag or a.mode)
    a.out.mkdir(parents=True,exist_ok=False)
    t=time.perf_counter()
    torch.set_float32_matmul_precision('highest')
    meta=metadata()
    meta.update(protocol=digest(PROT),dims=a.dims,tests=TEST,coef=COEF,seed=SEED,policy=63539,training_pool=450861,points=COUNT,
        gpu=torch.cuda.get_device_name(),steps=1200,quadrature_seed=QUAD)
    for f in Path(__file__).parent.glob('beam_joint*'):
        if f.is_file():meta['sha256'][f.name]=digest(f)
    write_json(a.out/'meta.json',meta)
    if a.mode=='value':train(a)
    elif a.mode in ['policy','dense']:
        import beam_joint_fits
        getattr(beam_joint_fits,a.mode)(a)
    else:
        import importlib
        mod=importlib.import_module('beam_joint_'+('bound' if a.mode in ['bound','riskbound'] else 'results' if a.mode in ['report','audit','timing'] else 'run'))
        getattr(mod,a.mode)(a)
    meta['elapsed_s']=time.perf_counter()-t
    write_json(a.out/'meta.json',meta)
    print('completed',a.mode,round(meta['elapsed_s'],2),flush=True)

