"""Four-state beam. Independent value and direct policy fits. No test data here."""
from beam_stage1 import Beam, R, PENALTY, write_json
import argparse
import hashlib
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import scipy
from scipy.special import ndtr
import torch
from torch import nn

torch.set_num_threads(1)
CASES = {'mild':(.18,1.1), 'middle':(.36,1.1), 'tight':(.60,.35)}
SEEDS = [113,227,331]
N = 16


def beam(case):
    return Beam(4,*CASES[case],N,8)


def metadata():
    root = Path(__file__).parent
    return dict(command=subprocess.list2cmdline([sys.executable,*sys.argv]),
                cpu=platform.processor(),os=platform.platform(),python=sys.version,
                numpy=np.__version__,scipy=scipy.__version__,torch=torch.__version__,
                threads=torch.get_num_threads(),
                sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.glob('beam_*.py')})


def curvature(b,k):
    return b.h*R+b.D@b.P[k+1]@b.D


def features(b,k,width,seed):
    """Identical initialization for both methods. Include the LQ-propagated risk directions."""
    rng = np.random.default_rng(seed+3517*k)
    w = rng.normal(size=(width,b.d))
    w /= np.linalg.norm(w,axis=1,keepdims=True)
    bias = rng.uniform(-1.45,.25,width)
    A = np.eye(b.d)
    index = 0
    for j in range(k,min(k+7,N)):
        A = (b.F-np.outer(b.D,b.K[j]))@A
        for v,edge in zip(b.C@A,b.edges[j+1]):
            if index >= width//2:
                break
            scale = np.linalg.norm(v)
            w[index] = v/scale
            bias[index] = -min(edge/(b.sig*scale),1.65)
            index += 1
    w[-2:] = np.stack([b.K[k],-b.K[k]])/np.linalg.norm(b.K[k])
    bias[-2:] = -min(b.cap/b.sig/np.linalg.norm(b.K[k]),1.6)
    return w,bias


def tensor(x):
    return torch.as_tensor(np.asarray(x),dtype=torch.float32)


class Residual(nn.Module):
    """Scalar ridge network with a linear skip connection, z = x / sigma."""
    def __init__(self,b,k,width,seed):
        super().__init__()
        w,bias = features(b,k,width,seed)
        self.w = nn.Parameter(tensor(w))
        self.bias = nn.Parameter(tensor(bias))
        self.a = nn.Parameter(torch.zeros(width))
        self.lin = nn.Parameter(torch.zeros(b.d))
        self.c = nn.Parameter(torch.zeros(()))

    def forward(self,z,gradient=False):
        h = torch.relu(z@self.w.T+self.bias)
        v = h.square()@self.a+z@self.lin+self.c
        if gradient:
            return v, (h*(2*self.a))@self.w+self.lin
        return v

    def export(self):
        return tuple(t.detach().numpy().astype(float) for t in
                     [self.w,self.bias,self.a,self.lin,self.c])


def pack(layers):
    return {s:np.stack(p) for s,p in zip(['w','bias','a','lin','c'],zip(*layers))}


def unpack(data):
    return list(zip(*(data[s] for s in ['w','bias','a','lin','c'])))


def fit_head(net,x,v,g,weight,ridge):
    """Sobolev regression of the final linear readout, using Bellman targets only."""
    w,bias,*_ = net.export()
    h = np.maximum(x@w.T+bias,0.)
    m = len(x)
    A = np.column_stack((h*h,x,np.ones(m)))*weight[:,None]
    G = A.T@A
    rhs = A.T@(v*weight)
    for j in range(x.shape[1]):
        A[:,:len(w)] = 2*h*w[:,j]
        A[:,len(w):] = 0.
        A[:,len(w)+j] = 1.
        A *= (.5*weight)[:,None]
        G += A.T@A
        rhs += A.T@(.5*weight*g[:,j])
    p = np.linalg.solve(G+ridge*m*np.eye(len(G)),rhs)
    with torch.no_grad():
        net.a.copy_(tensor(p[:len(w)]))
        net.lin.copy_(tensor(p[len(w):-1]))
        net.c.copy_(tensor(p[-1]))


class Backup:
    """Analytic Gaussian integral of the next residual and the next node penalty."""
    def __init__(self,b,k,future):
        self.b,self.k = b,k
        self.K,self.H,self.cap = b.K[k],curvature(b,k),b.cap/b.sig
        w,t,a = b.C,-b.edges[k+1]/b.sig,np.full(4,PENALTY*b.weights[k+1])
        self.lin,self.c = np.zeros(b.d),0.
        if future is not None:
            u,v,o,self.lin,self.c = future
            w,t,a = np.vstack([w,u]),np.r_[t,v],np.r_[a,o]
        self.w,self.t,self.a = w,t,a
        self.fw = b.F.T@w.T
        self.dw = w@b.D
        self.da = self.dw*a*2
        self.dda = self.da*self.dw
        self.dlin = b.D@self.lin
        self.s = np.sqrt(np.maximum((w@b.W*w).sum(1),1e-24))/b.sig
        self.pdf = self.s/np.sqrt(2*np.pi)

    def gaussian(self,m):
        t = m/self.s
        prob = ndtr(t)
        return m*prob+self.pdf*np.exp(-.5*t*t),prob

    def evaluate(self,z,with_target=False):
        # v is the scaled action u/sigma. Solve the first-order condition with a bracket.
        m0 = z@self.fw+self.t
        kx = z@self.K
        v = np.clip(-kx,-self.cap,self.cap)
        lo,hi = np.full_like(v,-self.cap),np.full_like(v,self.cap)
        for _ in range(22):
            pos,cdf = self.gaussian(m0+v[:,None]*self.dw)
            grad = self.H*(v+kx)+pos@self.da+self.dlin
            hess = self.H+cdf@self.dda
            lo = np.where(grad<0,v,lo)
            hi = np.where(grad>=0,v,hi)
            done = (np.abs(grad)<1.e-10)|(hi-lo<2.e-8)
            if done.all():
                break
            step = v-grad/np.maximum(hess,1.e-10)
            step = np.clip(step,-self.cap,self.cap)
            step = np.where((step<lo)|(step>hi)|(hess<=0),.5*(lo+hi),step)
            v = np.where(done,v,step)
        if not with_target:
            return v
        m = m0+v[:,None]*self.dw
        pos,cdf = self.gaussian(m)
        # E[Y_+^2] = m E[Y_+] + s^2 Phi(m/s). Envelope derivative holds at a box endpoint.
        value = .5*self.H*(v+kx)**2+(m*pos+cdf*self.s**2)@self.a
        value += z@(self.b.F.T@self.lin)+v*self.dlin+self.c
        g = (self.H*(v+kx))[:,None]*self.K+(pos*(2*self.a))@self.fw.T+self.b.F.T@self.lin
        return v,value,g


def fit_value(b,seed,args):
    rng = np.random.default_rng(seed+8850)
    layers,stats = [],[]
    # Regress the residual after removing the local penalty and the exact noisy LQ value.
    for k in reversed(range(N)):
        target = Backup(b,k,layers[0] if layers else None)
        n = args.points
        x = rng.normal(size=(n,b.d))*rng.choice([.35,.60,.90],size=(n,1),p=[.35,.45,.20])
        x = x.clip(-2.5,2.5)
        x[:n//8] = rng.uniform(-1,1,(n//8,b.d))
        if hasattr(b,'sample_scale'):
            x *= b.sample_scale
        x[0] = 0.
        _,v,g = target.evaluate(x,True)
        wt = 1/(.5+(x*x).sum(1))
        scale = max(np.sqrt(np.mean((v*wt)**2)+np.mean((g*wt[:,None])**2)),1.e-4)
        v,g = v/scale,g/scale
        model = Residual(b,k,args.width,seed)
        fit_head(model,x,v,g,wt,.0001)
        opt = torch.optim.Adam(model.parameters(),lr=.006,foreach=False)
        X,Y,G,W = map(tensor,(x,v,g,wt))
        for it in range(args.iterations):
            opt.param_groups[0]['lr'] = .00012+.00588*.5*(1+np.cos(np.pi*it/args.iterations))
            ix = torch.randint(n,(args.batch,))
            y,dy = model(X[ix],True)
            loss = ((W[ix]**2)*((y-Y[ix])**2+(dy-G[ix]).square().mean(1))).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        fit_head(model,x,v,g,wt,1.e-7)
        w,t,a,lin,c = model.export()
        layers.insert(0,(w,t,a*scale,lin*scale,c*scale))
        stats.append(dict(k=k,last_batch_loss=loss.item(),scale=scale))
    return layers,stats


def fit_direct(b,seed,args):
    models = nn.ModuleList([Residual(b,k,args.width,seed) for k in range(N)])
    opt = torch.optim.Adam(models.parameters(),lr=.004,foreach=True)
    P = tensor(b.C.T)
    F,D,K = tensor(b.F.T),tensor(b.D),tensor(b.K)
    L = tensor(np.linalg.cholesky(b.W).T/b.sig)
    edges = tensor(b.edges/b.sig)
    coeff = tensor([curvature(b,k)/2 for k in range(N)])
    weight = tensor(b.weights*PENALTY)
    cap = b.cap/b.sig
    stats = []
    for it in range(args.iterations):
        opt.param_groups[0]['lr'] = .00005+.00395*.5*(1+np.cos(np.pi*it/args.iterations))
        # Randomized starting states on 1/4 of paths. Fresh Gaussian increments.
        z = torch.zeros(args.batch,4)
        z[:args.batch//4] = torch.randn(args.batch//4,4)*.45
        noise = torch.randn(N,args.batch,4)@L
        loss = 0.
        for k,net in enumerate(models):
            kx = z@K[k]
            v = (net(z)-kx).clamp(-cap,cap)
            z = z@F+v[:,None]*D+noise[k]
            # LQR completion subtracts a control-independent expectation, reducing variance.
            loss = loss+coeff[k]*(v+kx).square()+weight[k+1]*torch.relu(z@P-edges[k+1]).square().sum(1)
        loss = loss.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(models.parameters(),1.)
        opt.step()
        if it in [0,args.iterations//2,args.iterations-1]:
            stats.append(dict(it=it+1,loss=loss.item()))
    return [net.export() for net in models],stats


def main(argv):
    if argv[:1]==['evaluate']:
        from beam_net_eval import main as evaluate
        return evaluate(argv[1:])
    if argv[:1]==['timing']:
        from beam_net_time import main as timing
        return timing(argv[1:])
    if argv[:1]==['report']:
        from beam_net_report import main as report
        return report(argv[1:])
    p = argparse.ArgumentParser()
    p.add_argument('method',choices=['value','direct'])
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    p.add_argument('--cases',nargs='+',choices=CASES,default=list(CASES))
    p.add_argument('--width',type=int,default=80)
    p.add_argument('--iterations',type=int,default=1000)
    p.add_argument('--points',type=int,default=12288)
    p.add_argument('--batch',type=int,default=768)
    args = p.parse_args(argv)
    args.out.mkdir(parents=True,exist_ok=False)
    meta = dict(**metadata(),settings=vars(args)|{'out':str(args.out)},fits={})
    write_json(args.out/'run.json',meta)
    for case in args.cases:
        b = beam(case)
        for seed in args.seeds:
            torch.manual_seed(seed)
            tic = time.perf_counter()
            layers,stats = (fit_value if args.method=='value' else fit_direct)(b,seed,args)
            secs = time.perf_counter()-tic
            data = pack(layers)
            assert all(np.isfinite(v).all() for v in data.values())
            key = f'{case}_{seed}'
            np.savez_compressed(args.out/(key+'.npz'),**data)
            meta['fits'][key] = dict(seconds=secs,stats=stats,parameters=sum(v.size for v in data.values()))
            write_json(args.out/'run.json',meta)
            print(key,round(secs,2),stats[-1],flush=True)
