"""Coupled stochastic HJB with two admissible terminal shapes. Dimension sweep on CPU."""
import os
for _var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_var] = '1'

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import scipy
from scipy.linalg import expm
import torch
from torch import nn

torch.set_num_threads(1)
DIMS = [2, 4, 8, 16, 32, 64]
SEEDS = [113, 227, 331]
T = .6
LEVEL = .8
PROFILES = {'flat': [1.]*5, 'rising': [.55,.775,1.,1.225,1.45],
            'falling': [1.45,1.225,1.,.775,.55], 'peak': [.6,.75,1.45,.75,.6]}
CLOCK = [.071, .193, .327, .466, .599, .708, .857, .973]
STEPS = 1400
BATCH = 192
TEST = 256
ROOT = Path(__file__).resolve().parents[1]


def system(d):
    n = d//2
    z = np.arange(1, n+1)/n
    diff = np.diff(np.eye(n), axis=0)
    K = np.diag(1+.3*z) + diff.T @ np.diag(2+z[:-1]) @ diff
    A = np.block([[np.zeros((n,n)), np.eye(n)], [-K, -np.diag(.3+.1*z)]])
    g = np.r_[1+z, .4+.1*z]
    mu = np.r_[np.sin(np.pi*(np.arange(n)+.5)/n), np.zeros(n)]
    mu *= 1.1/np.linalg.norm(mu)
    return A, g, mu


def testing(d):
    rng = np.random.default_rng(17091+d)
    return rng.uniform(-1,1,(len(CLOCK),TEST,d))


def info(cmd):
    return dict(command=cmd, cpu=platform.processor(), system=platform.platform(),
                python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                torch=torch.__version__, threads=torch.get_num_threads(), seeds=SEEDS,
                T=T, velocity_gain=LEVEL, test_seed='17091+d', clock=CLOCK,
                profiles=PROFILES, samples_per_time=TEST,
                source_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


def metrics(pred, truth):
    v, grad = pred
    w, exact = truth
    n = grad.shape[-1]//2
    def rel(x,y):
        return float(np.sqrt(np.sum((x-y)**2)/np.sum(y*y)))
    return dict(vrel=rel(v,w), grel=rel(grad,exact), v_mae=float(np.mean(abs(v-w))),
                g_rmse=float(np.sqrt(np.mean((grad-exact)**2))),
                projected=rel(grad[...,n:],exact[...,n:]))


def logcosh(x):
    return np.logaddexp(x,-x)-np.log(2.)


def mixture(x, P, r, c):
    xp = x @ P
    z = x @ r
    return (.5*(xp*x).sum(-1)+c-logcosh(z),
            xp-np.tanh(z)[...,None]*r)


def exact(d, profile, clock=CLOCK, order=16):
    """Reference: integrated covariance by Gauss-Legendre on each affine segment."""
    A,g,mu = system(d)
    n = d//2
    nodes, weights = np.polynomial.legendre.leggauss(order)
    out = []
    for tau in clock:
        C = np.zeros((d,d))
        for k in range(4):
            a, b = k/4, min((k+1)/4, tau)
            if a >= b:
                continue
            for u,w in zip(nodes,weights):
                s = (a+b)/2+u*(b-a)/2
                F = expm(T*s*A)[:, n:]
                intensity = np.interp(s, np.arange(5)/4, profile)
                C += w*(b-a)*.5*T*intensity*LEVEL**2*(F @ F.T)
        F = expm(T*tau*A)
        M = np.linalg.inv(np.diag(1/g)+C)
        P = F.T @ M @ F
        r = F.T @ M @ mu
        c = .5*(mu @ M @ mu+np.linalg.slogdet(np.eye(d)+C*g)[1])
        out.append((P,r,c))
    return out


def evaluate_coefficients(x, coeffs):
    result = [mixture(xx,*coeff) for xx,coeff in zip(x,coeffs)]
    return tuple(np.stack(z) for z in zip(*result))


class Trial(nn.Module):
    """Separated time, space and (DeepONet only) function branch, exact terminal trace."""
    def __init__(self,d,operator):
        super().__init__()
        A,g,mu = system(d)
        self.d = d
        self.operator = operator
        self.width = max(64,4*d)
        for key,v in dict(A=A,g=g,m=g*mu,c=.5*(mu**2*g).sum()).items():
            self.register_buffer(key,torch.tensor(v,dtype=torch.float32))
        self.spatial = nn.Linear(d,self.width,bias=False)
        self.temporal = nn.Sequential(nn.Linear(1,48), nn.Tanh(), nn.Linear(48,48),nn.Tanh())
        self.merge = nn.Linear(48,self.width+1)
        self.branch = (nn.Sequential(nn.Linear(5,48), nn.Tanh(), nn.Linear(48,48))
                       if operator else None)
        nn.init.normal_(self.merge.weight,0,.025)
        nn.init.zeros_(self.merge.bias)

    def coeff(self,t,f,deriv=False):
        # tau = time remaining / T. Exact forward-mode derivative of the time MLP.
        h1 = torch.tanh(self.temporal[0](t))
        h2 = torch.tanh(self.temporal[2](h1))
        b = 1 if self.branch is None else 1+self.branch((f-1)*2)
        raw = self.merge(h2*b)
        if not deriv:
            return t*raw
        j1 = (1-h1.square())*self.temporal[0].weight.T
        j2 = (1-h2.square())*(j1 @ self.temporal[2].weight.T)
        return t*raw, raw+t*((j2*b) @ self.merge.weight.T)

    def spatial_terms(self,x,w):
        z = self.spatial(x)
        a,b = z.chunk(2,1)
        tan = b.tanh()
        h = torch.cat((.5*a.square(),torch.logaddexp(b,-b)-np.log(2.)),1)
        dh = torch.cat((a,tan),1)
        z0 = x @ self.m
        v = (.5*(self.g*x.square()).sum(1)+self.c-torch.logaddexp(z0,-z0)+np.log(2.)
             +(h*w[:,1:]).sum(1)+w[:,0])
        grad = self.g*x-z0.tanh()[:,None]*self.m+(w[:,1:]*dh) @ self.spatial.weight
        return v,grad,h,tan

    def forward(self,x,t,f):
        return self.spatial_terms(x,self.coeff(t,f))[:2]

    def residual(self,x,t,f):
        w,wt = self.coeff(t,f,True)
        _,grad,h,tan = self.spatial_terms(x,w)
        vt = wt[:,0]+(h*wt[:,1:]).sum(1)
        n = self.d//2
        # Velocity-block trace. Both terminal shapes have zero target velocity.
        trace_w = self.spatial.weight[:,n:].square().sum(1)
        first,second = (w[:,1:]*trace_w).chunk(2,1)
        trace = self.g[n:].sum()+first.sum(1)+(second*(1-tan.square())).sum(1)
        j = (4*t).long().clamp(max=3)
        alpha = t*4-j
        rho = ((1-alpha)*f.gather(1,j)+alpha*f.gather(1,j+1)).flatten()
        drift = ((x@self.A.T)*grad).sum(1)
        return vt-T*(drift+.5*LEVEL**2*rho*(trace-grad[:,n:].square().sum(1)))


def train(d,method,seed):
    start = time.perf_counter()
    operator = method=='deeponet'
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(7000+seed+d)
    signals = torch.Generator().manual_seed(16000+seed+d)
    model = Trial(d,operator)
    opt = torch.optim.Adam(model.parameters(),lr=.005)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=.00015)
    losses = []
    for it in range(STEPS):
        x = torch.rand(BATCH,d,generator=gen)*2-1
        t = torch.rand(BATCH,1,generator=gen)
        f = torch.rand(BATCH,5,generator=signals)+.5 if operator else torch.ones(BATCH,5)
        if operator:
            f[::4] = 1
        loss = model.residual(x,t,f).square().mean()/d
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sch.step()
        if it in (0,199,699,STEPS-1):
            losses.append([it+1,loss.item()])
    seconds = time.perf_counter()-start
    return model.eval().requires_grad_(False),dict(seconds=seconds, loss=losses,
                parameters=sum(p.numel() for p in model.parameters()),
                saved_bytes=sum(t.numel()*t.element_size() for t in model.state_dict().values()))


def run_fit(out, methods, dims):
    out.mkdir(parents=True,exist_ok=False)
    report = info(subprocess.list2cmdline(['python',*sys.argv]))
    report.update(steps=STEPS, batch=BATCH, dims=dims, runs={})
    for d in dims:
        x = torch.tensor(testing(d).reshape(-1,d),dtype=torch.float32)
        tau = torch.tensor(CLOCK).repeat_interleave(TEST)[:,None]
        ref = evaluate_coefficients(testing(d),exact(d,PROFILES['flat']))
        for method in methods:
            for seed in SEEDS:
                model,row = train(d,method,seed)
                tag = f'{method}_{d}_{seed}'
                torch.save(model.state_dict(),out/(tag+'.pt'))
                pred = tuple(y.numpy().reshape(r.shape) for y,r in zip(
                    model(x,tau,torch.ones(1,5)),ref))
                row.update(metrics(pred,ref))
                report['runs'][tag] = row
                (out/'fit.json').write_text(json.dumps(report,indent=2),encoding='utf8')
                print(tag, *(round(row[a],5) for a in ('seconds','vrel','grel','projected')),flush=True)


def main(argv):
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['pinn','deeponet','evaluate'])
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--models',type=Path)
    parser.add_argument('--dims',nargs='+',type=int,default=DIMS)
    args=parser.parse_args(argv)
    torch.set_num_threads(1)
    if args.mode=='evaluate':
        from hjb_sweep_eval import run
        run(args.out,args.models,args.dims)
    else:
        run_fit(args.out,[args.mode],args.dims)
