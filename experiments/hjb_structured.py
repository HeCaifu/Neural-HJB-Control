"""Share the exact two-shape ansatz with RK, then train only the differential equations."""
from hjb_sweep import (DIMS, SEEDS, TEST, T, LEVEL, PROFILES, CLOCK, exact, testing, system,
                       metrics, info, evaluate_coefficients)
from hjb_sweep_eval import assess, median_time, rk
import numpy as np
import torch
from torch import nn
import argparse
import hashlib
import csv
import json
import sys
import time
import subprocess
from pathlib import Path


class CoeffPINN(nn.Module):
    def __init__(self,d,op):
        super().__init__()
        self.d=d
        self.op=op
        A,g,mu=system(d)
        M=np.zeros((d+1,d+1))
        M[:d,:d]=np.diag(g)
        M[:d,d]=M[d,:d]=g*mu
        M[d,d]=mu @ (g*mu)
        self.register_buffer('initial',torch.tensor(M,dtype=torch.float32))
        self.register_buffer('aug',torch.tensor(np.pad(A,((0,1),(0,1))),dtype=torch.float32))
        self.lin1=nn.Linear(1,48)
        self.lin2=nn.Linear(48,48)
        self.branch=nn.Sequential(nn.Linear(5,48),nn.Tanh(),nn.Linear(48,48)) if op else None
        self.mix=nn.Linear(48,(d+1)**2)
        nn.init.normal_(self.mix.weight,std=.007)
        nn.init.zeros_(self.mix.bias)

    def sym(self,x):
        y=x.view(-1,self.d+1,self.d+1)
        return .5*(y+y.transpose(1,2))

    def coeff(self,t,f,dot=False):
        first=self.lin1(t).tanh()
        second=self.lin2(first).tanh()
        b=1. if self.branch is None else 1.+self.branch((f-1.)*2)
        h=self.mix(second*b)
        val=self.initial+self.sym(t*h)
        if not dot:
            return val
        j=(1.-first.square())*self.lin1.weight.T
        j=(1.-second.square())*(j @ self.lin2.weight.T)
        return val,self.sym(h+t*((j*b)@self.mix.weight.T))

    def residual(self,t,f):
        M,Mp=self.coeff(t,f,True)
        idx=(4*t).long().clamp(0,3)
        s=(4*t-idx)
        rho=(f.gather(1,idx)*(1.-s)+f.gather(1,idx+1)*s)*LEVEL**2
        n=self.d//2
        v=M[:,:,n:self.d]
        term=M @ self.aug
        rhs=term+term.transpose(1,2)-rho[:,:,None]*torch.bmm(v,v.transpose(1,2))
        out=Mp-T*rhs
        # Last diagonal represents 2c. Other entries follow a common block equation.
        trace=M.diagonal(dim1=1,dim2=2)[:,n:self.d].sum(1)
        bottom=out[:,-1,-1]-T*rho.flatten()*trace
        return out[:,:-1,:-1],out[:,:-1,-1],bottom

    def forward(self,x,t,f):
        u=self.coeff(t,f)
        P=u[:,:-1,:-1]
        r=u[:,:-1,-1]
        c=u[:,-1,-1]/2
        px=x@P[0] if len(u)==1 else torch.bmm(P,x[:,:,None]).squeeze(-1)
        z=(x*r).sum(-1)
        val=(x*px).sum(-1)*.5+c-torch.logaddexp(z,-z)+np.log(2.)
        return val,px-z.tanh()[:,None]*r


def train(d,op,seed,steps=1400,batch=24):
    torch.manual_seed(seed)
    gen=torch.Generator().manual_seed(7000+seed+d)
    sig=torch.Generator().manual_seed(16000+seed+d)
    net=CoeffPINN(d,op)
    opt=torch.optim.Adam(net.parameters(),lr=.004)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,eta_min=.0001)
    log=[]
    for i in range(steps):
        t=torch.rand((batch,1),generator=gen)
        f=(torch.rand((batch,5),generator=sig)+.5 if op else torch.ones(batch,5))
        if op:
            f[::4]=1.
        R,r,c=net.residual(t,f)
        loss=(R.square().sum((1,2))/d+r.square().sum(1)+c.square()/d).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sch.step()
        if i in (0,199,699,steps-1):
            log.append([i+1,loss.item()])
    return net.eval().requires_grad_(False), log


def check_formula(d):
    torch.manual_seed(104)
    model=CoeffPINN(d,True).double()
    x=torch.randn(3,d,dtype=torch.float64,requires_grad=True)
    t=torch.rand(3,1,dtype=torch.float64,requires_grad=True)
    f=torch.rand(3,5,dtype=torch.float64)+.5
    V,g=model(x,t,f)
    dx,dt=torch.autograd.grad(V.sum(),(x,t),create_graph=True)
    tr=sum(torch.autograd.grad(dx[:,i].sum(),x,retain_graph=True)[0][:,i] for i in range(d//2,d))
    rho=x.new_tensor([np.interp(u,np.arange(5)/4,a) for u,a in zip(t.detach().flatten().tolist(),f.tolist())])
    rhs=T*((dx*(x@model.aug[:d,:d].T)).sum(1)+LEVEL**2*rho*.5*(tr-dx[:,d//2:].square().sum(1)))
    R,r,c=model.residual(t,f)
    z=(model.coeff(t,f)[:, :-1,-1]*x).sum(1)
    assembled=.5*(x*torch.bmm(R,x[:,:,None]).squeeze(-1)).sum(1)-(r*x).sum(1)*z.tanh()+.5*c
    err=max((dx-g).abs().max().item(),(dt.flatten()-rhs-assembled).abs().max().item())
    assert err<1.e-9
    return err


def query(net,f):
    signal=torch.tensor(f,dtype=torch.float32)[None,:]
    def run(x,t):
        xx=torch.as_tensor(x,dtype=torch.float32)
        return tuple(z.numpy() for z in net(xx,xx.new_full((1,1),t),signal))
    return run


def main(argv):
    a=argparse.ArgumentParser()
    a.add_argument('mode',choices=['pinn','deeponet','evaluate'])
    a.add_argument('--out',type=Path,required=True)
    a.add_argument('--models',type=Path)
    a.add_argument('--dims',nargs='+',type=int,default=DIMS)
    args=a.parse_args(argv)
    args.out.mkdir(exist_ok=False,parents=True)
    log=info(subprocess.list2cmdline(['python',*sys.argv]))
    log.update(struct_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               steps=1400,batch=24,runs={},checks={},rows=[])
    start=time.perf_counter()
    for d in args.dims:
        log['checks'][d]=check_formula(d)
        if args.mode!='evaluate':
            for seed in SEEDS:
                t0=time.perf_counter()
                net,losses=train(d,args.mode=='deeponet',seed)
                sec=time.perf_counter()-t0
                tag=f'{args.mode}_{d}_{seed}'
                log['runs'][tag]=dict(setup_s=sec,losses=losses,parameters=sum(a.numel() for a in net.parameters()),
                                     storage_bytes=sum(a.numel()*a.element_size() for a in net.state_dict().values()))
                torch.save(net.state_dict(),args.out/(tag+'.pt'))
                print(tag,round(sec,2),round(losses[-1][1],6),flush=True)
        else:
            x=testing(d)
            refs={k:evaluate_coefficients(x,exact(d,f)) for k,f in PROFILES.items()}
            for m in ['pinn','deeponet']:
                folder=args.models/m
                fit=json.loads((folder/'results.json').read_text())
                assert fit['struct_hash']==log['struct_hash']
                for seed in SEEDS:
                    tag=f'{m}_{d}_{seed}'
                    model=CoeffPINN(d,m=='deeponet')
                    model.load_state_dict(torch.load(folder/(tag+'.pt'),weights_only=True))
                    model.eval().requires_grad_(False)
                    for k,f in PROFILES.items():
                        if m=='pinn' and k!='flat':
                            continue
                        row=assess(query(model,f),x,refs[k],k=='flat')
                        row.update(d=d,seed=seed,method='struct_'+m,profile=k,
                                   **{j:fit['runs'][tag][j] for j in ('setup_s','storage_bytes')})
                        log['rows'].append(row)
        log['elapsed_s']=time.perf_counter()-start
        (args.out/'results.json').write_text(json.dumps(log,indent=2),encoding='utf8')
    if log['rows']:
        with (args.out/'rows.csv').open('w',newline='',encoding='utf-8-sig') as file:
            w=csv.DictWriter(file,fieldnames=list(log['rows'][0]))
            w.writeheader()
            w.writerows(log['rows'])
