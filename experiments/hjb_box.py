"""B: per-actuator box. C: end actuators, all masses disturbed. BC: both."""
import hjb_sweep as a
import torch
import numpy as np
from pathlib import Path
import argparse
import hashlib
import json
import time
import subprocess
import sys

CAP=.25
CASES=['B','C','BC']


def actuators(d,case):
    n=d//2
    return np.arange(n) if 'C' not in case else np.unique([0,n-1])


class BoxTrial(a.Trial):
    def __init__(self,d,operator,case):
        super().__init__(d,operator)
        self.case=case
        self.register_buffer('joints',torch.tensor(actuators(d,case),dtype=torch.long))

    def residual(self,x,t,f):
        w,wt=self.coeff(t,f,True)
        _,grad,h,tan=self.spatial_terms(x,w)
        vt=wt[:,0]+(h*wt[:,1:]).sum(1)
        n=self.d//2
        z=self.spatial.weight[:,n:].square().sum(1)
        a1,a2=(w[:,1:]*z).chunk(2,1)
        tr=self.g[n:].sum()+a1.sum(1)+(a2*(1-tan.square())).sum(1)
        j=(4*t).long().clamp(max=3)
        v=t*4-j
        rho=((1-v)*f.gather(1,j)+v*f.gather(1,j+1)).flatten()
        drift=((x@self.A.T)*grad).sum(1)
        z=a.LEVEL*torch.sqrt(rho)[:,None]*grad[:,n:].index_select(1,self.joints)
        u=(-z).clamp(-CAP,CAP) if 'B' in self.case else -z
        return vt-a.T*(drift+.5*a.LEVEL**2*rho*tr+((z+.5*u)*u).sum(1))


def fit(d,op,case,seed):
    start=time.perf_counter()
    torch.manual_seed(seed)
    rng=torch.Generator().manual_seed(7000+seed+d)
    signals=torch.Generator().manual_seed(16000+seed+d)
    model=BoxTrial(d,op,case)
    opt=torch.optim.Adam(model.parameters(),lr=.005)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.STEPS,eta_min=.00015)
    losses=[]
    for it in range(a.STEPS):
        x=torch.rand(a.BATCH,d,generator=rng)*2-1
        t=torch.rand(a.BATCH,1,generator=rng)
        f=torch.rand(a.BATCH,5,generator=signals)+.5 if op else torch.ones(a.BATCH,5)
        if op:
            f[::4]=1.
        loss=model.residual(x,t,f).square().mean()/d
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if it in (0,199,699,a.STEPS-1):
            losses.append([it+1,loss.item()])
    return model.eval().requires_grad_(False),dict(setup_s=time.perf_counter()-start,
            storage_bytes=sum(p.numel()*p.element_size() for p in model.state_dict().values()),
            mse_per_dimension=losses)


def manifest():
    data=a.info(subprocess.list2cmdline(['python',*sys.argv]))
    data['box_hash']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    data['cap']=CAP
    return data


def main(argv):
    parser=argparse.ArgumentParser()
    parser.add_argument('method',choices=['pinn','deeponet'])
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--dims',type=int,nargs='+',default=a.DIMS)
    parser.add_argument('--cases',nargs='+',choices=CASES,default=CASES)
    args=parser.parse_args(argv)
    args.out.mkdir(parents=True,exist_ok=args.resume)
    report=manifest()
    report.update(steps=a.STEPS,batch=a.BATCH,runs={})
    if args.resume:
        previous=json.loads((args.out/'fit.json').read_text())
        for k in ('steps','batch','T','seeds','source_hash','cap','torch','numpy'):
            assert report[k]==previous[k],k
        report['prior_runs']=previous.get('prior_runs',[])+[{k:previous[k] for k in ('command','elapsed_s','box_hash')}]
        report['runs']=previous['runs']
    start=time.perf_counter()
    for case in args.cases:
        for d in args.dims:
            for seed in a.SEEDS:
                key=f'{case}_{args.method}_{d}_{seed}'
                if key in report['runs']:
                    net=BoxTrial(d,args.method=='deeponet',case)
                    net.load_state_dict(torch.load(args.out/(key+'.pt'),weights_only=True))
                    continue
                net,item=fit(d,args.method=='deeponet',case,seed)
                torch.save(net.state_dict(),args.out/(key+'.pt'))
                report['runs'][key]=item
                report['elapsed_s']=time.perf_counter()-start
                (args.out/'fit.json').write_text(json.dumps(report,indent=2),encoding='utf8')
            print(case,d,round(report.get('elapsed_s',0),2),flush=True)
