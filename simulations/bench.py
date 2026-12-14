"""Timing probe, not a trained controller. python bench.py --device cuda --steps 100 --batch 128"""
import argparse, time, json, platform, math, statistics
import torch as t
from torch import nn
p=argparse.ArgumentParser()
p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
p.add_argument('--batch',type=int,default=128)
p.add_argument('--steps',type=int,default=50)
p.add_argument('--nodes',type=int,nargs='+',default=[5,10,20,40])
p.add_argument('--nt',type=int,default=32)
p.add_argument('--threads',type=int,default=1)
a=p.parse_args()
t.set_num_threads(a.threads)
dev=t.device(a.device)
def sync():
    if dev.type=='cuda':t.cuda.synchronize()
print(json.dumps(dict(torch=t.__version__,device=t.cuda.get_device_name() if dev.type=='cuda' else platform.machine(),settings=vars(a))),flush=True)
def run(n):
    t.manual_seed(23)
    B,M=a.batch,a.nt
    h=1/M; sig=.12; lam=.2
    net=nn.Sequential(nn.Linear(6*n+1,128),nn.Tanh(),nn.Linear(128,128),nn.Tanh(),nn.Linear(128,6)).to(dev)
    y0=nn.Parameter(t.zeros((),device=dev))
    opt=t.optim.Adam([*net.parameters(),y0],lr=.001)
    p0=t.zeros(B,n,3,device=dev);p0[:,:,0]=t.linspace(-.5,.5,n,device=dev)
    end=t.tensor([0,n-1],device=dev)
    def update():
        # Fixed start and unit node mass. Soft gate penalty only. No strong contact.
        x=p0; v=t.zeros_like(x); y=y0.expand(B)
        dw=t.randn(M,B,2,3,device=dev)*math.sqrt(h)
        for j in range(M):
            s=j*h
            e=x-p0
            z=net(t.cat((e.flatten(1),v.flatten(1),t.full((B,1),s,device=dev)),1))
            g=z/sig
            u=(-g/lam).clamp(-2,2)
            L=(e.square().sum(2)+.1*v.square().sum(2)+10*(e[:,:,1].abs()-.06).relu().square()).mean(1)
            y=y-h*(L+(.5*lam*u.square()+g*u).sum(1))+(z*dw[j].flatten(1)).sum(1)
            d=x[:,1:]-x[:,:-1]
            f=40*(1-1/(n-1)/d.norm(dim=2,keepdim=True).clamp_min(1e-6))*d
            acc=-1.5*v
            acc[:,:-1]+=f;acc[:,1:]-=f
            bend=2*(d[:,1:]-d[:,:-1])
            acc[:,:-2]-=bend;acc[:,1:-1]+=2*bend;acc[:,2:]-=bend
            v=v+h*acc
            v.index_add_(1,end,sig*dw[j])
            x=x+h*v
        target=5*((x-p0).square().sum(2)+.1*v.square().sum(2)).mean(1)
        loss=(y-target).square().mean()
        opt.zero_grad(set_to_none=True);loss.backward()
        t.nn.utils.clip_grad_norm_([*net.parameters(),y0],1.)
        opt.step()
        return loss.detach()
    for _ in range(5):update()
    sync()
    if dev.type=='cuda':t.cuda.reset_peak_memory_stats()
    elapsed=[]
    for i in range(a.steps):
        start=time.perf_counter();loss=update();sync();elapsed.append(time.perf_counter()-start)
    assert math.isfinite(loss.item())
    peak=t.cuda.max_memory_allocated()/2**20 if dev.type=='cuda' else None
    with t.no_grad():
        inp=t.randn(1,6*n+1,device=dev)
        def act():return (-net(inp)/(sig*lam)).clamp(-2,2)
        for _ in range(20):act()
        sync();ts=[]
        for _ in range(500):
            start=time.perf_counter();act();sync();ts.append((time.perf_counter()-start)*1e6)
    print(json.dumps(dict(n=n,d=6*n,params=sum(v.numel() for v in net.parameters())+1,mean_ms=statistics.mean(elapsed)*1000,median_ms=statistics.median(elapsed)*1000,seconds_3000=statistics.mean(elapsed)*3000,peak_MiB=peak,action_us_p50=statistics.median(ts),action_us_p95=sorted(ts)[474])),flush=True)
for n in a.nodes:
    run(n)
