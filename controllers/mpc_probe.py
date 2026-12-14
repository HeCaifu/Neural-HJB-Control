"""Receding-horizon planning cost probe only, NOT a closed-loop performance test."""
import time,statistics,argparse,json
import torch as t
p=argparse.ArgumentParser()
p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
p.add_argument('--nodes',type=int,default=20)
p.add_argument('--horizon',type=int,default=8)
p.add_argument('--iterations',type=int,default=12)
p.add_argument('--repeat',type=int,default=20)
a=p.parse_args()
t.set_num_threads(1)
dev=t.device(a.device)
def sync():
    if dev.type=='cuda':t.cuda.synchronize()
n=a.nodes
h=1/32
def simulate(B):
    t.manual_seed(23)
    x0=t.zeros(B,n,3,device=dev);x0[:,:,0]=t.linspace(-.5,.5,n,device=dev)
    v0=.04*t.randn_like(x0)
    ends=t.zeros(2,n,device=dev);ends[0,0]=ends[1,-1]=1.
    def plan():
        u=t.zeros(a.horizon,B,2,3,device=dev,requires_grad=True)
        opt=t.optim.Adam([u],lr=.05)
        for _ in range(a.iterations):
            x=x0;v=v0;y=0.
            for uj in u:
                e=x-x0
                L=(e.square().sum(2)+.1*v.square().sum(2)+10*(e[:,:,1].abs()-.06).relu().square()).mean(1)
                y=y+h*(L+.1*uj.square().sum((1,2)))
                d=x[:,1:]-x[:,:-1]
                f=40*(1-1/(n-1)/d.norm(dim=2,keepdim=True).clamp_min(1e-6))*d
                bend=2*(d[:,1:]-d[:,:-1])
                pad=lambda x,l,r:t.nn.functional.pad(x,(0,0,l,r))
                acc=-1.5*v+pad(f,0,1)-pad(f,1,0)-pad(bend,0,2)+2*pad(bend,1,1)-pad(bend,2,0)+ends.T@uj
                v=v+h*acc;x=x+h*v
            obj=(y+5*((x-x0).square().sum(2)+.1*v.square().sum(2)).mean(1)).sum()
            opt.zero_grad();obj.backward();opt.step()
            with t.no_grad():u.clamp_(-2,2)
        return u[0].detach()
    for _ in range(2):plan()
    sync();times=[]
    for _ in range(a.repeat):
        start=time.perf_counter();out=plan();sync();times.append(time.perf_counter()-start)
    assert t.isfinite(out).all()
    print(json.dumps(dict(config=vars(a),batch=B,mean_ms=1000*statistics.mean(times),median_ms=1000*statistics.median(times),seconds_per512x32=statistics.mean(times)*512*32/B)),flush=True)
for b in [1,128]: simulate(b)
