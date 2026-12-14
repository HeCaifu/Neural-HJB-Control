"""A one-decision Bellman comparison, fixed-time neural caching and reproducible tables."""
from hjb_box_eval import (DIMS, SEEDS, T, CAP, LEVEL, CLOCK, CASES, PROFILES, sample,
    BoxTrial, manifest, median_time, loadref, pair, scores, stacked, feedback, save_csv, aggregate)
from hjb_box_ref import gauss_data, GH, GW, logcosh
from pathlib import Path
import argparse
import csv
import hashlib
import json
import time
import numpy as np
import torch


def bellman(d,case,profile,iterations=6):
    """Only one control on [t,T]. Integrate the linear model with Gaussian noise."""
    cap=CAP if 'B' in case else np.inf
    table={}
    for tau in CLOCK:
        F,g,m,b,h,parts,H,stack=gauss_data(d,case,tau,48,profile)
        S=h*sum(D@D.T for D in parts)
        eta=GH*np.sqrt(b@S@b)
        W=H.mean(0)
        c=.5*((m*g)@m+g@S.diagonal())
        table[tau]=F,W,eta,c
    def query(x,t):
        F,W,eta,c=table[t]
        y=x@F.T
        cur=y
        for _ in range(iterations):
            z=(cur@b)[:,None]+eta
            p=cur*g-(np.tanh(z)@GW)[:,None]*b
            u=np.clip(-p@W,-cap,cap)
            cur=y+T*t*(u@W.T)
        z=(cur@b)[:,None]+eta
        v=c+.5*((cur**2)@g+T*t*(u*u).sum(1))-logcosh(z)@GW
        grad=(cur*g-(np.tanh(z)@GW)[:,None]*b)@F
        return v,grad
    return query


def cache_net(net,profile):
    """Use the eight fixed times like the classical tables, with the same float32 model."""
    x=torch.tensor(CLOCK,dtype=torch.float32).view(-1,1)
    f=torch.tensor(profile,dtype=torch.float32).view(1,5)
    table=dict(zip(CLOCK,net.coeff(x,f).numpy()))
    W=net.spatial.weight.numpy()
    g=net.g.numpy()
    b=net.m.numpy()
    c=net.c.numpy()
    log2=np.float32(np.log(2.))
    n=len(W)//2
    def query(x,t):
        s=x.astype('f',copy=False)
        w=table[t]
        z=s@W.T
        a,r=z[:,:n],z[:,n:]
        p,q=w[1:n+1],w[n+1:]
        z0=s@b
        v=.5*((s*s)@g+(a*a)@p)+c+w[0]+(np.logaddexp(r,-r)-log2)@q-np.logaddexp(z0,-z0)+log2
        z[:,n:]=np.tanh(r)
        grad=s*g-np.tanh(z0)[:,None]*b+(z*w[1:])@W
        return v,grad
    return query


def read_csv(fn):
    with fn.open(encoding='utf8') as s:
        return list(csv.DictReader(s))


def supplements(root,out):
    raw=read_csv(root/'eval'/'measurements.csv')
    for row in raw:
        for k in row:
            if k=='dim':
                row[k]=int(row[k])
            elif k not in ('case','profile','method','seed'):
                row[k]=float(row[k])
    initial={(r['case'],r['profile'],r['dim'],r['method'],r['seed']):r for r in raw}
    def measure(q,x):
        return (1e6*median_time(lambda:q(x[3,:1],CLOCK[3]),101),
                1e6*median_time(lambda:q(x[3],CLOCK[3]),51))
    checks=[]
    for signal in ['flat','peak']:
        for case in CASES:
            for d in DIMS:
                profile=PROFILES[signal]
                x=sample(d,16)
                meta=dict(case=case,profile=signal,dim=d)
                if case=='C':
                    with np.load(root/'eval'/f'C_{d}_{signal}.npz') as data:
                        base=pair(data)
                else:
                    base=pair(loadref(root,'ref' if signal=='flat' else 'peak',d,case))
                z,_=feedback(base[1],case,profile)
                sat=float((abs(z)>=CAP).mean()) if 'B' in case else 0.
                pre=time.perf_counter()
                q=bellman(d,case,profile)
                setup=time.perf_counter()-pre
                p=stacked(q,x)
                one,batch=measure(q,x)
                chk=scores(p,stacked(bellman(d,case,profile,18),x),case,profile)
                checks.append(dict(**meta,method='bellman',seed='',**chk))
                raw.append(dict(**meta,method='bellman',seed='',**scores(p,base,case,profile),
                                setup_s=setup,one_us=one,batch_us=batch,sat=sat))
                for name in (['pinn','deeponet'] if signal=='flat' else ['deeponet']):
                    for seed in SEEDS:
                        tag=f'{case}_{name}_{d}_{seed}'
                        net=BoxTrial(d,name=='deeponet',case)
                        net.load_state_dict(torch.load(root/name/(tag+'.pt'),weights_only=True))
                        net.eval().requires_grad_(False)
                        pre=time.perf_counter()
                        q=cache_net(net,profile)
                        extra=time.perf_counter()-pre
                        p=stacked(q,x)
                        ff=torch.tensor(profile,dtype=torch.float32)[None,:]
                        def direct(xx,t):
                            return tuple(v.numpy() for v in net(torch.tensor(xx,dtype=torch.float32),
                                             torch.tensor([[t]],dtype=torch.float32),ff))
                        chk=scores(p,stacked(direct,x),case,profile)
                        assert max(chk.values())<2e-5
                        checks.append(dict(**meta,method=name,seed=seed,**chk))
                        one,batch=measure(q,x)
                        train=initial[case,signal,d,name,str(seed)]['setup_s']
                        raw.append(dict(**meta,method=name+'_cached',seed=seed,**scores(p,base,case,profile),
                                        setup_s=train+extra,one_us=one,batch_us=batch,sat=sat))
            print(signal,case,flush=True)
    save_csv(out/'measurements.csv',raw)
    save_csv(out/'cache_and_bellman_checks.csv',checks)
    summary=aggregate(raw)
    save_csv(out/'summary.csv',summary)
    return summary

def main(argv):
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--render',action='store_true')
    a=p.parse_args(argv)
    a.out.mkdir(parents=True,exist_ok=a.render)
    meta=manifest()
    start=time.perf_counter()
    meta['script_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if not a.render:
        supplements(a.root,a.out)
        meta['elapsed_s']=time.perf_counter()-start
        (a.out/'report.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    from hjb_box_plot import render
    render(read_csv(a.out/'summary.csv'),a.out)
