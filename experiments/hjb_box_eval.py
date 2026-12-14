"""Evaluate B, C and B+C. Same states, times, metrics, and in-process query boundaries."""
from hjb_box import BoxTrial, manifest, actuators, CAP, CASES
from hjb_box_classical import reduced, grid2, passive
from hjb_box_ref import sample, gauss_data, deterministic, prepare_path, adjoint
from hjb_sweep import (DIMS, SEEDS, T, LEVEL, CLOCK, PROFILES, exact, evaluate_coefficients)
from hjb_sweep_eval import median_time
from pathlib import Path
import argparse
import csv
import hashlib
import json
import time
import numpy as np
import torch


def feedback(grad,case,profile):
    n=grad.shape[-1]//2
    scale=LEVEL*np.sqrt(np.interp(CLOCK,np.arange(5)/4,profile))
    z=grad[...,n+actuators(n*2,case)]*scale[:,None,None]
    return z,-np.clip(z,-CAP,CAP) if 'B' in case else -z


def rel(err,truth):
    return float(np.linalg.norm(err)/np.linalg.norm(truth))


def scores(pred,truth,case,profile):
    v,g=pred
    v0,g0=truth
    z,u=feedback(g,case,profile)
    z0,u0=feedback(g0,case,profile)
    return dict(vrel=rel(v-v0,v0),grel=rel(g-g0,g0),zrel=rel(z-z0,z0),urel=rel(u-u0,u0),
                v_mae=float(abs(v-v0).mean()),g_rmse=float(np.sqrt(((g-g0)**2).mean())),
                u_rmse=float(np.sqrt(((u-u0)**2).mean())))


def stacked(query,x):
    preds=tuple(np.stack(y) for y in zip(*(query(xx,t) for xx,t in zip(x,CLOCK))))
    assert all(np.isfinite(y).all() for y in preds)
    return preds


def loadnet(root,d,case,name,seed,profile):
    net=BoxTrial(d,name=='deeponet',case)
    tag=f'{case}_{name}_{d}_{seed}'
    net.load_state_dict(torch.load(root/name/(tag+'.pt'),weights_only=True))
    net.eval().requires_grad_(False)
    signal=torch.tensor(profile,dtype=torch.float32).view(1,5)
    def query(x,t):
        xx=torch.as_tensor(x,dtype=torch.float32)
        return tuple(y.numpy() for y in net(xx,xx.new_full((1,1),t),signal))
    row=json.loads((root/name/'fit.json').read_text())['runs'][tag]
    return query,row['setup_s']


def classical(d,case,profile,method):
    if method=='scalar':
        return reduced(d,profile)
    if method=='grid':
        return grid2(profile,80,81)
    if method=='passive':
        return passive(d,case,profile)
    table={}
    for j,t in enumerate(CLOCK):
        data=gauss_data(d,case,t,12,profile)
        cache=prepare_path(data,case,64,31337+100*d+j) if method=='adj' else None
        table[t]=data,cache
    def query(x,t):
        data,cache=table[t]
        if method=='open':
            return deterministic(data,x,CAP if 'B' in case else np.inf)[:2]
        assert method=='adj'
        est=adjoint(data,x,case,64,None,cached=cache)
        return est['value'],est['grad']
    return query


def verify_net(case,op):
    torch.manual_seed(9714)
    net=BoxTrial(8,op,case).double()
    x=torch.randn(12,8,dtype=torch.float64,requires_grad=True)
    t=torch.rand(12,1,dtype=torch.float64,requires_grad=True)
    f=torch.rand(12,5,dtype=torch.float64)+.5 if op else torch.ones(12,5,dtype=torch.float64)
    v,g=net(x,t,f)
    gx,vt=torch.autograd.grad(v.sum(),(x,t),create_graph=True)
    lap=sum(torch.autograd.grad(gx[:,j].sum(),x,retain_graph=True)[0][:,j] for j in range(4,8))
    rho=x.new_tensor([np.interp(u,np.arange(5)/4,a) for u,a in zip(t.flatten().tolist(),f.tolist())])
    z=gx[:,4+net.joints]*LEVEL*torch.sqrt(rho[:,None])
    u=(-z).clamp(-CAP,CAP) if 'B' in case else -z
    res=vt.flatten()-T*((gx*(x@net.A.T)).sum(1)+.5*LEVEL**2*rho*lap+((z+.5*u)*u).sum(1))
    err=max((g-gx).abs().max().item(),(net.residual(x,t,f)-res).abs().max().item())
    assert err<1e-9
    return err


def save_csv(path,rows):
    with path.open('w',encoding='utf8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def aggregate(raw):
    groups={}
    for row in raw:
        k=tuple(row[key] for key in ['case','profile','dim','method'])
        groups.setdefault(k,[]).append(row)
    out=[]
    for group in groups.values():
        row={k:v for k,v in group[0].items() if k in ('case','profile','dim','method')}
        row['runs']=len(group)
        for key in group[0]:
            if key in row or key=='seed':
                continue
            a=np.array([r[key] for r in group])
            row[key]=float(a.mean())
            row[key+'_sd']=float(a.std(ddof=1)) if len(a)>1 else ''
        out.append(row)
    return out


def loadref(root,source,d,case):
    with np.load(root/source/f'{case}_{d}.npz') as val:
        return {k:val[k] for k in val.files}


def pair(ref):
    return ref['value'],ref['grad']


def main(argv):
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args(argv)
    root=args.root
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter()
    rows,checks=[],[]
    log=manifest()
    log.update(used_per_time=16,paths_seed='31337+100*d+j',timing_tau=CLOCK[3],
               timing_batch=16,files={fn.name:hashlib.sha256(fn.read_bytes()).hexdigest()
                                      for fn in Path(__file__).parent.glob('hjb_box*.py')},
               autodiff_check={f'{case}_{op}':verify_net(case,op) for case in CASES for op in [False,True]})
    for key in ('pinn','deeponet'):
        fit=json.loads((root/key/'fit.json').read_text())
        assert len(fit['runs'])==54 and fit['box_hash']==log['box_hash']
        log[key+'_fit_s']=sum(z['setup_s'] for z in fit['runs'].values())
    for signal in ('flat','peak'):
        profile=PROFILES[signal]
        for d in DIMS:
            x=sample(d,16)
            for case in CASES:
                meta=dict(case=case,profile=signal,dim=d)
                def check(name,pred,base):
                    checks.append(dict(**meta,test=name,**scores(pred,base,case,profile)))
                proxy=None
                if signal=='flat' or case!='C':
                    proxy=loadref(root,'ref' if signal=='flat' else 'peak',d,case)
                    mid=pair(proxy)
                    if signal=='flat':
                        coarse=pair(loadref(root,'coarse',d,case))
                        check('24x512_vs_48x1024',coarse,mid)
                        if d<=4 and case=='BC':
                            assert np.array_equal(mid[0],pair(loadref(root,'ref',d,'B'))[0])
                    log[f'{case}_{d}_{signal}']=dict(gap=rel(proxy['gap'],mid[0]),
                         grad_bound=rel(proxy['grad_bound'],mid[1]),alpha=float(proxy['alpha'].min()))
                if case=='C':
                    truth=stacked(reduced(d,profile,160,2001,8),x)
                    np.savez_compressed(out/f'C_{d}_{signal}.npz',value=truth[0],grad=truth[1])
                    check('scalar_refine',stacked(reduced(d,profile,80,1001,6),x),truth)
                    if d<=4:
                        check('scalar_vs_A',truth,evaluate_coefficients(x,exact(d,profile)))
                    if signal=='flat':
                        check('proxy_vs_scalar',mid,truth)
                else:
                    truth=mid
                    if d==2 and case=='B' and signal=='flat':
                        grid=stacked(grid2(profile,256,161),x)
                        check('grid_refine',stacked(grid2(profile,144,121),x),grid)
                        check('proxy_vs_grid',mid,grid)
                        dt=gauss_data(d,case,CLOCK[0],48,profile)
                        repeat=adjoint(dt,x[0],case,1024,81003+100*d)
                        assert max(abs(repeat[k]-proxy[k][0]).max() for k in proxy)<1e-12
                z,_=feedback(truth[1],case,profile)
                sat=float((abs(z)>=CAP).mean()) if 'B' in case else 0.
                methods=['adj','open','passive']
                if case=='C':
                    methods+=['scalar']
                elif d==2 and signal=='flat':
                    methods+=['grid']
                todo=[(key,None) for key in methods]+[(key,s) for key in ('pinn','deeponet')
                      if key=='deeponet' or signal=='flat' for s in SEEDS]
                for key,seed in todo:
                    if seed is not None:
                        q,setup=loadnet(root,d,case,key,seed,profile)
                    else:
                        a=time.perf_counter()
                        q=classical(d,case,profile,key)
                        setup=time.perf_counter()-a
                    pred=stacked(q,x)
                    single=median_time(lambda:q(x[3,:1],CLOCK[3]),31)
                    batch=median_time(lambda:q(x[3],CLOCK[3]),13)
                    row=dict(**meta,method=key,seed=seed if seed else '',**scores(pred,truth,case,profile),
                             setup_s=setup,one_us=single*1e6,batch_us=batch*1e6,sat=sat)
                    rows.append(row)
                print(signal,d,case,round(time.perf_counter()-start,1),flush=True)
            save_csv(out/'measurements.csv',rows)
            save_csv(out/'summary.csv',aggregate(rows))
            save_csv(out/'checks.csv',checks)
            log['elapsed_s']=time.perf_counter()-start
            (out/'eval.json').write_text(json.dumps(log,indent=2),encoding='utf8')
