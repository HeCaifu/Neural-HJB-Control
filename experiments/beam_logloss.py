"""Repeat the published four-state test with log-value regression, keeping exact Gaussian backups."""
from pathlib import Path
import argparse
import hashlib
import time
import numpy as np
import torch
from beam_stage2 import (Residual, Backup, N, CASES, SEEDS, PENALTY, beam, pack,
                         metadata, tensor, write_json)
from beam_net_eval import (Controller, TEST_SEED, PATHS, evaluate, refdirs, read, probes, R)
from beam_net_audit import rel

EPS = 0.01
OLD = Path("results/windows_ryzen7h260_cpu/20261213_beam_stage2_n16_w80_v1")


def known(b, k, z):
    x = b.sig*z
    p = np.maximum(x@b.C.T - b.edges[k], 0.)
    return (.5*((x@b.P[k])*x).sum(1) + b.offset[k]
            + b.weights[k]*PENALTY*(p*p).sum(1))


def log_head(net, z, base, unit, y, ridge, initial):
    """Head update using linearized log value errors, no spatial gradient labels.

    At initialization weighted LS with target Jacobian, after Adam perform
    damped Gauss-Newton steps, accepting only decreases in the actual log MSE.
    The log is applied after adding back both known terms in physical units.
    """
    w, t, a, l, c = net.export()
    h = np.maximum(z@w.T+t, 0.)
    A = np.column_stack([h*h, z, np.ones(len(z))])
    p = np.r_[a,l,c]
    eye = ridge*len(z)*np.eye(A.shape[1])
    if initial:
        B = A*(unit/(EPS+y))[:,None]
        p = np.linalg.solve(B.T@B+eye,B.T@((y-base)/(EPS+y)))
    ref = np.log1p(y/EPS)
    def error(p):
        return np.log1p(np.maximum(base+unit*(A@p),0.)/EPS)-ref
    for _ in range(4):
        r = error(p)
        old = r@r
        B = A*(unit/(EPS+np.maximum(base+unit*(A@p),0.)))[:,None]
        dp = np.linalg.solve(B.T@B+eye,B.T@r)
        for step in (1.,.5,.25,.125,.0625):
            q = p-step*dp
            e = error(q)
            if e@e < old:
                p = q
                break
        else:
            break
    with torch.no_grad():
        net.a.copy_(tensor(p[:len(w)]))
        net.lin.copy_(tensor(p[len(w):-1]))
        net.c.copy_(tensor(p[-1]))


def fit(b, seed, cfg):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed+8850)
    layers, stats = [], []
    for k in reversed(range(N)):
        target = Backup(b,k,layers[0] if layers else None)
        n = cfg.points
        z = rng.normal(size=(n,b.d))*rng.choice([.35,.60,.90],size=(n,1),p=[.35,.45,.20])
        z = z.clip(-2.5,2.5)
        z[:n//8] = rng.uniform(-1,1,(n//8,b.d))
        if hasattr(b,'sample_scale'):
            z *= b.sample_scale
        z[0] = 0.
        _,v,_ = target.evaluate(z,True)
        base = known(b,k,z)
        y = base + b.sig**2*v
        assert np.isfinite(y).all() and np.min(y)>=0, (k, y.min())
        # Fixed readout units. The shared Gaussian evaluator works in sigma^2 units.
        scale = max(np.sqrt(np.mean((v/(.5+(z*z).sum(1)))**2)),1.e-4)
        unit = b.sig**2*scale
        model = Residual(b,k,cfg.width,seed)
        log_head(model,z,base,unit,y,.0001,True)
        opt = torch.optim.Adam(model.parameters(),lr=.006,foreach=False)
        X,Y,B = map(tensor,(z,np.log1p(y/EPS),base))
        for it in range(cfg.iterations):
            opt.param_groups[0]['lr'] = .00012+.00588*.5*(1+np.cos(np.pi*it/cfg.iterations))
            ix = torch.randint(n,(cfg.batch,))
            pred = B[ix]+unit*model(X[ix])
            loss = (torch.log1p(pred.clamp_min(0.)/EPS)-Y[ix]).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        log_head(model,z,base,unit,y,1.e-7,False)
        w,t,a,lin,c = model.export()
        pred = base+unit*(np.maximum(z@w.T+t,0.)**2@a+z@lin+c)
        assert np.isfinite(pred).all()
        layers.insert(0,(w,t,a*scale,lin*scale,c*scale))
        stats.append(dict(k=k,scale=scale,min_target=float(y.min()),min_fit=float(pred.min()),
                          negative=int((pred<0).sum()),state_hash=hashlib.sha256(z.tobytes()).hexdigest(),
                          mse=float(np.mean((np.log1p(pred.clip(min=0)/EPS)-np.log1p(y/EPS))**2))))
    return layers,stats


def trial(case,cfg):
    b = beam(case)
    dest = cfg.out/case
    dest.mkdir(parents=True,exist_ok=False)
    noise = b.noise(PATHS,TEST_SEED)
    gp,bp = refdirs(b)
    model = read(gp/'model.json')
    assert model == read(bp/'model.json')
    assert model['noise_hash'] == hashlib.sha256(noise.tobytes()).hexdigest()
    for k,v in b.info().items():
        assert np.allclose(model[k],v,atol=1e-12,rtol=1e-12)
    ref = read(gp/'49.json')
    obs = np.array(ref['probes'])[:,-1].reshape(4,128)
    with np.load(OLD/'audit_v2'/(case+'.npz')) as data:
        dgrid = data['dgrid']
    meta = dict(**metadata(),probe_seed=41729,test_seed=TEST_SEED,paths=PATHS,
                settings=vars(cfg)|{'out':str(cfg.out)},noise_hash=model['noise_hash'],
                loss="MSE(log1p(max(0,Vnet)/0.01), log1p(Bellman_total/0.01))", fits={})
    write_json(dest/'run.json',meta)
    for seed in SEEDS:
        t = time.perf_counter()
        layers,stats = fit(b,seed,cfg)
        tt = time.perf_counter()-t
        np.savez_compressed(dest/f'weights_{seed}.npz',**pack(layers))
        ctrl = Controller(b,layers,'value')
        raw,probe,detail = evaluate(b,ctrl,ref,noise)
        direction = []
        for (k,x),u in zip(probes(b),obs):
            bk = ctrl.backups[k]
            z,v = x/b.sig,u/b.sig
            pos,_ = bk.gaussian(z@bk.fw+bk.t+v[:,None]*bk.dw)
            direction.extend(b.sig*((bk.H-b.h*R)*v+bk.H*(z@bk.K)+pos@bk.da+bk.dlin))
        detail['dcontinuation_rel'] = rel(np.array(direction),dgrid)
        meta['fits'][str(seed)] = dict(train_s=tt, metrics=detail, layers=stats,
                           cost=raw['cost'].mean(),success=1-raw['hit'].mean(),
                           total_s=time.perf_counter()-t)
        np.savez_compressed(dest/f'paths_{seed}.npz',**raw,probes=probe,direction=direction)
        write_json(dest/'run.json',meta)
        print(case,seed,round(tt,2),round(1-raw['hit'].mean(),6),raw['cost'].mean(),
              detail['action_rel'],sum(x['negative'] for x in stats),flush=True)


def main(argv):
    p = argparse.ArgumentParser()
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--case',choices=list(CASES),required=True)
    p.add_argument('--points',type=int,default=12288)
    p.add_argument('--iterations',type=int,default=1000)
    p.add_argument('--width',type=int,default=80)
    p.add_argument('--batch',type=int,default=768)
    cfg = p.parse_args(argv)
    trial(cfg.case,cfg)
