"""Score held-out trajectories. Freeze all model choices by validation, then pair by path."""
import json
from time import perf_counter
import numpy as np
from beam_field import dump,load,table,NT,NG,GRID,TIMES,MID,WT,ANCHOR,SEEDS
from beam_field_fit import infer_nn,infer_poly
from beam_field_classic import gm

SCOPES = ("anchor","segment")
TASKS = ("mid","field","centre_of_field","even","odd")
WINDOWS = ("best","recent","long")


def selection(d):
    return json.loads((d/"selected.json").read_text(encoding="utf8"))


def reduce_errors(z,mid=None):
    """z and mid are signed errors (mm). Keep an independent row per path."""
    assert np.isfinite(z).all() and np.max(abs(z[:,:,[0,-1]]))<1e-8
    if mid is None:
        mid = z[:,:,MID]
    assert np.isfinite(mid).all()
    sq = z**2
    point = sq[:,:,MID]
    integrated = sq @ WT
    odd = ((z-z[:,:,::-1])**2 @ WT)*.25
    u = np.stack([mid**2,integrated,point,integrated-odd,odd],axis=-1)
    loss = np.stack((u[:,ANCHOR],u.mean(1)),1)
    peak = np.column_stack([np.max(abs(z[:,ANCHOR]),1),np.max(abs(z),axis=(1,2))])
    # Spectrum of spatial error energy with the same trapezoid weights as the task.
    a = z[:,ANCHOR]*np.sqrt(WT)
    spectrum = np.linalg.eigvalsh(a.T @ a/len(a))[::-1]
    return dict(loss=loss,peak=peak,curve=sq.mean(0),first=z[0],spectrum=spectrum)


def batched(f,g,size):
    x = g.reshape(-1,13,6)
    return np.concatenate([f(x[j:j+size]) for j in range(0,len(x),size)]).reshape(len(g),NT,-1)


def supervised(d,src,method,seed=None):
    choices = selection(src)
    outputs = {}
    cache = {}
    for view in WINDOWS:
        candidates = tuple(choices[key][view] for key in ("field","mid"))
        if candidates in cache:
            outputs[view] = cache[candidates]
            continue
        tic = perf_counter()
        def eval_key(key,num):
            f = infer_poly(src/"models",key,num) if seed is None else infer_nn(src/"models",key,num,seed)
            return batched(f,d["geom"],512 if seed is None else 1024)
        err = d["lin"]-d["y"]
        err[:,:,1:-1] += eval_key("field",candidates[0])
        if method=="poly" and candidates[0]==candidates[1]:
            mid = err[:,:,MID]
            check = infer_poly(src/"models","mid",candidates[1])(d["geom"][:8,ANCHOR])
            np.testing.assert_allclose(mid[:8,ANCHOR],(d["lin"]-d["y"])[:8,ANCHOR,MID]+check.ravel(),atol=1e-8)
        else:
            mid = (d["lin"][:,:,MID]-d["y"][:,:,MID])+eval_key("mid",candidates[1])[:,:,0]
        outputs[view] = cache[candidates] = reduce_errors(err,mid)
        print(method,seed,view,candidates,round(perf_counter()-tic,1),"s",flush=True)
    return outputs


def save_metrics(path,values):
    np.savez_compressed(path,**{m+"__"+k:x for m,d in values.items() for k,x in d.items()})


def read_metrics(path):
    data = {}
    for col,x in load(path).items():
        name,k = col.split("__")
        data.setdefault(name,{})[k]=x
    return data


def baseline(args,d):
    err = d["lin"]-d["y"]
    data = {"linear":reduce_errors(err)}
    for i in range(NT):
        model = load(args.mixture/f"gm_{i}.npz")
        for j in range(0,len(err),1024):
            err[j:j+1024,i] += gm(d["mom"][j:j+1024,i],model)
    data["gm"] = reduce_errors(err)
    del err
    poly = supervised(d,args.poly,"poly")
    for v in WINDOWS:
        data["poly_"+v] = poly[v]
    save_metrics(args.out/"metrics.npz",data)


def run(args):
    import torch
    torch.set_num_threads(1)
    if args.stage=="timing":
        from beam_field_timing import timing
        return timing(args)
    d = load(args.confirm/"confirm.npz")
    if args.stage=="baseline":
        return baseline(args,d)
    data = read_metrics(args.baseline/"metrics.npz")
    for name,val in load(args.ensemble/"ensemble.npz").items():
        data[name] = reduce_errors(val-d["y"][:len(val)])
    seeds = []
    for seed in SEEDS:
        seeds.append(supervised(d,args.nn,"gru",seed))
    from beam_field_stats import report
    report(args,d,data,seeds)

