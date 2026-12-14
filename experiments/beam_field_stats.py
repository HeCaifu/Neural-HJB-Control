"""Pathwise paired contrasts, in percentage points and physical units."""
import numpy as np
from beam_field import dump,load,table,NT,NG,GRID,TIMES,MID,WT,ANCHOR,SEEDS
from beam_field_score import SCOPES,TASKS,WINDOWS,save_metrics,selection

B = 5000


def paired(measures,n,seed):
    # Count bootstrap path multiplicities once per batch for all methods, times and tasks.
    rng = np.random.default_rng(seed)
    names = list(measures)
    x = np.stack([measures[m]["loss"][:n] for m in names],1)
    out = np.empty((B,*x.shape[1:]))
    for j in range(0,B,50):
        h = rng.integers(0,n,(50,n))
        counts = np.stack([np.bincount(t,minlength=n) for t in h])
        out[j:j+50] = (counts @ x.reshape(n,-1)/n).reshape(50,*x.shape[1:])
    return {name:out[:,i] for i,name in enumerate(names)}


def bounds(row,k,a):
    row[k+"_lo95"],row[k+"_hi95"] = np.quantile(a,[.025,.975])


def contrasts(data,n,seed,subset=False):
    boot = paired(data,n,seed)
    pairs = [("gru_best",m) for m in ("poly_best","gm","linear")]
    if subset:
        pairs += [("gru_best",m) for m in ("ens256","ens1024")]
    else:
        pairs += [("gru_"+k,"poly_"+k) for k in ("recent","long")]
    rows,tests = [],[]
    for net,ref in pairs:
        la = data[net]["loss"][:n]
        lb = data[ref]["loss"][:n]
        a,b = la.mean(0),lb.mean(0)
        ga = 100*(1-a/b)
        bs = 100*(1-boot[net]/boot[ref])
        for j,s in enumerate(SCOPES):
            ident = dict(n=n,scope=s,nn=net,reference=ref)
            for k,task in enumerate(TASKS):
                row = dict(**ident,task=task,gain_pct=ga[j,k],
                           reduction_um=1000*(np.sqrt(b[j,k])-np.sqrt(a[j,k])),
                           win_pct=100*np.mean(la[:,j,k]<lb[:,j,k]))
                bounds(row,"gain_pct",bs[:,j,k])
                bounds(row,"reduction_um",1000*(np.sqrt(boot[ref][:,j,k])-np.sqrt(boot[net][:,j,k])))
                rows.append(row)
            delta = bs[:,j,1]-bs[:,j,0]
            primary = (not subset and j==0 and net=="gru_best")
            row = dict(**ident,primary=primary,mid_pct=ga[j,0],field_pct=ga[j,1],
                       delta_pp=ga[j,1]-ga[j,0],same_head_delta_pp=ga[j,1]-ga[j,2])
            bounds(row,"delta_pp",delta)
            bounds(row,"same_head_delta_pp",bs[:,j,1]-bs[:,j,2])
            row["family_lo"],row["family_hi"] = np.quantile(delta,[.05/6,1-.05/6]) if primary else ("","")
            tests.append(row)
    return rows,tests


def peak_contrast(poly,gru):
    # P95 for each single trained model, then mean over initializations. Same path draw.
    rng = np.random.default_rng(27433)
    a = np.stack([poly["peak"]]+[s["best"]["peak"] for s in gru])
    n = a.shape[1]
    rows = []
    for j,w in enumerate(SCOPES):
        x = a[:,:,j].copy()
        q = np.quantile(x,.95,axis=1)
        row = dict(scope=w,poly_mm=q[0],gru_mm=q[1:].mean(),reduction_um=1000*(q[0]-q[1:].mean()))
        res = []
        for k in range(0,B,20):
            ids = rng.integers(0,n,(20,n))
            y = np.quantile(x[:,ids],.95,axis=2,overwrite_input=True)
            res.extend(1000*(y[0]-y[1:].mean(0)))
        bounds(row,"reduction_um",res)
        rows.append(row)
    return rows


def report(args,d,data,seeds):
    out = args.out
    n = len(d["y"])
    r = load(args.confirm/"confirm_replay.npz")
    m = len(r["obs"])
    assert all(len(data[f"ens{i}"]["loss"])==m for i in (256,1024))
    def averages(view):
        return {k:np.mean([s[view][k] for s in seeds],axis=0) for k in seeds[0][view]}
    for view in WINDOWS:
        # No averaging of predictions for scoring. Save first path of seed 11 as illustration.
        head = averages(view)
        head["first"] = seeds[0][view]["first"]
        del head["peak"]  # compute tail quantiles per model below
        data["gru_"+view] = head
    save_metrics(out/"gru_seeds.npz",{"seed"+str(t):s["best"] for t,s in zip(SEEDS,seeds)})
    dump(out/"choices.json",dict(poly=selection(args.poly),nn=selection(args.nn),
          paths=n,subset=m,B=B,seeds=SEEDS,bootstrap=27431,subset_bootstrap=27434,tail_bootstrap=27433))
    truth = d["y"][0]+r["common"][0]
    np.savez(out/"example.npz",truth=truth,grid=GRID,times=TIMES,loads=r["loads"][0],
             **{k:v["first"]+truth for k,v in data.items()})
    rows,curves,perseed,spec = [],[],[],[]
    for name,val in data.items():
        neural = name.startswith("gru_")
        members = [s[name[4:]] for s in seeds] if neural else [val]
        for size in (n,m):
            if size>len(val["loss"]):
                continue
            mse = val["loss"][:size].mean(0)
            peaks = np.mean([np.quantile(v["peak"][:size],.95,axis=0) for v in members],0)
            for j,w in enumerate(SCOPES):
                rows.append(dict(n=size,scope=w,method=name,peak95_mm=peaks[j],
                   **{task+"_mse":mse[j,i] for i,task in enumerate(TASKS)},
                   **{task+"_rmse":np.sqrt(mse[j,i]) for i,task in enumerate(TASKS)}))
                if neural:
                    for seed,single in zip(SEEDS,members):
                        err = single["loss"][:size,j].mean(0)
                        perseed.append(dict(n=size,scope=w,method=name,seed=seed,mid_rmse=np.sqrt(err[0]),
                                field_rmse=np.sqrt(err[1]),peak95_mm=np.quantile(single["peak"][:size,j],.95)))
        c = val["curve"]
        np.testing.assert_allclose((c @ WT)[ANCHOR],val["loss"][:,0,1].mean(),rtol=1e-9)
        for i,t in enumerate(TIMES):
            for x,u in zip(GRID,c[i]):
                curves.append(dict(n=len(val["loss"]),method=name,time_ms=t,x_m=round(x,3),mse=u,rmse=np.sqrt(u)))
        ev = val["spectrum"]
        spec.append(dict(method=name,first_pct=100*ev[0]/sum(ev),two_pct=100*sum(ev[:2])/sum(ev),
                         three_pct=100*sum(ev[:3])/sum(ev),effective=sum(ev)**2/sum(ev**2)))
    table(out/"summary.csv",rows)
    table(out/"seed_metrics.csv",perseed)
    table(out/"curves.csv",curves)
    table(out/"spectrum.csv",spec)
    full = {k:v for k,v in data.items() if len(v["loss"])==n}
    a,b = contrasts(full,n,27431)
    p,q = contrasts(data,m,27434,True)
    table(out/"paired.csv",a+p)
    table(out/"expansion.csv",b+q)
    print([r for r in b if r["primary"]],flush=True)
    table(out/"peak.csv",peak_contrast(data["poly_best"],seeds))

