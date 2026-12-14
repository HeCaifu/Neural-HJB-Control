"""Validation-locked comparisons, clustered by path. No synthetic posterior labels."""
import csv
import time
import numpy as np
from beam_continuous import arrays,SIZES,OLD
from beam_filter import dump,table,SEEDS
from beam_continuous_fit import VIEWS,geometry
from beam_filter_features import schedule,extract


def rows(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def choices(args):
    chosen = {}
    for family,src in [("poly",args.poly),("nn",args.neural)]:
        records = rows(src/"selection.csv")
        for n in SIZES:
            scores = {v:np.mean([float(r["valid"]) for r in records
                    if r["view"]==v and int(r["n"])==n]) for v in VIEWS}
            chosen[f"{family}_{n}"] = min(scores,key=scores.get)
    return chosen


def frozen_audit(m,args):
    # Compare the original load coordinates with the actual range seen in training.
    from beam_filter_features import simulate
    import joblib
    b = m.b
    means = b.templates("R",8)
    full = schedule(b,means,"0F")
    sub = (full[0],full[1],full[2][:501])
    train = []
    for first in range(0,4096,256):
        y,z = simulate(b,means,"R",27111,np.arange(256)%4,first//4)
        train.append(extract(b,sub,y[:501])[:,-1,-3:])
    train = np.concatenate(train).astype(float)
    d,y = m.raw(4096,27114)
    new = extract(b,sub,y)[:,-1]
    feat = new[:,-3:].astype(float)
    pred = joblib.load(OLD/"models"/"poly5.joblib").predict(feat)+new[:,8]-d["common"]
    stored = arrays(args.data/"frozen.npz")["poly"]
    np.testing.assert_allclose(pred,stored,atol=1e-6,rtol=2e-7)
    scaled = abs((feat-train.mean(0))/train.std(0))
    audit = dict(training_min=train.min(0),training_max=train.max(0),
                 test_min=feat.min(0),test_max=feat.max(0),
                 test_outside_box=np.mean(np.any((feat<train.min(0))|(feat>train.max(0)),axis=1)),
                 deviation_in_train_sds=np.quantile(scaled,[.5,.95,.99],axis=0),
                 poly_abs_error_quantiles=np.quantile(abs(pred-d["target"]),[.5,.95,.99,1.]),
                 replay_max=float(abs(pred-stored).max()))
    dump(args.out/"extrapolation.json",audit)


def statistic(split,name,p,target,ref):
    e = p-target
    return dict(split=split,method=name,n=len(target),runs=len(p),mse=np.mean(e**2),
                rmse=np.sqrt(np.mean(e**2)),mae=np.mean(abs(e)),q95=np.quantile(abs(e),.95),
                q99=np.quantile(abs(e),.99),dist_to_adaptive=np.sqrt(np.mean((p-ref)**2)))


def collect(m,args,name,chosen):
    d = arrays(args.data/(name+".npz"))
    filt = arrays(args.filter/(name+".npz"))
    nn = arrays(args.neural/(name+".npz"))
    pol = arrays(args.poly/(name+".npz"))
    target = d["target"]
    pr = {"kf":d["linear"]}
    pr.update({k:v for k,v in filt.items() if "ess" not in k})
    geo = geometry(m,d["x"])
    pr["geomid"] = d["linear"]+geo.mean(1)
    pr.update(pol)
    for n in SIZES:
        for view in VIEWS:
            key = f"nn_{view}_{n}"
            pr[key] = np.stack([nn[key+"_"+str(s)] for s in SEEDS])
        for k in ("nn","poly"):
            short = f"{k}_{n}"
            pr[short] = pr[k+"_"+chosen[short]+"_"+str(n)]
    if name=="test":
        old = arrays(args.data/"frozen.npz")
        for key in ("linear4","nominal","boost","poly"):
            pr["old_"+key] = old[key]
        for k in ("M3","M3scalar","M2","Pair","MLP"):
            pr["old_"+k] = np.stack([v for key,v in old.items() if key.split("_")[0]==k])
    for key,v in pr.items():
        pr[key] = np.atleast_2d(v)
        assert np.isfinite(v).all() and v.shape[-1]==len(target)
    stats = [statistic(name,k,v,target,filt["adaptive"]) for k,v in pr.items()]
    single = [statistic(name,f"{k}_{seed}",p[None,:],target,filt["adaptive"]) for k,v in pr.items()
              if len(v)==3 for seed,p in zip(SEEDS,v)]
    losses = {k:np.mean((v-target)**2,axis=0) for k,v in pr.items()}
    return stats,single,losses


def bootstrap(losses,split):
    comparisons = [("adaptive","kf"),("refined","adaptive"),("adaptive","bank131072"),
                   ("is1024_0","is2048_0"),("geomid","adaptive")]
    for n in SIZES:
        a,b = f"nn_{n}",f"poly_{n}"
        comparisons.extend([(a,b),(a,"adaptive"),(a,"refined"),(a,"kf"),(a,"bank131072"),
                            (b,"kf"),(b,"adaptive"),(a,"geomid")])
        for v in VIEWS:
            comparisons.append((f"nn_{v}_{n}",f"poly_{v}_{n}"))
        for f in ("nn","poly"):
            comparisons.append((f"{f}_geometry_{n}",f"{f}_five_{n}"))
    if split=="test":
        comparisons += [("old_"+k,"kf") for k in ("M3","MLP","Pair","nominal","linear4")]
    keys = list(dict.fromkeys(k for pair in comparisons for k in pair))
    x = np.column_stack([losses[k] for k in keys])
    n = len(x)
    rng = np.random.default_rng(27231)
    means = np.empty((5000,len(keys)))
    for j in range(0,len(means),100):
        count = np.stack([np.bincount(rng.integers(0,n,n),minlength=n) for i in range(100)])
        means[j:j+100] = count @ x/n
    samples = dict(zip(keys,means.T))
    out = []
    for a,b in comparisons:
        x,y = losses[a],losses[b]
        r,s = samples[a],samples[b]
        line = dict(split=split,first=a,second=b,mse_delta=(x-y).mean(),
                    decrease_pct=100*(1-x.mean()/y.mean()),rmse_delta=np.sqrt(x.mean())-np.sqrt(y.mean()))
        for key,d in [("mse",r-s),("pct",100*(1-r/s)),("rmse",np.sqrt(r)-np.sqrt(s))]:
            for suffix,v in zip(("lo_adj","lo","hi","hi_adj"),np.quantile(d,[.00625,.025,.975,.99375])):
                line[key+"_"+suffix] = v
        out.append(line)
    return out


def run(m,args):
    chosen = choices(args)
    dump(args.out/"selected.json",chosen)
    if args.stage=="cost":
        from beam_continuous_speed import timing
        return timing(m,args,chosen)
    stats,seeds,pairs = [],[],[]
    for split in ("test","fresh"):
        result,individual,loss = collect(m,args,split,chosen)
        stats.extend(result)
        seeds.extend(individual)
        pairs.extend(bootstrap(loss,split))
        for r in result:
            if r["method"] in ("adaptive","kf","nn_4096","nn_65536","poly_4096","poly_65536","refined"):
                print(split,r["method"],round(r["rmse"],6),flush=True)
    table(args.out/"summary.csv",stats)
    table(args.out/"seeds.csv",seeds)
    table(args.out/"paired.csv",pairs)
    frozen_audit(m,args)

