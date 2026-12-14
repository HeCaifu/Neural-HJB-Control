"""Paired uncertainty, independent chronological replay and per-query runtime."""
import csv
import numpy as np
from time import perf_counter_ns
from beam_moving import arrays,SIZES,table,dump,SEEDS
from beam_moving_fit import VIEWS,coords,network
from beam_moving_model import Moving,geometry
from beam_moving_classic import predict
from beam_moving_audit import compiled


def read(path):
    with path.open(encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def selection(args):
    nn = read(args.nn/"selection.csv")
    poly = read(args.poly/"selection.csv")
    decay = read(args.decay/"selection.csv")
    answer = {}
    for n in SIZES:
        selected = {}
        for name,log in [("nn",nn),("poly",poly)]:
            group = [v for v in log if int(v["n"])==n]
            scores = {s:float(np.mean([float(r["valid"]) for r in group if r["view"]==s]))
                      for s in sorted({r["view"] for r in group})}
            best = min(scores,key=scores.get)
            selected[name] = name+"_"+str(n)+"_"+best
            if name=="poly":
                loss = float(next(r["valid"] for r in decay if int(r["n"])==n))
                selected["extended"] = ("decay_"+str(n) if loss<scores[best] else selected["poly"])
        answer[n] = selected
    return answer


def summary(split,truth,pred):
    rows,singles = [],[]
    loss = {}
    for name,p in pred.items():
        err = np.atleast_2d(p)-truth
        assert np.isfinite(err).all()
        loss[name] = (err**2).mean(0)
        rows.append(dict(split=split,method=name,paths=len(truth),runs=len(err),
                rmse=np.mean(err**2)**.5,mse=np.mean(err**2),mae=np.mean(abs(err)),
                p95=np.quantile(abs(err),.95),p99=np.quantile(abs(err),.99)))
        if len(err)==3:
            for i,seed in enumerate(SEEDS):
                singles.append(dict(split=split,method=name,seed=seed,rmse=np.mean(err[i]**2)**.5))
    return rows,singles,loss


def pairs(split,loss,choice):
    tests = []
    for n in SIZES:
        a = choice[n]["nn"]
        for b in list(dict.fromkeys([choice[n]["poly"],choice[n]["extended"],"mixture","kf",
                                     f"nn_{n}_now",f"nn_{n}_recent",f"nn_{n}_history"])):
            if a in loss and b in loss and a!=b:
                tests.append((a,b))
        for v in VIEWS:
            a,b = f"nn_{n}_{v}",f"poly_{n}_{v}"
            if a in loss and b in loss:
                tests.append((a,b))
    tests += [(choice[32768]["nn"],q) for q in loss if q.startswith(("ens_","stable_","particles_"))]
    keys = list(dict.fromkeys(k for pair in tests for k in pair))
    L = np.column_stack([loss[k] for k in keys])
    rng = np.random.default_rng(27331)
    n = len(L)
    boot = np.empty((5000,len(keys)))
    for i in range(0,5000,100):
        w = np.stack([np.bincount(rng.integers(0,n,n),minlength=n) for _ in range(100)])
        boot[i:i+100] = w @ L/n
    p = dict(zip(keys,boot.T))
    out = []
    for a,b in tests:
        x,y = loss[a].mean(),loss[b].mean()
        r,s = p[a],p[b]
        row = dict(split=split,first=a,second=b,decrease_pct=100*(1-x/y),rmse_diff=x**.5-y**.5,
                   mse_diff=x-y)
        for name,samples in [("pct",100*(1-r/s)),("rmse",r**.5-s**.5),("mse",r-s)]:
            for tag,val in zip(("lo_adj","lo","hi","hi_adj"),np.quantile(samples,[.00625,.025,.975,.99375])):
                row[name+"_"+tag] = val
        out.append(row)
    return out


def loader(args,fit,selected,all_seeds=True):
    import torch
    torch.set_num_threads(1)
    methods = {}
    for key in sorted(selected):
        if key=="kf":
            methods[key] = [lambda d: d["lin"]]
        if key=="mixture":
            par = arrays(args.mixture/"model.npz")
            def mixture(d,par=par):
                z = d["mom"].reshape(len(d["lin"]),-1)[:,par["ix"]]
                return d["lin"]+predict(z,par)
            methods[key] = [mixture]
        if key.startswith(("poly","decay")):
            if "decay" in key:
                params = arrays(args.decay/(key+".npz"))
                view = "history"
            else:
                params = arrays(args.poly/"models"/(key+".npz"))
                view = key.split("_")[-1]
            def poly(d,p=params,v=view):
                x = (coords(d,v,fit["signs"])[0]-p["mu"])/p["sd"]
                x = np.column_stack((x,np.ones(len(x))))
                return d["lin"]+np.prod(x[:,p["idx"]],2) @ p["coef"]+p["bias"]
            methods[key]=[poly]
        if key.startswith("nn"):
            view = key.split("_")[-1]
            methods[key] = []
            for seed in SEEDS if all_seeds else (11,):
                st = torch.load(args.nn/"models"/f"{key}_{seed}.pt",map_location="cpu",weights_only=True)
                net = network(len(st["sign"]),st["gru"])
                net.load_state_dict(st["state"])
                net.double().eval()
                @torch.inference_mode()
                def neural(d,v=view,model=net,sign=st["sign"],mu=st["mu"].numpy(),sd=st["sd"].numpy()):
                    x = (coords(d,v,fit["signs"])[0]-mu)/sd
                    x = torch.as_tensor(x,dtype=torch.float64)
                    a,b = model(torch.cat((x,x*sign),0)).flatten().chunk(2)
                    return d["lin"]+.5*(a+b).double().numpy()
                methods[key].append(neural)
    return methods


def read_out(args,name):
    d = arrays(args.data/(name+".npz"))
    pred = {"kf":d["lin"],"mixture":arrays(args.mixture/(name+".npz"))["mixture"]}
    pred.update(arrays(args.poly/(name+".npz")))
    pred.update(arrays(args.decay/(name+".npz")))
    n = arrays(args.nn/(name+".npz"))
    for key in dict.fromkeys(k.rsplit("_",1)[0] for k in n):
        pred[key] = np.stack([n[key+"_"+str(s)] for s in SEEDS])
    return d,pred


def apply_all(d,models):
    return {k:np.stack([f(d) for f in funcs]) for k,funcs in models.items()}


def timing(args,chosen,fit):
    import torch
    op,off = compiled(Moving(),fit)
    # All selected models use estimated moments. Do not compute unused spectral features.
    ids = np.r_[np.arange(66),len(off)-1]
    op,off = op[:,ids].copy(),off[ids]
    models = loader(args,fit,chosen,False)
    data = arrays(args.audit/"raw.npz")
    n = 512
    obs = data["obs"][:n].reshape(n,-1)
    def once(x,key):
        z = x @ op+off
        lin = z[:,65]
        if key=="kf":
            return lin+z[:,-1]
        mom = z[:,:65].reshape(1,13,5)
        d = dict(mom=mom,lin=lin)
        if key!="mixture":
            d["geom"] = geometry(mom)
        return models[key][0](d)+z[:,-1]
    rng = np.random.default_rng(27336)
    elapsed = {k:[] for k in models}
    result = {k:[] for k in models}
    for k in models:
        for i in range(20):
            once(obs[i:i+1],k)
    for i in range(n):
        for key in rng.permutation(list(models)):
            tic = perf_counter_ns()
            out = once(obs[i:i+1],key)
            elapsed[key].append((perf_counter_ns()-tic)/1000)
            result[key].append(out[0])
    rows = []
    for key,t in elapsed.items():
        e = np.max(abs(np.array(result[key])-data["common"][:n]-models[key][0](data)[:n]))
        assert e<1e-4,(key,e)
        rows.append(dict(method=key,n=n,median_us=np.median(t),p95_us=np.quantile(t,.95),
                         mean_us=np.mean(t),max_delta=e))
    table(args.out/"latency.csv",rows)
    dump(args.out/"settings.json",dict(seed=27336,warmup=20,threads=1,network_seed=11))
    print(rows,flush=True)


def run(args):
    choice = selection(args)
    dump(args.out/"selected.json",choice)
    print(choice,flush=True)
    fit = arrays(args.data/"calibration.npz")
    selected = {"kf","mixture","nn_32768_recent","poly_32768_recent","nn_32768_now"}
    for c in choice.values():
        selected.update(c.values())
    if args.stage=="timing":
        timing(args,selected,fit)
        return
    stats,byseed,paired = [],[],[]
    models = loader(args,fit,selected)
    cross_checks = []
    def add(split,y,pred):
        a,b,c = summary(split,y,pred)
        stats.extend(a)
        byseed.extend(b)
        paired.extend(pairs(split,c,choice))
    for name in ("test","fresh"):
        d,pr = read_out(args,name)
        # Use double-precision CPU evaluation for all neural candidates, including
        # the identical frozen networks evaluated during the raw replay.
        for key in [key for key in pr if key.startswith("nn_")]:
            funcs = models.get(key) or loader(args,fit,{key})[key]
            parts = []
            for i in range(0,len(d["lin"]),512):
                sub = {k:v[i:i+512] for k,v in d.items()}
                parts.append(np.stack([f(sub) for f in funcs]))
            v = np.column_stack(parts)
            e = v-pr[key]
            before = np.mean((pr[key]-d["y"])**2)**.5
            after = np.mean((v-d["y"])**2)**.5
            cross_checks.append(dict(split=name,key=key,cuda_rmse=before,cpu_rmse=after,
                         max_delta=np.max(abs(e)),rms_delta=np.mean(e**2)**.5))
            pr[key] = v
        add(name,d["y"],pr)
        if name=="test":
            limited = {k:np.atleast_2d(v)[:,:512] for k,v in pr.items() if k in selected}
            limited.update(arrays(args.ensemble/"predictions.npz"))
            limited.update(arrays(args.stable/"predictions.npz"))
            q = arrays(args.mixture/"particles.npz")
            limited.update({"particles_"+k.split("_")[1]:v for k,v in q.items() if k.startswith("pred_")})
            add("shared512",d["y"][:512],limited)
    table(args.out/"precision.csv",cross_checks)
    raw = arrays(args.audit/"raw.npz")
    add("raw",raw["y"],apply_all(raw,models))
    check = apply_all({k:v[:256] for k,v in d.items()},models)
    replay = {k:np.max(abs(v-np.atleast_2d(pr[k])[:,:256])) for k,v in check.items()}
    dump(args.out/"replay.json",replay)
    assert max(replay.values())<1e-4,replay
    ref = arrays(args.audit/"refinement.npz")
    refinement = []
    for i,step in enumerate((1.,.5,.25)):
        d = {k:ref[k+str(i)] for k in ("lin","pc","geom","y")}
        pred = apply_all(d,{k:v for k,v in models.items() if k!="mixture"})
        for k,v in pred.items():
            refinement.append(dict(step_ms=step,method=k,rmse=np.mean((v-d["y"])**2)**.5))
    table(args.out/"refinement.csv",refinement)
    table(args.out/"summary.csv",stats)
    table(args.out/"seeds.csv",byseed)
    table(args.out/"paired.csv",paired)

