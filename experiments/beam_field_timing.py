"""End-to-end CPU single-query costs for frozen anchor maps and single heads."""
from time import perf_counter_ns
import numpy as np
from beam_field import load,table,dump,ANCHOR,TIMES,NG,MID,SEEDS
from beam_field_audit import compiled
from beam_field_model import Field,projection,geometry
from beam_field_classic import gm
from beam_field_fit import infer_poly,infer_nn,CONFIGS
from beam_field_score import selection


def timing(args):
    J,b = compiled(Field(),projection(args.data))
    # Fold the shared Kalman readout into the field output, without changing the predictions.
    op = np.column_stack((J[:,:65],J[:,65:65+NG]+J[:,65+NG:]))
    bias = b[:65+NG]
    r = load(args.confirm/"confirm_replay.npz")
    x = r["obs"][:,:TIMES[ANCHOR]+1].reshape(len(r["obs"]),-1).copy()
    d = load(args.confirm/"confirm.npz",["lin","geom","mom"])
    model = load(args.mixture/f"gm_{ANCHOR}.npz")
    for key in ("bias","gain"):
        model[key] = model[key][:,1:-1].copy()
    methods = {}
    test = slice(0,32)
    lin = d["lin"][test,ANCHOR,1:-1]+r["common"][test,ANCHOR,1:-1]
    def make(name,depth,head):
        idx = np.arange(65-5*depth,65+NG-1)
        idx = idx[idx!=65]
        P = np.ascontiguousarray(op[:,idx])
        q = bias[idx]
        def apply(inp):
            y = inp @ P+q
            if name=="linear":
                return y
            if name=="gm":
                return y[:,5:]+gm(y[:,:5],model)
            g = geometry(y[:,:5*depth].reshape(-1,depth,5))
            if depth<13:
                # The frozen API takes 13 slots and slices off unused elements.
                padded = np.zeros((len(g),13,6))
                padded[:,-depth:] = g
                g = padded
            return y[:,5*depth:]+head(g)
        expected = lin.copy()
        if name=="gm":
            expected += gm(d["mom"][test,ANCHOR],model)
        elif name!="linear":
            expected += head(d["geom"][test,ANCHOR])
        np.testing.assert_allclose(expected,np.vstack([apply(row[None]) for row in x[test]]),atol=1e-8,rtol=0.)
        methods[name] = apply
    make("linear",0,None)
    make("gm",1,None)
    for method in ("poly","nn"):
        src = getattr(args,method)
        choice = selection(src)["field"]
        for win in ("recent","long"):
            num = choice[win]
            k = CONFIGS[method][num][0]
            f = infer_poly(src/"models","field",num) if method=="poly" else infer_nn(src/"models","field",num,SEEDS[0])
            make(("poly" if method=="poly" else "gru")+"_"+win,k,f)
    seed = 27436
    rng = np.random.default_rng(seed)
    rows = []
    labels = list(methods)
    for i in range(-20,len(x)):
        r = x[i:i+1] if i>=0 else x[0:1]
        for j in rng.permutation(len(labels)):
            k = labels[j]
            fun = methods[k]
            t = perf_counter_ns()
            pred = fun(r)
            dt = perf_counter_ns()-t
            assert np.isfinite(pred).all()
            if i>=0:
                rows.append(dict(path=i,method=k,us=dt/1000))
    table(args.out/"raw.csv",rows)
    stats = []
    for name in methods:
        u = [r["us"] for r in rows if r["method"]==name]
        stats.append(dict(method=name,n=len(u),median_us=np.median(u),p95_us=np.quantile(u,.95)))
    table(args.out/"latency.csv",stats)
    dump(args.out/"settings.json",dict(warmup=20,order_seed=seed,neural_seed=SEEDS[0],threads=1,raw_check=32))
    print(stats)

