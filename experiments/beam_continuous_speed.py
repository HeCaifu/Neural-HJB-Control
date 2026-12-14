"""Single CPU path. Compile the shared causal 501-frame linear operator for a query at 500 ms."""
import time
import numpy as np
from scipy.special import expit
from scipy.stats import qmc
from beam_filter import table,dump
from beam_continuous import arrays
from beam_continuous_fit import design
from beam_continuous_is import propose,interpolator
from beam_continuous_model import K,D


def compile_map(m):
    # Backwards adjoint of fixed gains. The only online inputs are frames 0..500.
    J = np.zeros((K,4,D+1))
    B = np.zeros((16,D+1))
    B[:,-1] = m.b.C
    for j in reversed(range(K)):
        W,gain = m.steps[j]
        O = gain @ B
        O[:,:D] += W @ m.Q[j*4:j*4+4]
        J[j] = O
        B = m.b.F.T @ (B-m.b.H[:4].T @ O)
    return J.reshape(K*4,-1)


def poly_predictor(path):
    pars = arrays(path)
    e = pars["exps"]
    ind = e+np.arange(e.shape[1])*(e.max()+1)
    factors = [(np.sqrt(k-1),np.sqrt(k)) for k in range(2,e.max()+1)]
    def run(x):
        rows = [np.ones_like(x),x]
        for a,b in factors:
            rows.append((x*rows[-1]-a*rows[-2])/b)
        flat = np.stack(rows,2).reshape(len(x),-1)
        return np.prod(flat[:,ind],axis=2) @ pars["coef"]+pars["offset"]
    return run


def nn_predictor(path):
    import torch
    st = torch.load(path,weights_only=True,map_location="cpu")
    weights = [(st["state"][f"{i}.weight"].numpy().T.astype(float),
                st["state"][f"{i}.bias"].numpy().astype(float)) for i in (0,2,4,6)]
    mu,sd,sign = (st[k].numpy() for k in ("mu","sd","signs"))
    def run(x):
        a = (x-mu)/sd
        h = np.concatenate((a,a*sign),0)
        for w,b in weights[:-1]:
            h = h @ w+b
            h *= expit(h)
        v = h @ weights[-1][0]+weights[-1][1]
        return .5*(v[:len(x),0]+v[len(x):,0])
    return run


def sampler(m):
    grid = interpolator(m)
    inv = np.linalg.inv(m.R[:3,:3])
    L = np.linalg.cholesky(inv @ inv.T)
    A = m.T.T @ m.R @ m.cov[:-1]
    sobol = [qmc.Sobol(5,scramble=True,seed=seed).random_base2(11) for seed in (27222,27223)]
    def run(w,x,shifts,n,rep):
        expected = m.mu+x @ A
        centre = (w[:,:3]-expected[:,3:-1] @ m.R[:3,3:].T) @ inv.T
        vals = []
        for j in range(rep):
            U = ((sobol[j][None,:n,:]+shifts[j])%1.).clip(1e-12,1-1e-12)
            nodes,p,ratio,_ = propose(centre,L,U)
            h = grid(nodes,p)
            ll = ratio-.5*np.sum((h[:,:,:-1] @ m.R.T-w[:,None,:])**2,axis=2)
            weights = np.exp(ll-ll.max(axis=1,keepdims=True))
            vals.append((weights*(h @ m.o)).sum(1)/weights.sum(1))
        return np.mean(vals,axis=0)
    return run


def shifts(n):
    return [np.random.default_rng(seed+1000).random((n,1,5)) for seed in (27222,27223)]


def timing(m,args,chosen):
    import torch
    torch.set_num_threads(1)
    op = compile_map(m)
    sample = sampler(m)
    n = 512
    _,y = m.raw(4096,27114)
    inputs = y[:,:n].transpose(1,0,2).copy().reshape(n,-1)
    base = m.y[:,0].reshape(-1)
    del y
    offsets = shifts(n)
    d = arrays(args.data/"test.npz")
    pred = {k:arrays(getattr(args,k)/"test.npz") for k in ["filter","poly","neural"]}
    methods = {"kf":(None,None,d["linear"])}
    for size in (4096,65536):
        for kind in ("nn","poly"):
            view = chosen[f"{kind}_{size}"]
            key = f"{kind}_{view}_{size}"
            if kind=="nn":
                key += "_11"
                fn = nn_predictor(args.neural/"models"/(key+".pt"))
            else:
                fn = poly_predictor(args.poly/"models"/(key+".npz"))
            methods[f"{kind}_{size}"] = (view,fn,pred["neural" if kind=="nn" else "poly"][key])
    methods["is128"] = (None,(128,1),None)
    methods["adaptive"] = (None,(2048,2),pred["filter"]["adaptive"])
    def once(i,view,fn):
        buf = (inputs[i:i+1]-base) @ op
        w,common = buf[:,:D],buf[:,D]+m.base
        x = (w-m.Wmean) @ m.T
        lin = m.off+x @ m.slope
        if isinstance(fn,tuple):
            return common+sample(w,x,[q[i:i+1] for q in offsets],*fn)
        if fn is None:
            return common+lin
        return common+lin+fn(design(m,x,view)[0])
    checks = (inputs-base) @ op
    delta = max(abs(checks[:,:D]-d["w"][:n]).max(),abs(checks[:,-1]+m.base-d["common"][:n]).max())
    assert delta<1e-8,delta
    for view,fn,ref in methods.values():
        for j in range(15):
            once(j,view,fn)
    rng = np.random.default_rng(27235)
    stats = {k:[] for k in methods}
    errors = {k:[] for k in methods}
    for i in range(n):
        for key in rng.permutation(list(methods)):
            view,fn,ref = methods[key]
            tic = time.perf_counter_ns()
            z = once(i,view,fn)
            stats[key].append((time.perf_counter_ns()-tic)/1000)
            if ref is not None:
                errors[key].append(abs(z[0]-d["common"][i]-ref[i]))
    rows = []
    for key,t in stats.items():
        err = max(errors[key]) if errors[key] else None
        rows.append(dict(method=key,queries=n,median_us=np.median(t),p95_us=np.quantile(t,.95),
                         mean_us=np.mean(t),max_replay_error_mm=err))
        assert err is None or err<1e-4,(key,err)
    table(args.out/"latency.csv",rows)
    print(rows,flush=True)
    fresh = arrays(args.data/"fresh.npz")
    off = shifts(len(fresh["x"]))
    pred = []
    for i in range(0,len(fresh["x"]),256):
        sl = slice(i,i+256)
        pred.append(sample(fresh["w"][sl],fresh["x"][sl],[q[sl] for q in off],128,1))
    quick = np.concatenate(pred)
    np.savez_compressed(args.out/"reduced.npz",is128=quick)
    dump(args.out/"audit.json",dict(raw_projection_max=delta,order_seed=27235,net_seed=11,
              threads=1,warmup=15,quick_rmse=float(np.mean((fresh["target"]-quick)**2)**.5)))

