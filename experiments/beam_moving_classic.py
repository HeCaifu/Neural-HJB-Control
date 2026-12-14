"""Prior-based linear regression, trajectory importance sampling and Gaussian-sum conditioning."""
from beam_moving import arrays
from beam_moving_model import Moving,simulate,SPLITS,HIST_SIGN,observables
from beam_filter import dump,table
from time import perf_counter
import numpy as np
from scipy.special import softmax

TIMING = 512
CLUSTERS = (8,32,128,512)
DIMS = {"one":[12],"three":[12,11,10],"six":[12,11,10,9,8,7],"spaced":[12,10,8,5,0]}


def component_ids(h,n):
    from sklearn.cluster import MiniBatchKMeans
    # Partition the model prior by true hidden states. Group is unknown at inference.
    z = h[:,:-1].reshape(len(h),-1,5)
    ix = z[:,[-1,-3],:4]
    u = ix[:,:,1:]/np.maximum(ix[:,:,:1],.1)
    features = np.column_stack((u[:,0],.35*(u[:,1]-u[:,0]),z[:,-1,0]))
    features = (features-features.mean(0))/features.std(0)
    features[:,3:6] *= .45
    features[:,-1] *= .25
    return MiniBatchKMeans(n_clusters=n,n_init=2,batch_size=4096,random_state=27320+n,
                   max_iter=70,reassignment_ratio=.001).fit_predict(features)


def make_mixture(x,y,noise,ids,strength):
    # Analytically add measurement noise to each latent conditional prior covariance.
    d = x.shape[1]
    mu = x.mean(0)
    sd = x.std(0).clip(1e-7)
    obs = (x-mu)/sd
    D = np.r_[sd,1.]
    cov_noise = noise/np.outer(D,D)
    z = np.column_stack((obs,y))
    ind = np.argsort(ids)
    groups = np.split(ind,np.flatnonzero(np.diff(ids[ind]))+1)
    info = []
    for part in groups:
        if len(part)==0:
            continue
        group = z[part]
        centre = group.mean(0)
        cov = (group-centre).T @ (group-centre)/len(group)+cov_noise
        cov[:d,:d] += np.eye(d)*strength
        prec = np.linalg.inv(cov[:d,:d])
        gain = prec @ cov[:d,-1]
        m = centre[:d]
        intercept = centre[-1]-m @ gain
        const = np.log(len(part))-.5*(np.linalg.slogdet(cov[:d,:d])[1]+m @ prec @ m)
        info.append((prec,prec @ m,const,gain,intercept))
    p,v,c,g,j = (np.stack(col) for col in zip(*info))
    i1,i2 = np.triu_indices(d)
    return dict(mu=mu,sd=sd,quad=(-p[:,i1,i2]*np.where(i1==i2,.5,1.)).T.copy(),
                v=v.T.copy(),c=c,g=g.T.copy(),j=j,i1=i1,i2=i2)


def predict(z,model,detail=False):
    x = (z-model["mu"])/model["sd"]
    xx = x[:,model["i1"]]*x[:,model["i2"]]
    score = xx @ model["quad"]+x @ model["v"]+model["c"]
    prob = softmax(score,axis=1)
    est = np.sum(prob*(x @ model["g"]+model["j"]),axis=1)
    return (est,1/(prob*prob).sum(1)) if detail else est


def mix(args,m,fit,w,h):
    centre = fit["outmean"]
    w = w-fit["mean"]
    projection = w @ fit["B"]+centre
    sl = h[:,-1]-projection[:,-1]
    hs = np.r_[HIST_SIGN,1.]
    latent = np.vstack([h,h*hs])
    proj = np.vstack([projection,projection*hs])
    target = np.tile(sl,2)
    valid,test,fresh = [arrays(args.data/(k+".npz")) for k in ("valid","test","fresh")]
    costs = []
    best = np.inf
    start = perf_counter()
    for nc in CLUSTERS:
        ids = component_ids(latent,nc)
        for name,it in DIMS.items():
            ix = np.concatenate([np.arange(5*j,5*j+5) for j in it])
            X = proj[:,ix]
            z = valid["mom"].reshape(len(valid["lin"]),-1)[:,ix]
            T = np.column_stack((fit["B"][:,ix],-fit["B"][:,-1]))
            noise = T.T @ T
            noise[-1,-1] += m.var
            for reg in (1e-7,.0003,.003):
                params = make_mixture(X,target,noise,ids,reg)
                r = predict(z,params)
                mse = np.mean((r+valid["lin"]-valid["y"])**2)
                rec = dict(components=nc,view=name,ridge=reg,valid=mse)
                costs.append(rec)
                if mse<best:
                    best,selected,opt,keep = mse,rec.copy(),params,ix
        print("mixture",nc,selected,flush=True)
        table(args.out/"mixture_selection.csv",costs)
    selected["seconds"] = perf_counter()-start
    np.savez_compressed(args.out/"model.npz",**opt,ix=keep)
    for key,d in [("test",test),("fresh",fresh)]:
        z = d["mom"].reshape(len(d["lin"]),-1)[:,keep]
        delta,ess = predict(z,opt,True)
        np.savez_compressed(args.out/(key+".npz"),mixture=d["lin"]+delta,ess=ess)
        selected[key+"_median_effective_groups"] = float(np.median(ess))
    dump(args.out/"selected.json",selected)


def particles(args,fit,w,h):
    # Exactly replay first 512 test histories using the independent full trajectory prior.
    d = arrays(args.data/"signals.npz")
    obs = d["w"]+np.random.default_rng(SPLITS["test"][0]+10000).normal(size=d["w"].shape)
    test = arrays(args.data/"test.npz")
    view = observables(obs,fit)
    assert np.max(abs(view["lin"]-test["lin"][:TIMING]))<1e-8
    prior = w-fit["mean"]
    Y = obs-fit["mean"]
    logw = Y @ prior.T-.5*(prior**2).sum(1)
    out = {}
    summary = []
    for n in (4096,16384,32768):
        p = softmax(logw[:,:n],axis=1)
        ess = 1/(p*p).sum(1)
        pred = p @ h[:n,-1]
        out[f"pred_{n}"] = pred
        out[f"ess_{n}"] = ess
        summary.append(dict(branches=n,n=TIMING,ess_p50=np.median(ess),ess_max=np.max(ess),
                            rmse=np.mean((pred-test["y"][:TIMING])**2)**.5))
    np.savez_compressed(args.out/"particles.npz",**out)
    table(args.out/"particles.csv",summary)


def run(args):
    m = Moving()
    fit = arrays(args.data/"calibration.npz")
    if args.stage=="ensemble":
        from beam_moving_ensemble import run_ensemble
        return run_ensemble(args,m,fit)
    w,h = simulate(m,*reversed(SPLITS["prior"]))
    particles(args,fit,w,h)
    mix(args,m,fit,w,h)

