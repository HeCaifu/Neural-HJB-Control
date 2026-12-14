"""Clamped beam B: static information limits and matched sensor/history comparisons."""
import os
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import linprog
from scipy.special import ndtr

LOADS = (
    ((.5, 36), (1.5, 36)),
    ((.25, 16), (1., 40), (1.75, 16)),
    ((.25, 12), (.8125, 24), (1.1875, 24), (1.75, 12)),
    ((.4375, 24), (1., 24), (1.5625, 24)),
)
LENGTH, EI, MU = 2., 150., 1.5
SEEDS = (11, 23, 47)


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False,
                               default=lambda v: v.tolist()) + "\n", encoding="utf-8")


def table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as fp:
        dest = csv.DictWriter(fp, fieldnames=rows[0].keys())
        dest.writeheader()
        dest.writerows(rows)


def equilibrium(load):
    """Vertical reactions, two hogging moments, sagging mid-moment, sag in mm."""
    a, f = np.asarray(load, dtype=float).T
    x = a / LENGTH
    l, r = 1-x, x
    left = f @ (l*l*(1+2*r))
    right = f.sum()-left
    ml, mr = LENGTH*(f @ (r*l*l)), LENGTH*(f @ (l*r*r))
    h = LENGTH/2
    d = np.maximum(h-a, 0.)
    mid = left*h-ml-f @ d
    sag = 1000/EI*(ml*h*h/2-left*h**3/6+f @ (d**3)/6)
    return np.array([left, right, ml, mr, mid, sag])


def check_static():
    cases = np.array([equilibrium(p) for p in LOADS])
    np.testing.assert_array_equal(cases[0,:4], cases[1,:4])
    np.testing.assert_array_equal(cases[2,:5], cases[3,:5])
    np.testing.assert_allclose(cases[:,5], [10,12.5,13.14453125,12.08984375], atol=1e-12)
    return cases


def bounds():
    rows = []
    for d in (.15, .25, .375, .5):
        pts = LENGTH*np.linspace(.5-d,.5+d,241)
        data = np.stack([equilibrium([(x,72)]) for x in pts])
        for s in range(2):
            H = np.column_stack((np.ones(len(data)),data[:,:4+s]))
            lp = linprog([0]*H.shape[1]+[1],
                         A_ub=np.column_stack((np.vstack((H,-H)), -np.ones(2*len(H)))),
                         b_ub=np.r_[data[:,5],-data[:,5]], bounds=(None,None), method="highs")
            assert lp.success, lp.message
            exact = (1000*72*LENGTH**3/(48*EI))*d**3*(1/8 if s else 8/27)
            assert abs(lp.fun-exact)<1e-7
            rows.append(dict(d=d,sensor=s,bound_mm=exact,lp_mm=lp.fun))
    return rows


def run_static(out):
    import torch
    from torch import nn
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cases = check_static()
    table(out/"bounds.csv",bounds())
    # Uniform prior. Enumerating support gives exactly the population test risk.
    z = cases[:,5]
    stats, fits = [], []
    for s in range(2):
        X = cases[:,:4+s]
        _, group = np.unique(X,axis=0,return_inverse=True)
        group = group.reshape(-1)
        bayes = np.array([z[group==j].mean() for j in group])
        risk = np.mean((z-bayes)**2)
        stats.append(dict(sensor=s,mean=bayes,mse=risk,rmse=np.sqrt(risk)))
        for seed in SEEDS:
            labels = np.random.default_rng([27111,seed]).integers(4,size=4096)
            for n in (16,64,256,1024,4096):
                count = np.bincount(labels[:n],minlength=4)
                w = count / n
                assert np.all(count>0)
                dev = X-w@X
                norm = np.sqrt(w @ (dev*dev))
                A = dev/np.where(norm>1e-10,norm,1)
                design = np.column_stack((np.ones(4),A))
                coef = np.linalg.lstsq(design*np.sqrt(w[:,None]),z*np.sqrt(w),rcond=None)[0]
                mean, std = w @ z, np.sqrt(w @ ((z-w @ z)**2))
                xx, yy, ww = [torch.tensor(a,dtype=torch.float64)
                              for a in (A,(z-mean)/std,w)]
                for width in (0,16,32,64):
                    start = time.perf_counter()
                    tag = f"s{s}_n{n}_w{width}_seed{seed}"
                    if width==0:
                        pred = design @ coef
                        model_info = dict(coef=coef.tolist())
                    else:
                        torch.manual_seed(seed)
                        net = nn.Sequential(nn.Linear(X.shape[1],width),nn.Tanh(),
                                            nn.Linear(width,width),nn.Tanh(),nn.Linear(width,1)).double()
                        opt = torch.optim.Adam(net.parameters(),lr=.01)
                        # The four weighted terms are the exact full-batch empirical loss.
                        for _ in range(400):
                            loss = ww @ (net(xx).flatten()-yy).square()
                            opt.zero_grad(set_to_none=True)
                            loss.backward()
                            opt.step()
                        pred = net(xx).detach().numpy().ravel()*std+mean
                        model_info = dict(state=net.state_dict())
                    elapsed = time.perf_counter()-start
                    torch.save(dict(**model_info,xmean=(w@X).tolist(),xscale=np.where(norm>1e-10,norm,1).tolist(),
                                    ymean=float(mean),yscale=float(std),count=count.tolist()),out/(tag+".pt"))
                    mse = np.mean((pred-z)**2)
                    gap = np.mean((pred-bayes)**2)
                    assert abs(mse-risk-gap)<1e-11
                    fits.append(dict(sensor=s,seed=seed,n=n,width=width,rmse=np.sqrt(mse),mse=mse,
                                     excess_mse=gap,train_mse=w @ (pred-z)**2,
                                     max_abs=np.max(abs(pred-z)),seconds=elapsed,
                                     **{f"n{c}":v for c,v in zip("ABCD",count)},
                                     **{f"pred{c}":v for c,v in zip("ABCD",pred)}))
    table(out/"fits.csv",fits)
    rows=[]
    for s in (0,1):
        for n in (16,64,256,1024,4096):
            for width in (0,16,32,64):
                v = np.array([r["mse"] for r in fits if (r["sensor"],r["n"],r["width"])==(s,n,width)])
                rows.append(dict(sensor=s,n=n,width=width,rmse=np.sqrt(v.mean()),
                                 best=np.sqrt(v.min()),worst=np.sqrt(v.max()),
                                 excess_mse=v.mean()-stats[s]["mse"]))
    table(out/"curve.csv",rows)
    ntest = 200000
    rng = np.random.default_rng(27113)
    zz = np.repeat([0,1],ntest//2)
    err = rng.normal(0,3,size=(ntest,4))
    noisy = cases[zz,4,None]+err
    noise = []
    for n in (1,4):
        miss = np.count_nonzero((noisy[:,:n].mean(1)>7.5)!=zz)
        p = ndtr(-np.sqrt(n))
        test = (miss-ntest*p)/np.sqrt(ntest*p*(1-p))
        assert abs(test)<5
        noise.append(dict(n=n,trials=ntest,errors=miss,rate=miss/ntest,exact=p,zscore=test))
    dump(out/"static.json",dict(cases=cases,bayes=stats,noisy=noise,noise_sd=3,
                                init=SEEDS,sampling_seed=27111,noise_seed=27113,epochs=400,lr=.01))
    print(stats,noise,flush=True)


def main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage",choices=("static","pilot","confirm","audit","plots"),required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--source",type=Path,help="Parent containing static, confirm and check (plots only)")
    args=parser.parse_args(argv)
    if args.stage=="plots" and args.source is None:
        parser.error("--stage plots requires --source")
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    root=Path(__file__).resolve().parent
    files=[root/"compare.py",*sorted(root.glob("beam_filter*.py"))]
    meta=dict(argv=[sys.executable,*sys.argv],stage=args.stage,processor=platform.processor(),
              platform=platform.platform(),python=sys.version,numpy=np.__version__,
              scipy=scipy.__version__,threads=1,device="cpu",loads=LOADS,L=LENGTH,EI=EI,mu=MU,
              sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
              head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=root,text=True).strip())
    start=time.perf_counter()
    dump(out/"manifest.json",meta)
    if args.stage=="static":
        import torch
        meta["torch"]=torch.__version__
        run_static(out)
    elif args.stage=="audit":
        from beam_filter_audit import audit
        audit(out)
    elif args.stage=="plots":
        import matplotlib
        from beam_filter_plot import render
        meta["matplotlib"]=matplotlib.__version__
        render(args.source,out)
    else:
        from beam_filter_dynamic import run
        run(out,args.stage=="pilot")
    meta["elapsed_seconds"]=time.perf_counter()-start
    dump(out/"manifest.json",meta)
    print("completed",args.stage,meta["elapsed_seconds"],flush=True)

