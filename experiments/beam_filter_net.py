"""E2, executable with compare.py --beam-filter-net. Train with trajectories only."""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key] = "1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")

import argparse
import copy
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

from beam_filter import dump, table, SEEDS
from beam_filter_features import (dataset, commands, m4_features, N, VAL, CAL, TEST, SPLITS,
                                  SCORE, START, LAST)
import numpy as np
import scipy
import sklearn
import torch
from torch import nn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import make_pipeline
import joblib

REFERENCE = Path("results/windows_ryzen7h260_cpu/20261213_beam_filter_v1")
BATCH = 128


class Regressor(nn.Module):
    def __init__(self,d,width,mlp):
        super().__init__()
        self.mlp = mlp
        if mlp:
            self.net = nn.Sequential(nn.Linear(d,width),nn.Tanh(),nn.Linear(width,width),
                                     nn.Tanh(),nn.Linear(width,1))
        else:
            self.net = nn.GRU(d,width,batch_first=True)
            self.head = nn.Linear(width,1)

    def forward(self,x):
        if self.mlp:
            return self.net(x).squeeze(-1)
        return self.head(self.net(x)[0]).squeeze(-1)


def features(X,kind,start,m,method,dev):
    selected = {"M2":slice(0,m),"M3":slice(m,None),"M3scalar":slice(m,2*m+1),
                "MLP":slice(-3,None)}[method]
    raw = torch.as_tensor(X[:,:,selected],device=dev).contiguous()
    mean = raw[:N].mean(0)
    raw -= mean
    scale = raw[:N].square().mean((0,1)).sqrt().clamp_min(.02)
    raw /= scale
    if method!="MLP":
        cmd = torch.tensor(commands(kind,start),device=dev)
        raw = torch.cat((raw,cmd.expand(len(X),-1,-1)),dim=2)
    return raw,mean.cpu(),scale.cpu()


def neural(method,width,seed,inputs,target,base,start,folder,batch):
    x,mu,scale = inputs
    mlp = method=="MLP"
    s,a = SCORE-start,START-start
    name = f"{method}_{width}_{seed}"
    dev = x.device
    torch.manual_seed(seed)
    if dev.type=="cuda":
        torch.cuda.reset_peak_memory_stats()
    net = Regressor(x.shape[-1],width,mlp).to(dev)
    lr = .003 if mlp else .001
    opt = torch.optim.Adam(net.parameters(),lr=lr)
    logs = []
    best = float("inf")
    tic = time.perf_counter()
    y = target-base
    # MLP is an extra, score-only regression. GRUs use every frame.
    xx,yy = (x[:,s],y[:,s]) if mlp else (x,y)
    def loss(pred,label):
        e = (pred-label).square()
        return e.mean() if mlp else .5*(e[:,s].mean()+e[:,a:].mean())
    for epoch in range(1,41):
        net.train()
        running = torch.zeros((),device=dev)
        for idx in torch.randperm(N,device=dev).split(batch):
            opt.zero_grad(set_to_none=True)
            objective = loss(net(xx.index_select(0,idx)),yy.index_select(0,idx))
            objective.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            running += objective.detach()*len(idx)
        net.eval()
        with torch.no_grad():
            p = torch.cat([net(v) for v in xx[N:VAL].split(batch)])
            valid = float(loss(p,yy[N:VAL]))
            mid = valid if mlp else float((p[:,s]-yy[N:VAL,s]).square().mean())
        logs.append(dict(epoch=epoch,train=float(running)/N,validation=valid,score_mse=mid))
        if valid<best:
            best,at,keep = valid,epoch,copy.deepcopy(net.state_dict())
        elif epoch-at>=5:
            break
    elapsed = time.perf_counter()-tic
    peak = torch.cuda.max_memory_allocated() if dev.type=="cuda" else 0
    net.load_state_dict(keep)
    net.eval()
    state = {k:v.cpu() for k,v in keep.items()}
    torch.save(dict(state=state,mean=mu,scale=scale,method=method,width=width,
                    base_mean=base[0].cpu() if method=="M2" else None),
               folder/(name+".pt"))
    table(folder/(name+".csv"),logs)
    with torch.inference_mode():
        pred = torch.cat([net(v) for v in xx[VAL:].split(batch)])
        score = (pred if mlp else pred[:,s])+base[VAL:,s]
        if not mlp:
            short = net(x[VAL:VAL+batch,:s+1])[:,-1]
            delta = float((short-pred[:batch,s]).abs().max())
            assert delta<1e-4, delta
            avg = float((pred[CAL-VAL:,a:]-yy[CAL:,a:]).square().mean())
        else:
            avg,delta = None,0.
    record = dict(name=name,method=method,width=width,seed=seed,epoch=at,epochs=epoch,
                  params=sum(v.numel() for v in net.parameters()),lr=lr,batch=batch,
                  validation=best,validation_score=logs[at-1]["score_mse"],seconds=elapsed,
                  peak_gpu_bytes=peak,prefix_max=delta,test_time_mse=avg)
    return record,score.cpu().double().numpy()


def regressions(X,Y,s,m,folder):
    A = m4_features(X,s,m)
    B = X[:,s,-3:].astype(np.float64)
    base = X[:,s,2*m].astype(np.float64)
    y = Y[:,s]-base
    models = [("ridge",A,make_pipeline(StandardScaler(),Ridge(alpha=100.))),
              ("boost",A,HistGradientBoostingRegressor(max_iter=80,learning_rate=.07,
                        l2_regularization=2.,max_leaf_nodes=9,min_samples_leaf=48,
                        early_stopping=False,random_state=11))]
    models += [(f"poly{d}",B,make_pipeline(PolynomialFeatures(d,include_bias=False),
                StandardScaler(),Ridge(alpha=10.))) for d in (2,3,4,5)]
    for method,x,model in models:
        tic = time.perf_counter()
        model.fit(x[:N],y[:N])
        valid = float(np.mean((model.predict(x[N:VAL])-y[N:VAL])**2))
        elapsed = time.perf_counter()-tic
        joblib.dump(model,folder/(method+".joblib"))
        pred = base[VAL:]+model.predict(x[VAL:])
        yield dict(name=method,method=method,width=None,seed=None,epoch=None,epochs=None,
                   params=None,lr=None,batch=None,validation=valid,validation_score=valid,
                   seconds=elapsed,peak_gpu_bytes=None,prefix_max=None,test_time_mse=None),pred


def run(kind,view,root,device,batch):
    out = root/(kind+view)
    out.mkdir()
    folder = out/"models"
    folder.mkdir()
    tic = time.perf_counter()
    print("Preparing",kind,view,flush=True)
    X,Y,plan,b,audit = dataset(kind,view,REFERENCE)
    start,H,_ = plan
    m,s = len(H),SCORE-start
    audit["data_seconds"] = time.perf_counter()-tic
    dump(out/"audit.json",audit)
    print(audit,flush=True)
    rows = []
    preds = {"truth":Y[VAL:,s],"linear":X[VAL:,s,2*m]}
    def save(row,p):
        assert np.isfinite(p).all()
        rows.append(row)
        preds[row["name"]] = p
        print(kind+view,row["name"],row["epoch"],round(row["validation_score"],6),
              round(row["seconds"],2),flush=True)
        table(out/"training.csv",rows)
        np.savez_compressed(out/"predictions.npz",**preds)

    for row,p in regressions(X,Y,s,m,folder):
        save(row,p)
    target = torch.tensor(Y,device=device)
    linear = torch.tensor(X[:,:,2*m],device=device)
    for method in ["MLP","M3","M2"]+(["M3scalar"] if kind+view=="R0F" else []):
        base = target[:N].mean(0).expand_as(target) if method=="M2" else linear
        inputs = features(X,kind,start,m,method,device)
        widths = [32,16,64] if kind+view in ("R0F","R1F") and method in ("M2","M3") else [32]
        for width in widths:
            for seed in SEEDS:
                save(*neural(method,width,seed,inputs,target,base,start,folder,batch))
        del inputs
    dump(out/"done.json",dict(seconds=time.perf_counter()-tic,models=len(rows)))


def metadata(args):
    files = [Path(__file__).with_name(n+".py") for n in
             ["compare","beam_filter","beam_filter_dynamic","beam_filter_features","beam_filter_net"]]
    files += [REFERENCE/"check"/"integral.csv",*(REFERENCE/"confirm"/(k+"_paths.npz") for k in "RP")]
    return dict(command=subprocess.list2cmdline([sys.executable,"-B",*sys.argv]),
                platform=platform.platform(),python=sys.version,numpy=np.__version__,
                scipy=scipy.__version__,torch=str(torch.__version__),sklearn=sklearn.__version__,
                cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),joblib=joblib.__version__,
                device=args.device,gpu=torch.cuda.get_device_name() if args.device=="cuda" else None,
                seeds=SEEDS,splits=SPLITS,validation=512,calibration=512,views=args.views,
                batch=args.batch,max_epochs=40,patience=5,grad_clip=1,
                sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files})


def main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    parser.add_argument("--batch",type=int,default=BATCH)
    parser.add_argument("--views",nargs="+",default=["R0F","R0L","R1F","R1L","P0F","P1F"],
                        choices=[k+s+h for k in "RP" for s in "01" for h in "FL"])
    args = parser.parse_args(argv)
    args.out.mkdir(exist_ok=False,parents=True)
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    dump(args.out/"manifest.json",metadata(args))
    for cfg in args.views:
        run(cfg[0],cfg[1:],args.out,torch.device(args.device),args.batch)

