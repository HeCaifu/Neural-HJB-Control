"""Exploratory two-neuron model and new, disjoint R0F replication after training."""
import argparse
import hashlib
import sys
import time
from pathlib import Path
from beam_filter_net import (Regressor, dump, table, SEEDS, REFERENCE, metadata, torch, nn, np,
                             commands, dataset, m4_features, joblib, VAL, CAL, N)
from beam_filter_features import extract, simulate, prepare, SCORE
from beam_filter_dynamic import evaluate
from beam_filter_score import read, BS, REPS

FRESH = 27119


class Pair(nn.Module):
    """Use a hard group estimate and two bounded within-group corrections."""
    def __init__(self,mean,transform,weights):
        super().__init__()
        self.register_buffer("mean",mean)
        self.register_buffer("transform",transform)
        self.register_buffer("weights",weights)
        self.head = nn.Linear(3,2,dtype=torch.float64)

    def forward(self,c):
        ab = (c[:,2]>=0).double()
        signs = torch.stack((ab,1-ab),dim=1)
        detail = torch.tanh(self.head((c-self.mean) @ self.transform))*signs
        delta = torch.cat([detail,2*ab[:,None]-1],1)-c
        return delta @ self.weights


def fit(c,y,weights,out,seed):
    torch.manual_seed(seed)
    x = torch.tensor(c,dtype=torch.float64)
    target = torch.tensor(y,dtype=torch.float64)
    mean = x[:N].mean(0)
    transform = torch.linalg.inv(torch.linalg.cholesky(torch.cov(x[:N].T))).T
    model = Pair(mean,transform,torch.from_numpy(weights))
    opt = torch.optim.LBFGS(model.parameters(),max_iter=40,line_search_fn="strong_wolfe")
    history = []
    def closure():
        opt.zero_grad()
        loss = (model(x[:N])-target[:N]).square().mean()
        loss.backward()
        history.append(float(loss.detach()))
        return loss
    tic = time.perf_counter()
    opt.step(closure)
    secs = time.perf_counter()-tic
    model.eval()
    with torch.inference_mode():
        val = float((model(x[N:VAL])-target[N:VAL]).square().mean())
    name = "Pair_2_"+str(seed)
    torch.save(model.state_dict(),out/(name+".pt"))
    return model,dict(name=name,seed=seed,params=8,validation_score=val,fit_seconds=secs,
                      calls=len(history),loss_history=history)


def prepare_nets(src,device):
    nets = {}
    for m in ("M3","MLP","M3scalar","M2"):
        for seed in SEEDS:
            key = f"{m}_32_{seed}"
            state = torch.load(src/"models"/(key+".pt"),map_location="cpu",weights_only=True)
            model = Regressor(state["scale"].numel()+(0 if m=="MLP" else 3),32,m=="MLP")
            model.load_state_dict(state["state"])
            nets[key] = (model.eval().to(device),state["mean"].to(device),
                         state["scale"].to(device),state["base_mean"])
    return nets


@torch.inference_mode()
def predict(x,nets,pair,other,device):
    s = SCORE
    lin = x[:,s,8].astype(float)
    z = torch.tensor(x[:,:s+1,4:],device=device)
    cmd = torch.tensor(commands("R",0)[:s+1],device=device)
    preds = {}
    for key,(net,mean,scale,base_mean) in nets.items():
        if not key.startswith("MLP"):
            if key.startswith("M2"):
                raw = torch.tensor(x[:,:s+1,:4],device=device)
            else:
                raw = z[:,:,:5] if key.startswith("M3scalar") else z
            feat = (raw-mean[:s+1])/scale
            seq = torch.cat((feat,cmd.expand(len(x),-1,-1)),2)
            d = net(seq)[:,-1]
        else:
            d = net((z[:,s,-3:]-mean[s])/scale)
        preds[key] = (lin if base_mean is None else float(base_mean[s]))+d.cpu().double().numpy()
    c = x[:,s,-3:].astype(float)
    for key,net in pair.items():
        preds[key] = lin+net(torch.tensor(c)).numpy()
    for key,model in other.items():
        inp = c if key=="poly" else m4_features(x,s,4)
        preds[key] = lin+model.predict(inp)
    return preds


def metrics(preds,out):
    """Paired stratified bootstrap, fixed integrated risks. Means of seed losses."""
    truth = preds["truth"]
    assert len(truth)%4==0
    ref = next(r for r in read(REFERENCE/"check"/"integral.csv") if r["kind"]+r["view"]=="R0F")
    i0,i1 = float(ref["bayes_mse"]),float(ref["lmmse"])
    gap = i1-i0
    keys = ["M0","M1","M2","M3scalar","M3","MLP","M4","poly","Pair"]
    err,distance = [],[]
    for key in keys:
        p = np.stack([v for k,v in preds.items() if k.split("_")[0]==key])
        err.append(np.mean((p-truth)**2,axis=0))
        distance.append(np.mean((p-preds["M0"])**2,axis=0))
    a = np.stack(err+distance,axis=1)
    rng = np.random.default_rng(BS)
    n = len(truth)//4
    samples = []
    for j in range(0,REPS,100):
        w = np.empty((100,len(truth)))
        for k in range(4):
            for row in w:
                row[k::4] = np.bincount(rng.integers(0,n,n),minlength=n)
        samples.append(w @ a/len(truth))
    raw,extra = np.split(np.concatenate(samples),2,axis=1)
    rows = []
    for j,key in enumerate(keys):
        mse = err[j].mean()
        ratio = 100*(1-raw[:,j]/raw[:,1])
        boot = 100*(1-extra[:,j]/gap) if j!=1 else np.zeros(REPS)
        cap = 100*(1-distance[j].mean()/gap) if j!=1 else 0.
        rows.append(dict(method=key,n=len(truth),mse=mse,rmse=np.sqrt(mse),
               decrease_pct=100*(1-mse/err[1].mean()),lo=np.quantile(ratio,.025),hi=np.quantile(ratio,.975),
               extra=distance[j].mean(),capture_pct=cap,capture_lo=np.quantile(boot,.025),
               capture_hi=np.quantile(boot,.975),projected_pct=gap/i1*cap,
               raw_vs_pair=mse-err[-1].mean(),diff_lo=np.quantile(raw[:,j]-raw[:,-1],.025),
               diff_hi=np.quantile(raw[:,j]-raw[:,-1],.975),
               excess_vs_pair=(distance[j]-distance[-1]).mean(),
               excess_diff_lo=np.quantile(extra[:,j]-extra[:,-1],.025),
               excess_diff_hi=np.quantile(extra[:,j]-extra[:,-1],.975)))
    table(out/"replication.csv",rows)


def main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    args = parser.parse_args(argv)
    args.batch,args.views = N,["R0F"]
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    src = args.source/"R0F"
    out = args.out
    out.mkdir(exist_ok=False,parents=True)
    models = out/"models"
    models.mkdir()
    cfg = metadata(args)
    cfg.update(fresh_seed=FRESH,fresh_n=16384,bootstrap_seed=BS,repetitions=REPS,
               max_epochs=None,patience=None,grad_clip=None,optim="CPU float64 L-BFGS, max_iter 40",
               train_batch=N,replication_batch=256)
    for file in [Path(__file__),Path(__file__).with_name("beam_filter_score.py"),args.source/"manifest.json"]:
        cfg["sha256"][file.name] = hashlib.sha256(file.read_bytes()).hexdigest()
    dump(out/"manifest.json",cfg)
    tic = time.perf_counter()
    X,Y,plan,b,audit = dataset("R","0F",REFERENCE)
    means = b.templates("R",8)
    trans = prepare(b,"0F",*means)
    offsets = trans[2][SCORE][4]
    A,B,C,D = offsets
    w = np.array([(A-B)/2,(C-D)/2,(A+B-C-D)/4])
    c = X[:,SCORE,-3:].astype(float)
    lin = X[:,SCORE,8].astype(float)
    y = Y[:,SCORE].astype(float)
    audit["offsets"] = offsets
    audit["wrong_group_test"] = int(np.sum((c[CAL:,2]>0)!=(np.arange(4096)%4<2)))
    rows,pair = [],{}
    scores = dict(truth=y[VAL:],linear=lin[VAL:])
    for seed in SEEDS:
        net,r = fit(c,y-lin,w,models,seed)
        key = r["name"]
        pair[key] = net
        rows.append(r)
        with torch.inference_mode():
            scores[key] = net(torch.tensor(c[VAL:])).numpy()+lin[VAL:]
    np.savez_compressed(out/"predictions.npz",**scores)
    table(out/"training.csv",rows)
    print("Pair fits",[(r["seed"],r["validation_score"]) for r in rows],flush=True)
    val = {r["name"]:float(r["validation_score"]) for r in read(src/"training.csv")}
    best = {"M4":min(("ridge","boost"),key=val.get),
            "poly":min((key for key in val if key.startswith("poly")),key=val.get)}
    audit["selected"] = best
    other = {k:joblib.load(src/"models"/(v+".joblib")) for k,v in best.items()}
    nets = prepare_nets(src,args.device)
    check = predict(X[CAL:CAL+256],nets,pair,other,args.device)
    with np.load(src/"predictions.npz") as saved:
        verify = {k:np.max(abs(v-(scores[k] if k in scores else saved[best.get(k,k)])[512:768]))
                  for k,v in check.items()}
    audit["reload_errors"] = verify
    assert max(verify.values())<2e-5,verify
    del X,Y
    prefix = (plan[0],plan[1],plan[2][:SCORE+1])
    blocks = []
    wrong = 0
    for first in range(0,cfg["fresh_n"],256):
        labels = np.arange(256)%4
        obs,z = simulate(b,means,"R",FRESH,labels,first//4)
        x = extract(b,prefix,obs)
        wrong += np.sum((x[:,SCORE,-1]>0)!=(labels<2))
        result = predict(x,nets,pair,other,args.device)
        ref = evaluate(b,trans,obs[:SCORE+1],z[:SCORE+1])
        result.update(truth=z[SCORE],M0=ref["bayes"],M1=ref["linear"])
        blocks.append(result)
    audit["wrong_group_fresh"] = int(wrong)
    preds = {k:np.concatenate([u[k] for u in blocks]) for k in blocks[0]}
    np.savez_compressed(out/"fresh.npz",**preds)
    metrics(preds,out)
    audit["seconds"] = time.perf_counter()-tic
    dump(out/"audit.json",audit)
    dump(out/"done.json",dict(seconds=audit["seconds"]))
    print("Independent replication complete",flush=True)

