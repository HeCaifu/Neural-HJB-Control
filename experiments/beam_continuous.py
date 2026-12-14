"""Compare.py entry for the continuous-load reconstruction study."""
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key] = "1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import argparse
import hashlib
import platform
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import scipy
from beam_filter import SEEDS, dump, table
from beam_continuous_model import Model, TRAIN, VALID, TEST, FRESH

OLD = Path("results/windows_rtx5060laptop_cuda128/20261213_beam_filter_nn_batch32_v1/R0F")
PAIR = OLD.parent.parent/"20261213_beam_filter_pair_all_v3"
SIZES = [4096,65536]


def frozen(model,obs,common,out,device):
    from beam_filter_features import schedule,extract
    from beam_filter_dynamic import prepare,evaluate, SCORE
    from beam_filter_pair import Pair,prepare_nets,predict,torch,joblib
    torch.set_num_threads(1)
    nets = prepare_nets(OLD,device)
    pairs = {}
    for seed in SEEDS:
        name = f"Pair_2_{seed}"
        s = torch.load(PAIR/"models"/(name+".pt"),map_location="cpu",weights_only=True)
        m = Pair(s["mean"],s["transform"],s["weights"])
        m.load_state_dict(s)
        pairs[name] = m.eval()
    other = {a:joblib.load(OLD/"models"/(b+".joblib")) for a,b in (("poly","poly5"),("boost","boost"))}
    b = model.b
    means = b.templates("R",8)
    plan = schedule(b,means,"0F")
    sub = (plan[0],plan[1],plan[2][:SCORE+1])
    trans = prepare(b,"0F",*means)
    chunks = []
    for first in range(0,len(common),256):
        y = obs[:,first:first+256]
        x = extract(b,sub,y)
        pp = predict(x,nets,pairs,other,device)
        ref = evaluate(b,trans,y,np.zeros(y.shape[:2]))
        pp["nominal"] = ref["bayes"]
        pp["linear4"] = ref["linear"]
        chunks.append(pp)
    preds = {k:np.concatenate([v[k] for v in chunks])-common for k in chunks[0]}
    assert all(np.isfinite(v).all() for v in preds.values())
    np.savez_compressed(out/"frozen.npz",**preds)
    sources = [OLD/"models"/f"{key}.pt" for key in nets]
    sources += [PAIR/"models"/f"{key}.pt" for key in pairs]
    sources += [OLD/"models"/(key+".joblib") for key in ("boost","poly5")]
    dump(out/"frozen_sources.json",{str(p):digest(p) for p in sources})


def generate(model,args):
    model.check_normal()
    test,obs = model.raw(4096,TEST)
    print("Checked 4096 raw histories",flush=True)
    a = model.compact(2**18,27201)
    model.audit["compact_linear_mse_check"] = np.mean(a["residual"]**2)
    model.audit["raw_whitened_covariance_max_error"] = float(np.max(abs(np.cov(test["x"].T)-np.eye(11))))
    model.audit["raw_linear_mse_check"] = np.mean(test["residual"]**2)
    assert abs(model.audit["compact_linear_mse_check"]/model.kfrisk-1)<.025
    for key,n,seed in [("train",65536,TRAIN),("valid",4096,VALID),("fresh",16384,FRESH)]:
        np.savez_compressed(args.out/(key+".npz"),**model.compact(n,seed))
    np.savez_compressed(args.out/"test.npz",**test)
    dump(args.out/"audit.json",model.audit)
    frozen(model,obs,test["common"],args.out,args.device)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def arrays(path):
    with np.load(path) as f:
        return dict(f)


def main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage",choices=["data","neural","poly","filter","score","pilot","cost"],required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--data",type=Path)
    parser.add_argument("--neural",type=Path)
    parser.add_argument("--poly",type=Path)
    parser.add_argument("--filter",type=Path)
    parser.add_argument("--device",default="cpu",choices=["cpu","cuda"])
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True,exist_ok=False)
    start = time.perf_counter()
    files = [Path(__file__).with_name(k+".py") for k in ("compare","beam_filter","beam_filter_dynamic",
             "beam_filter_features","beam_filter_net","beam_filter_pair")]
    files += list(Path(__file__).parent.glob("beam_continuous*.py"))
    meta = dict(command=subprocess.list2cmdline([sys.executable,"-B",*sys.argv]),
            platform=platform.platform(),cpu=platform.processor(),python=sys.version,
            numpy=np.__version__,scipy=scipy.__version__,device=args.device,
            seeds=dict(train=TRAIN,valid=VALID,test=TEST,fresh=FRESH,init=SEEDS,
                       audit=[27200,27201],bank=27221,importance=[27222,27223],bootstrap=27231),
            train_sizes=SIZES,sha256={p.name:digest(p) for p in files})
    from importlib.metadata import version
    for item in ("torch","scikit-learn","joblib","matplotlib"):
        meta[item] = version(item)
    if args.device=="cuda":
        import torch
        torch.set_num_threads(1)
        meta.update(cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),cudnn=torch.backends.cudnn.version())
    for key in ("data","poly","filter","neural"):
        src = getattr(args,key)
        if src is not None:
            meta[key] = {p.name:digest(p) for p in src.glob("*.npz")}
    dump(args.out/"manifest.json",meta)
    m = Model()
    if args.stage=="data":
        generate(m,args)
    elif args.stage in ("neural","poly"):
        from beam_continuous_fit import fit
        fit(m,args)
    elif args.stage in ("pilot","filter"):
        from beam_continuous_is import run
        run(m,args)
    else:
        from beam_continuous_report import run
        run(m,args)
    dump(args.out/"done.json",dict(seconds=time.perf_counter()-start))

