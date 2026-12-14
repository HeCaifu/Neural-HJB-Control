"""Reproducible paired trials for scan coverage. Keep prior results immutable."""
import argparse, sys, time, platform, json
from pathlib import Path
import numpy as np, torch, scipy
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import solvers.scan_hjb as s
torch.set_num_threads(1)

def stats(a):
    a=np.asarray(a)
    return [float(a.mean()),float(a.std(ddof=1)*1.96/np.sqrt(len(a)))]

def main(argv):
    ap=argparse.ArgumentParser()
    ap.add_argument("task",choices=["train","test","check","ablation"])
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--d",type=int,default=s.D)
    ap.add_argument("--n",type=int,default=s.N)
    ap.add_argument("--seeds",type=int,nargs="+",default=[11,23,37])
    ap.add_argument("--paths",type=int,default=2048)
    ap.add_argument("--seed",type=int,default=41729)
    ap.add_argument("--noise",type=float,default=1.)
    ap.add_argument("--max-plan",type=int,default=3)
    ap.add_argument("--ridge",type=float,default=1e-4)
    a=ap.parse_args(argv)
    a.out.mkdir(parents=True,exist_ok=True)
    name=a.task if a.task!="test" else f"test_b{a.paths}_s{a.noise}_p{a.max_plan}"
    if a.task=="ablation" and a.ridge!=1e-4: name+=f"_ridge{a.ridge}"
    path=a.out/(name+".json")
    if path.exists(): raise FileExistsError(path)
    data=dict(command="python "+" ".join(sys.argv),machine=platform.platform(),
              python=platform.python_version(),threads=torch.get_num_threads(),
              numpy=np.__version__,torch=torch.__version__,scipy=scipy.__version__,
              config=vars(a).copy(),model={k:getattr(s,k) for k in ("H","SPEED","RATE","WIDTH","PITCH","SD0")})
    start=time.perf_counter()
    if a.task=="train":
        data["nets"]={}
        for seed in a.seeds:
            out=a.out/f"net{seed}.npz"
            if out.exists(): raise FileExistsError(out)
            w,history,elapsed=s.train(seed,a.d,a.n)
            np.savez_compressed(out,**w)
            data["nets"][seed]=dict(seconds=elapsed,history=history)
            print(seed,elapsed,history[-1],flush=True)
    elif a.task=="test":
        from scan_test import evaluate
        data.update(evaluate(a))
    elif a.task=="ablation":
        from scan_ablation import experiment
        data.update(experiment(a))
    else:
        from scan_check import check
        data.update(check(a))
    data["elapsed"]=time.perf_counter()-start
    with path.open("x",encoding="utf-8") as f:
        json.dump(data,f,ensure_ascii=False,indent=2,default=str)
    print(path,data["elapsed"])
