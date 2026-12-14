"""非接触袖口对准。经 experiments/compare.py --sleeve 调用。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
import scipy
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"solvers"))
import sleeve_hjb as m


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(args):
    parser = argparse.ArgumentParser()
    parser.add_argument("phase",choices=["train","test"])
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--steps",type=int,default=2400)
    parser.add_argument("--paths",type=int,default=8192)
    parser.add_argument("--n",type=int,default=20)
    cfg=parser.parse_args(args)
    torch.set_num_threads(1)
    folder=cfg.out
    if cfg.phase=="train":
        folder.mkdir(parents=True,exist_ok=False)
    data=dict(command=subprocess.list2cmdline(["python",*sys.argv]), python=platform.python_version(),
              os=platform.platform(),numpy=np.__version__,torch=torch.__version__,scipy=scipy.__version__,
              threads=1,device="cpu",solver_sha256=digest(Path(m.__file__)),
              K=m.K.tolist(),SIG=m.SIG.tolist(),lag=m.LAG,margin=m.R,sd=m.SD,
              controls=m.U.tolist(),model_seeds=m.SEEDS)
    t0=time.perf_counter()
    if cfg.phase=="train":
        data["records"]=[]
        data["validation_seed"]=85211
        for seed in m.SEEDS:
            net,record=m.train(seed,cfg.steps)
            path=folder/f"net{seed}.npz"
            np.savez(path,**{k:v.numpy() for k,v in net.state_dict().items()})
            record["weight_sha256"]=digest(path)
            data["records"].append(record)
            print(record,flush=True)
        name="training.json"
    else:
        import sleeve_eval
        name=f"verified_n{cfg.n}_b{cfg.paths}.json"
        if (folder/name).exists():
            raise FileExistsError(name)
        trained=json.loads((folder/"training.json").read_text())
        if trained["solver_sha256"]!=data["solver_sha256"]:
            raise ValueError("求解器已变化，请使用对应版本")
        nets={}
        for rec in trained["records"]:
            path=folder/f"net{rec['seed']}.npz"
            if digest(path)!=rec["weight_sha256"]:
                raise ValueError("权重哈希不一致")
            net=m.make_net()
            with np.load(path) as z:
                net.load_state_dict({k:torch.tensor(z[k]) for k in z.files})
            nets[rec["seed"]]=net.eval().requires_grad_(False)
        data["eval_sha256"]=digest(Path(sleeve_eval.__file__))
        data.update(sleeve_eval.evaluate(nets,cfg.n,cfg.paths))
    data["total_s"]=time.perf_counter()-t0
    with (folder/name).open("x",encoding="utf8") as f:
        json.dump(data,f,indent=2,allow_nan=False)
