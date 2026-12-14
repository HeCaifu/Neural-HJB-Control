"""Experiment five, dynamic stochastic contacts. Use experiments/compare.py --beam-moving."""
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
from importlib.metadata import version
from beam_filter import SEEDS,dump,table
from beam_moving_model import Moving,generate,SPLITS,SIG,RATES
import numpy as np

SIZES = (4096,32768)


def arrays(path):
    with np.load(path) as f:
        return dict(f)


def main(argv):
    p = argparse.ArgumentParser()
    p.add_argument("--stage",required=True,choices=["data","nn","poly","mixture","score","audit","timing","ensemble","decay","stable","confirm"])
    p.add_argument("--decay",type=Path)
    p.add_argument("--stable",type=Path)
    p.add_argument("--audit",type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--data",type=Path)
    p.add_argument("--nn",type=Path)
    p.add_argument("--poly",type=Path)
    p.add_argument("--mixture",type=Path)
    p.add_argument("--ensemble",type=Path)
    p.add_argument("--device",choices=["cuda","cpu"],default="cpu")
    args = p.parse_args(argv)
    args.out.mkdir(exist_ok=False,parents=True)
    tic = time.perf_counter()
    src = Path(__file__).parent
    files = list(src.glob("beam_moving*.py"))+[src/(k+".py") for k in
            ("compare","beam_filter","beam_filter_dynamic")]
    meta = dict(command=subprocess.list2cmdline([sys.executable,"-B",*sys.argv]),platform=platform.platform(),
                python=sys.version,device=args.device,versions={k:version(k) for k in
                 ("numpy","scipy","torch","matplotlib","scikit-learn")},splits=SPLITS,noise_seed_offset=10000,
                seeds=SEEDS,bootstrap=27331,sizes=SIZES,sigma=SIG,rates=RATES,
                hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    for key in ("data","nn","poly","mixture","ensemble","decay","stable","audit"):
        d=getattr(args,key)
        if d:
            meta[key] = {f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in d.glob("*.npz")}
    if args.device=="cuda":
        import torch
        torch.set_num_threads(1)
        meta.update(gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version())
    dump(args.out/"manifest.json",meta)
    if args.stage=="confirm":
        from beam_moving_confirm import run
        run(args)
    elif args.stage=="data":
        generate(Moving(),args)
    elif args.stage=="decay":
        from beam_moving_decay import run
        run(args)
    elif args.stage=="stable":
        from beam_moving_ensemble import robust
        robust(args)
    elif args.stage in ("nn","poly"):
        from beam_moving_fit import run
        run(args)
    elif args.stage in ("mixture","ensemble"):
        from beam_moving_classic import run
        run(args)
    elif args.stage=="audit":
        from beam_moving_audit import run
        run(args)
    else:
        from beam_moving_report import run
        run(args)
    dump(args.out/"done.json",dict(seconds=time.perf_counter()-tic))

