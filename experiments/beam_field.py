"""Whole-beam experiment via experiments/compare.py --beam-field."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[k] = "1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import argparse
import hashlib
from pathlib import Path
import platform
import subprocess
import sys
from importlib.metadata import version
from time import perf_counter
from beam_filter import SEEDS,dump,table
from beam_field_model import SPLITS, TIMES, GRID, ANCHOR, WT, NG, NT, MID
import numpy as np


def load(src,keys=None):
    with np.load(src) as f:
        return {k:f[k] for k in (keys or f.files)}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def main(argv):
    p = argparse.ArgumentParser()
    p.add_argument("--stage",required=True,choices=["data","confirm","nn","poly","mixture","ensemble",
                                                      "audit","baseline","score","timing","plot","dense"])
    p.add_argument("--out",type=Path,required=True)
    for k in ("data","confirm","nn","poly","mixture","ensemble","score","timing","baseline"):
        p.add_argument("--"+k,type=Path)
    p.add_argument("--device",default="cpu",choices=["cuda","cpu"])
    args = p.parse_args(argv)
    args.out.mkdir(exist_ok=False,parents=True)
    start = perf_counter()
    src = Path(__file__).parent
    files = list(src.glob("beam_field*.py"))+[src/(k+".py") for k in
       ("compare","beam_filter","beam_filter_dynamic","beam_moving_model","beam_moving_classic",
        "beam_moving_fit","beam_moving_ensemble","beam_moving")]
    meta = dict(command=subprocess.list2cmdline([sys.executable,"-B",*sys.argv]),platform=platform.platform(),
        python=sys.version,device=args.device,versions={k:version(k) for k in
        ("torch","numpy","scipy","scikit-learn","matplotlib")},splits=SPLITS,init=SEEDS,
        random_time=27421,bootstrap=27431,grid=GRID,times=TIMES,
        hashes={f.name:sha(f) for f in files})
    for key in ("data","confirm","nn","poly","mixture","ensemble","score","timing","baseline"):
        d=getattr(args,key)
        if d:
            meta[key] = {f.name:sha(f) for f in d.glob("*.npz")}
            for f in list((d/"models").glob("*.pt"))+list((d/"models").glob("*.npz"))+[d/"selected.json"]:
                if f.is_file():
                    meta[key][str(f.relative_to(d))] = sha(f)
    if args.device=="cuda":
        import torch
        torch.set_num_threads(1)
        meta.update(gpu=torch.cuda.get_device_name(),cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version())
    dump(args.out/"manifest.json",meta)
    if args.stage in ("data","confirm"):
        from beam_field_model import generate,Field,sample,projection
        if args.stage=="data":
            generate(args)
        else:
            sample(Field(),args.out,"confirm",*projection(args.data))
    elif args.stage in ("nn","poly"):
        from beam_field_fit import run
        run(args)
    elif args.stage in ("mixture","ensemble"):
        from beam_field_classic import run
        run(args)
    elif args.stage=="plot":
        from beam_field_plot import run
        run(args)
    elif args.stage=="audit":
        from beam_field_audit import run
        run(args)
    elif args.stage=="dense":
        from beam_field_dense import run
        run(args)
    else:
        from beam_field_score import run
        run(args)
    dump(args.out/"done.json",dict(seconds=perf_counter()-start))

