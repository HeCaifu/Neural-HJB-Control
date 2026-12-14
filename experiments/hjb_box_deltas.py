"""Matched-state control experiment. Compare changes in ground truth with fit errors."""
from hjb_box_eval import (DIMS, SEEDS, CASES, PROFILES, sample, manifest, exact,
    evaluate_coefficients, loadref, pair, scores, stacked, save_csv, aggregate)
from hjb_sweep import Trial
from pathlib import Path
import argparse
import hashlib
import json
import time
import torch
import numpy as np


def main(argv):
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--prior',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(argv)
    a.out.mkdir(parents=True,exist_ok=False)
    log=manifest()
    start=time.perf_counter()
    log['script_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    log['used_per_time']=16
    log['prior_hash']={key:hashlib.sha256((a.prior/key/'fit.json').read_bytes()).hexdigest()
                       for key in ('pinn','deeponet')}
    rows=[]
    changes=[]
    f=PROFILES['flat']
    for d in DIMS:
        x=sample(d,16)
        truth={'A':evaluate_coefficients(x,exact(d,f))}
        for case in ['B','BC']:
            truth[case]=pair(loadref(a.root,'ref',d,case))
        with np.load(a.root/'eval'/f'C_{d}_flat.npz') as r:
            truth['C']=pair(r)
        for source,target in [('A','B'),('A','C'),('C','BC'),('B','BC'),('A','BC')]:
            changes.append(dict(dim=d,source=source,target=target,**scores(truth[source],truth[target],target,f)))
        for key in ('pinn','deeponet'):
            for seed in SEEDS:
                net=Trial(d,key=='deeponet')
                net.load_state_dict(torch.load(a.prior/key/f'{key}_{d}_{seed}.pt',weights_only=True))
                net.eval().requires_grad_(False)
                def query(xx,t):
                    return tuple(z.numpy() for z in net(torch.tensor(xx,dtype=torch.float32),
                                          torch.tensor([[t]],dtype=torch.float32),torch.ones(1,5)))
                rows.append(dict(case='A',profile='flat',method=key,seed=seed,dim=d,
                            **scores(stacked(query,x),truth['A'],'A',f)))
    save_csv(a.out/'changes.csv',changes)
    save_csv(a.out/'measurements.csv',rows)
    save_csv(a.out/'summary.csv',aggregate(rows))
    log['elapsed_s']=time.perf_counter()-start
    (a.out/'deltas.json').write_text(json.dumps(log,indent=2),encoding='utf8')
