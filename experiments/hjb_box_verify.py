"""Verify fixed and changing profiles, count all trained models and check the 64D refinement."""
from hjb_box_eval import (CASES, DIMS, SEEDS, PROFILES, manifest, scores, pair, loadref)
import argparse
import csv
import json
import hashlib
import math
from pathlib import Path


def main(argv):
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    a=parser.parse_args(argv)
    root=a.root
    data=manifest()
    data.update(script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                trained=0,fine={},flat={},crossings={},seeds_paired=True)
    for method in ['pinn','deeponet']:
        keys=json.loads((root/method/'fit.json').read_text())['runs']
        for case in CASES:
            for d in DIMS:
                for seed in SEEDS:
                    tag=f'{case}_{method}_{d}_{seed}'
                    assert tag in keys and (root/method/(tag+'.pt')).is_file()
                    data['trained']+=1
    with (root/'report'/'summary.csv').open() as stream:
        rows=list(csv.DictReader(stream))
    table={(x['case'],x['profile'],int(x['dim']),x['method']):x for x in rows}
    assert len(table)==len(rows)
    for x in rows:
        for k in ['setup_s','one_us','batch_us','vrel','grel','urel','zrel']:
            assert math.isfinite(float(x[k])) and float(x[k])>=0
    for case in ['B','BC']:
        ref=pair(loadref(root,'ref',64,case))
        fine=pair(loadref(root,'fine64',64,case))
        data['fine'][case]=scores(tuple(y[:,:4] for y in ref),fine,case,PROFILES['flat'])
    for key in ['setup_s','one_us','vrel','grel','urel']:
        data['flat'][key]=sum(float(table[c,'flat',d,'bellman'][key])<
                          min(float(table[c,'flat',d,m][key]) for m in ['pinn','deeponet'])
                          for c in CASES for d in DIMS)
    for case in CASES:
        for method in ['pinn_cached','deeponet_cached']:
            a1=table[case,'flat',64,method]
            for m in ['bellman','scalar' if case=='C' else 'adj']:
                b1=table[case,'flat',64,m]
                extra=float(a1['setup_s'])-float(b1['setup_s'])
                saving=float(b1['one_us'])-float(a1['one_us'])
                data['crossings'][case+'_'+method+'_vs_'+m]=math.ceil(1e6*extra/saving) if saving>0 else None
    a.out.mkdir(parents=True,exist_ok=False)
    (a.out/'verified.json').write_text(json.dumps(data,indent=2),encoding='utf8')
    print(data['trained'],data['flat'],data['fine'],data['crossings'])
