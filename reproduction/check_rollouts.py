"""Recompute tables 6, 9, 10 and 11 offline. Only NumPy and the saved rollout archives are needed."""
import csv
from pathlib import Path
from statistics import NormalDist
import numpy as np

here=Path(__file__).resolve().parent
base=here/'data' if (here/'data').is_dir() else here.parents[1]/'results/windows_rtx5060laptop_cuda128'
folder=base/'20261213_beam_equal_v1'
previous=base/'20261213_beam_same_v1'
z=NormalDist().inv_cdf(.99)
zc=NormalDist().inv_cdf(.995)

def rows(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def stats(path,tag,nparts):
    values=[]
    for i in range(nparts):
        with np.load(path/f'part{i}'/(tag+'.npz'),allow_pickle=False) as p:
            peak=p['peak']
            effort=.009*(p['actions']**2).sum(axis=1)
            np.testing.assert_allclose(effort,p['effort'],atol=1e-12)
            np.testing.assert_array_equal(peak>0,p['hit'])
            values.append(np.column_stack((peak,effort,p['route'])))
    d,k,r=np.vstack(values).T
    hit=(d>0).astype(float)
    s=d.sum()/hit.sum()
    return dict(success_pp=(100*(1-hit.mean()),-100*hit),conditional=(s,(d-s*hit)/hit.mean()),
                effort=(k.mean(),k)),r

def close(a,b):
    np.testing.assert_allclose(float(a),float(b),rtol=1e-9,atol=1e-11)

def evaluate(key):
    old=key in ('paired','fresh')
    root=folder/'old'/key if old else folder/key
    recs=rows(root/('results.csv' if old else 'scores.csv'))
    all_values={}
    ref=None
    for row in recs:
        tag=row['method']
        name=dict(n1='joint',m0='mpc_old_score',m1='mpc_joint').get(tag,tag)
        src=previous/key if name!=tag else root
        values,r=stats(src,name,1 if key=='fresh' else 4)
        if ref is not None:
            np.testing.assert_array_equal(r,ref)
        ref=r
        n=len(r)
        assert n==int(row['n'])
        all_values[tag]=values
        success,hit=values['success_pp']
        peak,ratio=values['conditional']
        effort,k=values['effort']
        close(peak,row['conditional'])
        close(effort,row['effort'])
        close(1-success/100,row['risk'])
        if not old:
            close(success-z*hit.std(ddof=1)/np.sqrt(n),row['success_lower'])
            close(peak+z*ratio.std(ddof=1)/np.sqrt(n),row['severity_upper'])
        print(f'{key:6s} {tag:21s} {n:6d} {success:8.4f} {peak:.7f} {effort:.7f}')
    for row in rows(root/('effects.csv' if old else 'pairs.csv')):
        keym=row['metric']
        if keym not in values:continue
        if old:
            pairs=row['contrast']
            terms=[('n1',1),('n0',-1),('m1',-1),('m0',1)] if pairs=='interaction' else list(zip(pairs.split('-'),[1,-1]))
        else:terms=[(row['left'],1),(row['right'],-1)]
        diff,vec=(sum(w*all_values[t][keym][i] for t,w in terms) for i in range(2))
        half=zc*vec.std(ddof=1)/np.sqrt(n)
        close(diff,row['diff'])
        close(diff-half,row['lo'])
        close(diff+half,row['hi'])

if __name__=='__main__':
    for k in ('paired','fresh','test','fine'):
        evaluate(k)
    obs=rows(folder/'time/raw.csv')
    for row in rows(folder/'time/timing.csv'):
        if row['trial']!='-1':continue
        ms=np.array([float(r['us'])/1000 for r in obs if r['method']==row['method']])
        assert len(ms)==3072
        close(np.median(ms),row['median_ms'])
        close(np.quantile(ms,.95),row['p95_ms'])
        close(ms.mean(),row['mean_ms'])
    audit=rows(folder/'recheck/raw.csv')
    m=[r for r in audit if r['method'].startswith('M_')]
    merged={(r['trial'],r['index']):float(r['action']) for r in audit if r['method'].startswith('merged_')}
    assert len(m)==len(merged)==3072
    changed=sum(merged[r['trial'],r['index']]!=float(r['action']) for r in m)
    print('Surcharge optimization changed',changed,'of 3072 actions')
    for row in rows(folder/'recheck/timing.csv'):
        if row['trial']!='-1':continue
        ms=np.array([float(r['us'])/1000 for r in audit if r['method']==row['method']])
        assert len(ms)==3072
        close(np.median(ms),row['median_ms'])
        close(np.quantile(ms,.95),row['p95_ms'])
        close(ms.mean(),row['mean_ms'])
    print('All paired estimates, quality bounds, effort and latency checks passed.')
