"""Recompute paired effects from stored trajectories. Run from project root or the supplied bundle."""
from pathlib import Path
import argparse,hashlib,json,csv
import numpy as np
from scipy.special import ndtri

def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

def save(path,rows):
    with path.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

def main():
    a=argparse.ArgumentParser()
    a.add_argument('--root',type=Path,default=Path(__file__).resolve().parent/'logloss')
    a.add_argument('--data',type=Path,default=Path(__file__).resolve().parent/'data')
    args=a.parse_args()
    root=args.root
    path=args.data/'paired_inputs.npz'
    previous=np.load(path)
    with (args.data/'network.csv').open(encoding='utf8') as h:
        old={r['case']:r for r in csv.DictReader(h) if r['method']=='value'}
    with (args.data/'derivative.csv').open(encoding='utf8') as h:
        for r in csv.DictReader(h):
            if r['method']=='value':old[r['case']]['dcontinuation_rel']=r['dcontinuation_rel']
    meta=json.loads((args.data/'meta.json').read_text(encoding='utf8'))
    n=8192
    z=ndtri(1-.05/(2*36))
    rows,stats,tests=[],[],[]
    hashes={str(path.name):sha(path)}
    for case in ['mild','middle','tight']:
        cfg=json.loads((root/case/'run.json').read_text(encoding='utf8'))
        assert cfg['test_seed']==meta['test']==637219 and cfg['paths']==n
        assert cfg['settings']['points']==12288 and cfg['settings']['iterations']==1000
        assert cfg['settings']['batch']==768 and cfg['settings']['width']==80
        arr=[]
        for seed in (113,227,331):
            rec=cfg['fits'][str(seed)]
            f=root/case/f'paths_{seed}.npz'
            hashes[str(f.relative_to(root))]=sha(f)
            with np.load(f) as d:
                a={key:d[key] for key in ('cost','hit','node_hit','peak','effort','penalty','quad','terminal')}
            np.testing.assert_array_equal(a['peak']>0,a['hit'])
            np.testing.assert_allclose(a['cost'],a['quad']+a['terminal']+a['effort']+a['penalty'],rtol=1e-10)
            assert a['hit'].shape==(n,) and np.isclose(1-a['hit'].mean(),rec['success'])
            chk=rec['metrics']
            assert chk['implementation_error']<1.e-9
            assert chk['worse_than_sweep']<1.e-7
            arr.append(a)
            rows.append(dict(case=case,seed=seed,success=100*rec['success'],cost=rec['cost'],
                             seconds=rec['train_s'],negative=sum(x['negative'] for x in rec['layers']),
                             **{k:chk[k]*100 for k in ['value_rel','projected_rel','dcontinuation_rel','action_rel']}))
        new={k:np.mean([a[k] for a in arr],axis=0) for k in arr[0]}
        for method in ['neural','log']:
            hit,cost=(previous[case+'_neural_'+k] if method=='neural' else new[k] for k in ['hit','cost'])
            stats.append(dict(case=case,method=method,success=100*(1-hit.mean()),cost=cost.mean(),
                         **{k:float(old[case][k])*100 if method=='neural' else np.mean([r[k] for r in rows[-3:]])
                            for k in ('value_rel','projected_rel','dcontinuation_rel','action_rel')}))
        for name in ['neural','grid','lqr','det','gauss','cov']:
            hit,cost=(previous[case+'_'+name+'_'+k] for k in ['hit','cost'])
            assert cost.shape==hit.shape==(n,)
            delta=100*(hit-new['hit'])
            ratio=new['cost'].mean()/cost.mean()
            test=dict(case=case,reference=name)
            for key,v,noise in [('success_pp',delta.mean(),delta),('saving_pct',100*(1-ratio),100*(ratio*cost-new['cost'])/cost.mean())]:
                hw=z*noise.std(ddof=1)/np.sqrt(n)
                test.update({key:v,key+'_lo':v-hw,key+'_hi':v+hw})
            tests.append(test)
        if case=='middle':
            print('Middle case, fraction with a missed failure between decision times:',(new['hit']-new['node_hit']).mean())
            print('Middle case, seed 113, same example #6216:',{k:a[6216] for k,a in arr[0].items()})
    save(root/'by_seed.csv',rows)
    save(root/'results.csv',stats)
    save(root/'paired.csv',tests)
    (root/'checks.json').write_text(json.dumps(dict(inputs=hashes,comparisons=36,z=z),indent=2),encoding='utf-8')
    print('Trained seconds',sum(r['seconds'] for r in rows))
    for r in stats:print(r['case'],r['method'],*[round(x,7) for x in list(r.values())[2:]])
    for t in tests:print(t['case'],t['reference'],*[round(x,5) for x in list(t.values())[2:]])

if __name__=='__main__':
    main()
