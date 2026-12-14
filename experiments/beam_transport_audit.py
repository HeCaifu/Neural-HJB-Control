"""Paired inference and a reproducible illustrative trajectory. No new training."""
from beam_net_eval import (np, beam, refdirs, load, Controller, TEST_SEED, PATHS, metadata,
                           write_json, save, Path, argparse)
from beam_stage1 import MPC, limits
from scipy.special import ndtri
import sys,hashlib,json
CPU=Path('results/windows_ryzen7h260_cpu')
STAGE=CPU/'20261213_beam_stage2_n16_w80_v1'
CERT=CPU/'20261213_lift_cert_s16_p4096_v1'
SEEDS=[113,227,331]
def main(argv):
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True,type=Path)
    out=p.parse_args(argv).out
    out.mkdir(parents=True,exist_ok=False)
    meta=metadata()
    meta.update(command=sys.argv,test=TEST_SEED,paths=PATHS,seeds=SEEDS,inputs={},
                z=float(ndtri(1-.05/60)),comparisons=30)
    manifest=json.loads((STAGE/'report_v2/manifest.json').read_text())['inputs']
    def read(path):
        sha=hashlib.sha256(path.read_bytes()).hexdigest()
        if str(path) in manifest:assert sha==manifest[str(path)]
        meta['inputs'][str(path)]=sha
        with np.load(path) as d:
            for key in ['hit','cost','peak']:assert d[key].shape==(PATHS,)
            assert np.array_equal(d['hit'],d['peak']>0)
            return {k:d[k] for k in d.files if d[k].ndim==1}
    pairs=[]
    stats=[]
    arrays={}
    for case in ['mild','middle','tight']:
        b=beam(case)
        gp,bp=refdirs(b)
        folder=CERT/f'paired8192_{b.sig:g}'
        h=json.loads((folder/'run.json').read_text())['results'][bp.name]['noise_hash']
        for t in (gp,bp):assert json.loads((t/'model.json').read_text())['noise_hash']==h
        refs={k:read(bp/(k+'.npz')) for k in ['lqr','det','gauss']}
        refs.update(cov=read(folder/(bp.name+'.npz')),grid=read(gp/'49.npz'))
        models=[read(STAGE/'evaluate'/f'value_{case}_{s}.npz') for s in SEEDS]
        n={k:np.mean([m[k] for m in models],axis=0) for k in models[0]}
        for name,d in dict(**refs,neural=n).items():
            np.testing.assert_allclose(d['cost'],d['quad']+d['penalty']+d['effort']+d['terminal'],atol=1e-12)
            stats.append(dict(case=case,method=name,success=100*(1-d['hit'].mean()),
                             **{k:float(d[k].mean()) for k in ['node_hit','cost','quad','penalty','terminal','effort']}))
            for k in ['hit','cost']:arrays[case+'_'+name+'_'+k]=d[k]
        for name,d in refs.items():
            row=dict(case=case,reference=name)
            delta=100*(d['hit']-n['hit'])
            ratio=n['cost'].mean()/d['cost'].mean()
            for q,v,a in [('success',delta.mean(),delta),
                          ('saving',100*(1-ratio),100*(ratio*d['cost']-n['cost'])/d['cost'].mean())]:
                half=meta['z']*a.std(ddof=1)/np.sqrt(PATHS)
                row.update({q:v,q+'_lo':v-half,q+'_hi':v+half})
            pairs.append(row)
        if case=='middle':
            net,gauss=models[0],refs['gauss']
            ids=np.flatnonzero((net['hit']>0)&(net['node_hit']==0)&(gauss['hit']==0)&(net['cost']<gauss['cost']))
            i=int(ids[np.argsort(net['peak'][ids])[len(ids)//2]])
            meta.update(illustration=dict(id=i,seed=113,qualifying=len(ids),selection='upper median peak among NN-only between-node misses with lower NN cost'))
            w=b.noise(PATHS,TEST_SEED)[:,i:i+1]
            series={}
            for name,controller,saved in [('neural',Controller(b,load(STAGE,'value','middle_113'),'value'),net),
                                          ('gauss',MPC(b,True),gauss)]:
                sim=b.simulate(w,controller)
                for key in ('cost','peak','hit','effort','penalty'):
                    np.testing.assert_allclose(sim[key][0],saved[key][i],atol=1e-9,rtol=1e-8)
                x=b.x0.copy()
                trace=[]
                for j in range(len(w)+1):
                    trace.append(x@b.C.T-limits(j*b.h/b.sub))
                    if j<len(w):x=b.Fs@x+b.Ds*sim['actions'][j//b.sub,0]+w[j,0]
                series[name]=np.array(trace)
                meta['illustration'][name]={k:float(sim[k][0]) for k in ['cost','hit','peak','effort','penalty']}
            step,edge=np.unravel_index(np.argmax(series['neural']),series['neural'].shape)
            meta['illustration'].update(step=int(step),edge=int(edge))
            save(out/'trace.csv',[dict(t=j*b.h/b.sub,index=j,neural=v[edge],gauss=series['gauss'][j,edge])
                                  for j,v in enumerate(series['neural'])])
    save(out/'pairs.csv',pairs)
    save(out/'stats.csv',stats)
    np.savez_compressed(out/'paired_inputs.npz',**arrays)
    write_json(out/'meta.json',meta)
    print(meta['illustration'])
