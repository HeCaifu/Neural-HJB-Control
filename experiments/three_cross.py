"""Confirmatory no-wait fork controller, pre-specified in derivation section 5."""
from three_models import *
from scipy.special import ndtri
import three_beam as beam


def run(a):
    assert a.weights
    torch.set_float32_matmul_precision('highest')
    beam.routes=[route(8,i) for i in range(3)]
    plant=ModalBeam(64)
    plant.N=21
    w=plant.noise(a.paths,a.test)
    x=np.zeros((a.paths,64))
    for k in range(4):
        u=np.clip(-x@plant.K[k],-plant.cap,plant.cap)
        for j in range(8):x=x@plant.Fs.T+u[:,None]*plant.Ds+w[8*k+j]
    keep=(x@plant.C.T<=np.minimum(beam.routes[0].edges[0],beam.routes[2].edges[0])).all(1)
    x,w=x[keep],w[32:,keep]
    nn=beam.Risk(a,8)
    mpc=beam.Cov(8,300)
    ctrl={'N':nn,'M':mpc}
    if a.confirm_price:
        from three_effort import Price
        nn=Price(a,8)
        ctrl={'M':mpc}
    score={k:c.fork(x,False)[0] for k,c in ctrl.items()}
    decision={k:q.argmin(1) for k,q in score.items()}
    np.savez_compressed(a.out/'start.npz',x=x,keep=keep,**score)
    write_json(a.out/'input.json',dict(n=len(x),hash=hashlib.sha256(w.tobytes()).hexdigest(),
        disagree=None if a.confirm_price else float((decision['M']!=decision['N']).mean()),
        weights={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in a.weights.glob('m8_r*.npz')}))
    rows=[]
    hits={}
    if a.confirm_price:
        out={}
        for k,c in [('price',nn),('MM',mpc)]:
            row=beam.simulate(a,plant,w,x,{8:c},k,'8' if k=='price' else 'mpc',decision['M'])
            with np.load(a.out/f'{k}.npz') as f:
                assert np.array_equal(f['route'],decision['M']) and not f['wait'].any()
                peak=f['peak']
                np.testing.assert_array_equal(f['hit'],peak>0)
                out[k]=[100*f['hit'],f['effort'],peak]
                row.update(mean_peak=peak.mean(),p99=float(np.quantile(peak,.99)),
                           hit_peak=peak[peak>0].mean())
                np.testing.assert_allclose(row['mean_peak'],row['hit_peak']*row['hit'])
            rows.append(row)
            save(a.out/'results.csv',rows)
        paired=[]
        for i,field in enumerate(['pp','effort','mean_peak']):
            delta=out['price'][i]-out['MM'][i]
            conf=.975 if i!=2 else .95
            half=ndtri(.5+.5*conf)*delta.std(ddof=1)/np.sqrt(len(delta))
            paired.append(dict(metric=field,confidence=conf,diff=delta.mean(),
                lo=delta.mean()-half,hi=delta.mean()+half,ratio=out['price'][i].mean()/out['MM'][i].mean(),
                lower=int((delta<0).sum()),higher=int((delta>0).sum())))
        save(a.out/'paired.csv',paired)
        return
    for s,c in [('M','N'),('N','N'),('M','M'),('N','M')]:
        name=s+c
        row=beam.simulate(a,plant,w,x,{8:ctrl[c]},name,'8' if c=='N' else 'mpc',decision[s])
        rows.append(row)
        save(a.out/'results.csv',rows)
        with np.load(a.out/f'{name}.npz') as g:
            hits[name]=g['hit']
            assert np.all(g['route']==decision[s]) and not g['wait'].any()
    same=decision['M']==decision['N']
    paired=[]
    for c in 'NM':
        np.testing.assert_array_equal(hits['M'+c][same],hits['N'+c][same])
    for i,(l,r) in enumerate([('MN','NN'),('MN','MM'),('NM','MM'),('NM','NN'),('NN','MM')]):
        conf=.975 if i<2 else .95
        z=100*(hits[l]-hits[r])
        half=ndtri(.5+.5*conf)*z.std(ddof=1)/np.sqrt(len(z))
        paired.append(dict(left=l,right=r,confidence=conf,pp=z.mean(),lo=z.mean()-half,
                      hi=z.mean()+half,lower=int((z<0).sum()),higher=int((z>0).sum())))
    save(a.out/'paired.csv',paired)
