"""Blind evaluation and single-state inference timing for matched quality tests."""
from beam_equal_eval import (bs,Controllers,SEEDS,TARGET,readjson,write_json,inputs,result,ok,
                             digest,read,record,join,save,simulate,ModalBeam,np,ndtri,time,torch)
from pathlib import Path
import csv

def verify_lock(a):
    src=a.root/'cal'
    lock=readjson(src/'lock.json')
    assert lock['cal_sha256']==digest(src/'cal.csv') and lock['test']==SEEDS
    assert lock['models']=={p.name:digest(p) for p in bs.WEIGHTS.glob('*.npz')}
    return lock

def check_trajectories(data,res):
    # Rebuild observed and full sensor maxima independently from a unit impulse matrix.
    b,x,w,rid=data
    n=len(x)
    low=bs.beam(0)
    c=np.vstack((b.C,np.pad(low.C,((0,0),(0,56)))))
    bounds=np.full((3,128,4),np.inf)
    for j in range(3):
        pr=bs.beam(j)
        bounds[j,:pr.N*8]=pr.fine.reshape(-1,4)
    z=np.empty((n,128,8))
    g=np.zeros((64,16))
    mats=[]
    for l in range(128):
        x=x@b.Fs.T+w[l]
        z[:,l]=x@c.T-np.tile(bounds[rid,l],2)
        g=b.Fs@g
        g[:,l//8]+=b.Ds
        mats.append(c@g)
    mats=np.vstack(mats)
    rows=[]
    for tag,sim in res.items():
        np.testing.assert_array_equal(sim['route'],rid)
        u=sim['actions'][:,:16]
        assert np.abs(u).max()<=1.100001 and np.abs(u*12/1.1-np.round(u*12/1.1)).max()<2e-6
        assert not u[np.arange(16)[None,:]>=sim['steps'][:,None]].any()
        assert not sim['actions'][:,16:].any()
        sensor=z+(u@mats.T).reshape(z.shape)
        d=sensor[:,:,:4].max((1,2)).clip(min=0)
        d8=sensor[:,:,4:].max((1,2)).clip(min=0)
        np.testing.assert_allclose(d,sim['peak'],atol=2.e-12,rtol=0.)
        np.testing.assert_allclose(d8,sim['peak8'],atol=2.e-12,rtol=0.)
        np.testing.assert_array_equal(d>0,sim['hit'])
        np.testing.assert_allclose(.009*(u**2).sum(1),sim['effort'],atol=1.e-12)
        rows.append(dict(method=tag,n=n,hits=int((d>0).sum()),error=float(abs(d-sim['peak']).max())))
    return rows

def evaluate(a,meta,lock):
    pool=Controllers()
    final=lock['finalists']
    audit=[]
    for i,seed in enumerate(SEEDS):
        folder=a.out/f'part{i}'
        folder.mkdir()
        data=inputs(a.root/'inputs'/f'part{i}',seed)
        sims={}
        for tag in final:
            ctrl=pool.get(tag)
            start=time.perf_counter()
            sims[tag]=simulate(data,ctrl)
            record(folder,tag,sims[tag])
            print('complete',i,tag,round(time.perf_counter()-start,2),flush=True)
        audit.extend(dict(part=i,**r) for r in check_trajectories(data,sims))
        save(a.out/'audit.csv',audit)
        del data,sims
    meta['init_s']=pool.init
    summarize(a.out,lock)

def summarize(folder,lock,secondary=False):
    out=join(folder,lock['finalists'])
    z=ndtri(.99)
    rows=[]
    for name,d in out.items():
        row=result(name,d)
        row.update(success_lower=row['success']-z*row['se_success'],
                   severity_upper=row['conditional']+z*row['se_cond'],
                   main_point=ok(row),main_bound=ok(row,z),
                   loose_point=ok(row,0.,(92.,.022)),loose_bound=ok(row,z,(92.,.022)),
                   tight_point=ok(row,0.,(94.,.020)),tight_bound=ok(row,z,(94.,.020)))
        rows.append(row)
        print(name,row['n'],row['success'],row['conditional'],row['effort'],row['main_bound'],flush=True)
    save(folder/'scores.csv',rows)
    rows=[]
    primary=tuple(lock['selected'][key]['tag'] for key in ('N','M'))
    extra=[(primary[0],lock['selected']['fastM']['tag'])] if secondary else [
        ('N_128_0_0','M_128_2_0'),('N_512_0_0','M_512_2_0')]
    for left,right in dict.fromkeys([primary,*extra]):
        l,r=out[left],out[right]
        np.testing.assert_array_equal(l['route'],r['route'])
        n=len(l['route'])
        for key,(al,vl) in bs.measures(l).items():
            ar,vr=bs.measures(r)[key]
            diff=al-ar
            half=ndtri(.995)*(vl-vr).std(ddof=1)/np.sqrt(n)
            ratio=al/ar
            half_r=ndtri(.995)*(vl-ratio*vr).std(ddof=1)/(ar*np.sqrt(n))
            rows.append(dict(left=left,right=right,metric=key,diff=diff,lo=diff-half,hi=diff+half,
                             relative=ratio-1,rel_lo=ratio-1-half_r,rel_hi=ratio-1+half_r))
    save(folder/'pairs.csv',rows)

def interpolated(a,lock):
    with (a.root/'cal'/'cal.csv').open(encoding='utf8') as fp:
        rows=list(csv.DictReader(fp))
    selected={}
    records=[]
    for key in ['N','M','fastM']:
        prefix='M_512_0_' if key=='fastM' else lock['selected'][key]['tag'].rsplit('_',1)[0]+'_'
        candidates=[v for v in rows if v['method'].startswith(prefix)]
        j=max(i for i,v in enumerate(candidates) if v['buffer_ok']=='True')
        left=candidates[j]
        right=candidates[min(j+1,len(candidates)-1)]
        def margins(d):
            return np.array([float(d['success'])-float(d['se_success'])-TARGET[0],
                     TARGET[1]-float(d['conditional'])-float(d['se_cond'])])
        lo,hi=margins(left),margins(right)
        ratio=min([1.]+[s/(s-e) for s,e in zip(lo,hi) if e<0])
        a0,a1=[float(x['method'].split('_')[-1]) for x in (left,right)]
        price=round(a0+ratio*(a1-a0),8)
        name=prefix+str(price)
        records.append(dict(method=key,left=a0,right=a1,fraction=ratio,eta=price,tag=name))
        selected[key]=dict(tag=name)
    return dict(selected=selected,finalists=[v['tag'] for v in selected.values()],prices=records)

def sensitivity(a,meta,lock):
    spec=interpolated(a,lock)
    write_json(a.out/'interpolated.json',spec)
    meta['interpolation']=spec
    pool=Controllers()
    audit=[]
    for i,seed in enumerate(SEEDS):
        data=inputs(a.root/'inputs'/f'part{i}',seed)
        folder=a.out/f'part{i}'
        folder.mkdir()
        sims={}
        for name in spec['finalists']:
            sims[name]=simulate(data,pool.get(name))
            record(folder,name,sims[name])
            print('sensitivity complete',i,name,flush=True)
        audit.extend(dict(part=i,**r) for r in check_trajectories(data,sims))
        save(a.out/'audit.csv',audit)
        del data,sims
    summarize(a.out,spec,secondary=True)

class MergedPrice:
    """Same mathematical surcharge. Fuse square, scalar multiply and sum in one PyTorch op."""
    def __init__(self,base):
        self.kernel=base.kernel
        self.eta=base.eta
    def __call__(self,x,m,v,q,w,old):
        scores=self.kernel(x,m,v,q,w,old)
        u=v[:,:,0]
        return torch.addcmul(scores,u,u,value=self.eta)

def timing(a,meta,lock):
    # Timings use real along-route states from an independently stored calibration controller.
    pool=Controllers()
    b,x,w,r=inputs(bs.CAL,450861,4096)
    u=read(bs.CAL/'MM.npz')['actions'][:len(x)]
    m=np.zeros(len(x))
    bank=[]
    rng=np.random.default_rng(735143)
    for k in range(16):
        active=np.flatnonzero([k<bs.beam(int(j)).N for j in r])
        for i in rng.choice(active,64,replace=True):
            bank.append((int(r[i]),k,x[i:i+1,:8].copy(),m[i:i+1].copy()))
        for l in range(8):
            x=x@b.Fs.T+u[:,k,None]*b.Ds+w[8*k+l]
            limits=np.array([bs.beam(j).fine[k,l*4:l*4+4] if k<bs.beam(j).N
                              else np.full(4,np.inf) for j in range(3)])
            m=np.maximum(m,(x[:,:8]@bs.beam(0).C.T-limits[r]).max(1))
    del w
    tags=list(dict.fromkeys(lock['finalists']+interpolated(a,lock)['finalists']))
    recheck=a.mode=='recheck'
    if recheck:
        import copy
        neural,mpc=[lock['selected'][k]['tag'] for k in ('N','M')]
        merged=copy.copy(pool.get(mpc))
        merged.kernel=MergedPrice(merged.kernel)
        tags=[neural,mpc,'merged_'+mpc]
    def controller(tag):
        return merged if tag.startswith('merged_') else pool.get(tag)
    raw=[]
    for tag in tags:
        ctrl=controller(tag)
        for r in range(3):
            for k in range(bs.beam(r).N):
                ctrl.action(r,k,bank[0][2],bank[0][3])
    torch.cuda.synchronize()
    for trial in range(3):
        for j in rng.permutation(len(bank)):
            r,k,x,m=bank[j]
            answers={}
            for tag in rng.permutation(tags):
                ctrl=controller(tag)
                start=time.perf_counter_ns()
                ans=ctrl.action(r,k,x,m)
                us=(time.perf_counter_ns()-start)*1.e-3
                obs=dict(trial=trial,method=tag,index=j,route=r,k=k,us=us)
                if recheck:obs['action']=answers[tag]=float(ans[0])
                raw.append(obs)
            if recheck and answers[mpc]!=answers['merged_'+mpc]:
                meta['differences']=meta.get('differences',0)+1
        print('timing block',trial,flush=True)
    rows=[]
    for tag in tags:
        for trial in [-1,0,1,2]:
            t=np.array([z['us'] for z in raw if z['method']==tag and (trial<0 or z['trial']==trial)])
            rows.append(dict(method=tag,trial=trial,n=len(t),median_ms=float(np.median(t)/1000),
                             p95_ms=float(np.quantile(t,.95)/1000),mean_ms=float(t.mean()/1000)))
    save(a.out/'raw.csv',raw)
    save(a.out/'timing.csv',rows)
    meta.update(init_s=pool.init,timing_seed=735143)
    if recheck:
        meta.setdefault('differences',0)
        print('changed actions in 3072 comparisons:',meta['differences'],flush=True)

def run_final(a,meta):
    lock=verify_lock(a)
    meta['lock']=lock
    if a.mode=='test':evaluate(a,meta,lock)
    elif a.mode=='sensitivity':sensitivity(a,meta,lock)
    elif a.mode in ('time','recheck'):timing(a,meta,lock)
    else:raise ValueError(a.mode)
