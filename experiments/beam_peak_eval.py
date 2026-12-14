"""Paired in-sample calibration and untouched noise replays for the peak objective."""
from beam_peak import *
from three_beam import Cov
from three_effort import Price
from types import SimpleNamespace
import three_beam
import csv


def record(out,file,raw):
    np.savez_compressed(out/f'{file}.npz',**raw)


def read(p):
    with np.load(p) as d:return {k:v for k,v in d.items()}


def readjson(p):
    return json.loads(p.read_text(encoding='utf8'))


def base_batch(folder,seed,n,mpc):
    folder.mkdir()
    b=ModalBeam(64)
    b.N=21
    w=b.noise(n,seed)
    x=np.zeros((n,b.d))
    for k in range(4):
        u=np.clip(-x@b.K[k],-b.cap,b.cap)
        for j in range(8):x=x@b.Fs.T+u[:,None]*b.Ds+w[k*8+j]
    keep=(x@b.C.T<=np.minimum(three_beam.routes[0].edges[0],three_beam.routes[2].edges[0])).all(1)
    x,w=x[keep],w[32:,keep]
    score=mpc.fork(x,False)[0]
    rid=score.argmin(1)
    record(folder,'start',dict(x=x,keep=keep,M=score))
    write_json(folder/'input.json',dict(n=len(x),test=seed,paths=n,hash=hashlib.sha256(w.tobytes()).hexdigest()))
    # Hold out the test outcomes during calibration.
    import contextlib,io
    with contextlib.redirect_stdout(io.StringIO()):
        row=three_beam.simulate(SimpleNamespace(out=folder),b,w,x,{8:mpc},'MM','mpc',rid)
    assert row['worst']<2.001e-8
    write_json(folder/'solver.json',dict(kkt=row['worst']))


def baseline(a):
    assert a.paths%8192==0
    three_beam.routes=[route(8,r) for r in range(3)]
    mpc=Cov(8,300)
    for i in range(a.paths//8192):
        base_batch(a.out/f'part{i}',a.test+1009*i,8192,mpc)
        print('baseline batch complete',i,flush=True)


def inputs(folder,seed,count=0):
    meta=readjson(folder/'input.json')
    assert meta.get('test',seed)==seed
    b=ModalBeam(64)
    b.N=21
    s=read(folder/'start.npz')
    x=s['x']
    keep=s['keep']
    w=b.noise(len(keep),seed)
    # Validate the saved approach states as well as all common future noise.
    y=np.zeros((len(keep),64))
    for k in range(4):
        u=np.clip(-y@b.K[k],-b.cap,b.cap)
        for j in range(8):y=y@b.Fs.T+u[:,None]*b.Ds+w[8*k+j]
    np.testing.assert_allclose(x,y[keep],rtol=1e-12,atol=1e-12)
    w=w[32:,keep]
    assert hashlib.sha256(w.tobytes()).hexdigest()==meta['hash']
    rid=s['M'].argmin(1)
    n=count or len(x)
    assert n<=len(x)
    return b,x[:n],w[:,:n],rid[:n]


class Net:
    def __init__(self,folder,quad=128,na=25,step_class=Joint):
        self.root=folder
        self.coef=readjson(folder/'settings.json')['weights']
        self.layers=[]
        self.step=[]
        for j in range(3):
            b=route(8,j)
            raw=read(folder/f'r{j}.npz')
            layers=[None]*(b.N+1)
            for k in range(1,b.N):
                f=model(64,10)
                f.load_state_dict({s:vec(raw[f'{k}_{s}']) for s in f.state_dict()})
                layers[k]=f.eval()
            self.layers.append(layers)
            self.step.append(step_class(b,quad,na,51008,self.coef))

    def action(self,r,k,x,m):
        return self.step[r].choose(k,vec(x[:,:8]),vec(m),self.layers[r][k+1])[:,1].cpu().numpy()


def simulate(data,net=None,policy='joint',old=None,replay=None):
    b,x0,w,rid=data
    x=x0.copy()
    n=len(x0)
    bh=ModalBeam(8)
    profiles=[route(8,i) for i in range(3)]
    peak=np.zeros(n)
    mem=np.zeros(n)
    at_first=np.zeros(n)
    steps=np.array([v for _,v in PROFILES])[rid]
    us=np.zeros((n,17))
    for k in range(max(steps)):
        u=np.zeros(n)
        edge=np.full((n,8,4),np.inf)
        for r,pr in enumerate(profiles):
            if k>=pr.N:continue
            idx=np.flatnonzero(rid==r)
            if not len(idx):continue
            edge[idx]=pr.fine[k].reshape(8,4)
            if replay is not None:
                u[idx]=replay[idx,k]
            elif policy=='old':
                u[idx]=old.action(r,k,x[idx])
            else:
                ii=idx
                if policy=='recover':
                    before=idx[mem[idx]==0]
                    ii=idx[mem[idx]>0]
                    if len(before):u[before]=old.action(r,k,x[before])
                if len(ii):
                    m=mem[ii] if policy!='reset' else np.zeros(len(ii))
                    u[ii]=net.action(r,k,x[ii],m)
        assert np.isfinite(u).all() and np.abs(u).max()<=1.100001
        u=u.clip(-1.1,1.1)
        us[:,k]=u
        for i in range(8):
            x=x@b.Fs.T+u[:,None]*b.Ds+w[k*8+i]
            z=(x@b.C.T-edge[:,i]).max(1)
            mem=np.maximum(mem,(x[:,:8]@bh.C.T-edge[:,i]).max(1))
            new=(peak==0)&(z>0)
            at_first[new]=z[new]
            peak=np.maximum(peak,z)
    return dict(actions=us,hit=(peak>0).astype(float),peak=peak,first=at_first,effort=.009*(us**2).sum(1),
                route=rid,steps=steps,peak8=mem)


def verify_replay(data,folder,k,sim=None):
    raw=read(folder/f'{k}.npz')
    n=len(data[1])
    if sim is None:sim=simulate(data,replay=raw['actions'][:n])
    for key in ['hit','peak','route','effort','actions','steps']:
        np.testing.assert_allclose(raw[key][:n],sim[key],atol=1e-9)
    return sim


def summary(k,r):
    hit=r['hit'].astype(bool)
    m=r['peak']
    assert np.array_equal(hit,m>0)
    return dict(method=k,n=len(m),hits=int(hit.sum()),risk=float(hit.mean()),
                conditional=float(m[hit].mean()),effort=float(r['effort'].mean()),
                mean_peak=float(m.mean()),p99=float(np.quantile(m,.99)),p999=float(np.quantile(m,.999)),
                mean_first=float(r['first'][hit].mean()),disagree=float((hit!=(r['peak8']>0)).mean()))


def calibrate(a):
    data=inputs(a.data,a.test,a.subsample)
    rows=[]
    for k in ['MM','price']:
        sim=verify_replay(data,a.data,k)
        record(a.out,k,sim)
        rows.append(summary(k,sim))
        print(k,[round(v,6) for v in list(rows[-1].values())[3:7]],flush=True)
    for root in a.weights:
        net=Net(root)
        sim=simulate(data,net)
        tag=root.parent.name+'_'+root.name
        record(a.out,tag,sim)
        rows.append(summary(tag,sim))
        save(a.out/'results.csv',rows)
        print(tag,[round(v,6) for v in list(rows[-1].values())[3:7]],flush=True)


def paired(home,new,ref,name,reps=6000):
    assert np.array_equal(new['route'],ref['route'])
    assert np.array_equal(new['steps'],ref['steps'])
    n=len(new['hit'])
    z=ndtri(1-.05/12)
    def values(raw):
        h,d,c=raw['hit'],raw['peak'],raw['effort']
        s=d.sum()/h.sum()
        return [(100*h.mean(),100*h),(s,(d-s*h)/h.mean()),(c.mean(),c),(d.mean(),d)]
    a,b=values(new),values(ref)
    # Resample indices jointly within a paired comparison.
    rng=np.random.default_rng(78209)
    boot=[]
    for offset in range(0,reps,32):
        idx=rng.integers(0,n,size=(min(32,reps-offset),n),dtype=np.int32)
        def means(raw):
            h=raw['hit'][idx].mean(1)
            d=raw['peak'][idx].mean(1)
            return np.column_stack((100*h,d/h,raw['effort'][idx].mean(1),d))
        boot.append(means(new)-means(ref))
    boot=np.vstack(boot)
    pairs=[]
    for j,field in enumerate(['risk_pp','conditional','effort','mean_peak']):
        m,x=a[j]
        refm,y=b[j]
        diff=m-refm
        level=.05/6 if j!=3 else .05
        half=(x-y).std(ddof=1)/np.sqrt(n)*(z if j!=3 else ndtri(.975))
        low,high=np.quantile(boot[:,j],[level/2,1-level/2])
        pairs.append(dict(reference=name,metric=field,new=m,base=refm,relative=m/refm-1,
                          diff=diff,lo=diff-half,hi=diff+half,boot_lo=low,boot_hi=high,alpha=level))
    common=(new['hit']>0)&(ref['hit']>0)
    d=new['peak']-ref['peak']
    report=dict(reference=name,avoided=int((new['hit']<ref['hit']).sum()),
                incurred=int((new['hit']>ref['hit']).sum()),common=int(common.sum()),
                new_peak=new['peak'][common].mean(),ref_peak=ref['peak'][common].mean(),
                smaller=int((d[common]<0).sum()),larger=int((d[common]>0).sum()),
                mean_diff=d[common].mean())
    return pairs,report


def join(folder,tags):
    out={}
    for name in tags:
        records=[read(p/f'{name}.npz') for p in sorted(folder.glob('part*'))]
        out[name]={k:np.concatenate([s[k] for s in records]) for k in records[0]}
    return out


def stats(folder,out):
    pairs=[]
    commons=[]
    rows=[]
    for tag,raw in out.items():
        rows.append(summary(tag,raw))
        print(tag,rows[-1],flush=True)
    for tag in ['MM','price']:
        pair,common=paired(folder,out['joint'],out[tag],tag)
        pairs.extend(pair)
        commons.append(common)
    save(folder/'results.csv',rows)
    save(folder/'paired.csv',pairs)
    save(folder/'common.csv',commons)
    by=[]
    for r in range(3):
        for tag,v in out.items():
            sub={k:z[v['route']==r] for k,z in v.items()}
            if len(sub['hit']) and sub['hit'].sum():by.append(dict(profile=r,**summary(tag,sub)))
    save(folder/'by_route.csv',by)


def archive(a):
    old=Price(SimpleNamespace(weights=a.old,seed=113),8)
    write_json(a.out/'sources.json',{p.name:digest(p) for p in a.old.glob('m8_r*.npz')})
    for i in range(a.paths//8192):
        source=a.data/f'part{i}'
        data=inputs(source,a.test+i*1009)
        record(a.out,f'part{i}',simulate(data,policy='old',old=old))
        print('reference trace cached',i,flush=True)
        del data


def test(a):
    assert len(a.weights)==1
    lock=readjson(a.weights[0]/'settings.json')
    lock.update(test=a.test,paths=a.paths,models={p.name:digest(p) for p in a.weights[0].glob('*.npz')},
        old={p.name:digest(p) for p in a.old.glob('m8_r*.npz')},quadrature=128,actions_online=25,
        comparisons=['MM','price'],metrics=['risk_pp','conditional','effort'],
        confidence=1-.05/6,bootstrap=6000,seed_boot=78209)
    if a.contrast:
        lock['exploratory']={p.name:digest(p) for p in a.contrast.glob('*.npz')}
        lock['exploratory_settings']=readjson(a.contrast/'settings.json')
    write_json(a.out/'lock.json',lock)
    net=Net(a.weights[0])
    old=Price(SimpleNamespace(weights=a.old,seed=113),8)
    tags=['MM','price','joint','reset','recover']
    if a.contrast:
        contrast=Net(a.contrast)
        tags.append('contrast')
    for i in range(a.paths//8192):
        folder=a.out/f'part{i}'
        folder.mkdir()
        source=a.data/f'part{i}'
        data=inputs(source,a.test+i*1009)
        mm=verify_replay(data,source,'MM')
        record(folder,'MM',mm)
        if a.cache:
            assert readjson(a.cache/'sources.json')==lock['old']
            price=verify_replay(data,a.cache,f'part{i}')
        else:
            price=simulate(data,policy='old',old=old)
        record(folder,'price',price)
        j=simulate(data,net)
        record(folder,'joint',j)
        # Up to the first *reconstructed* alarm the actions are exactly the
        # same as in the cached policy. Only recompute the affected paths.
        for tag,parent in [('reset',j),('recover',price)]:
            mask=parent['peak8']>0
            part=data[0],data[1][mask],data[2][:,mask],data[3][mask]
            sub=simulate(part,net,tag,old)
            other={k:v.copy() for k,v in parent.items()}
            for k in other:other[k][mask]=sub[k]
            assert np.array_equal(other['peak8']>0,mask)
            record(folder,tag,other)
        if a.contrast:record(folder,'contrast',simulate(data,contrast))
        del data,part
        print('blind batch evaluated',i,flush=True)
    stats(a.out,join(a.out,tags))


def report(a):
    tags=['MM','price','joint','reset','recover']
    if (a.data/'part0'/'contrast.npz').exists():tags.append('contrast')
    out=join(a.data,tags)
    stats(a.out,out)
    from beam_peak_chart import plot
    plot(a,out)


def audit(a):
    # Reconstruct sensors by a zero-input path plus the impulse response of
    # the recorded controls. No feedback simulation or network evaluation.
    cfg=readjson(a.data/'lock.json')
    rows=[]
    totals=[]
    grids=[route(8,j).fine.reshape(-1,4) for j in range(3)]
    limit=np.full((3,16*8,4),np.inf)
    for j,h in enumerate(grids):limit[j,:len(h)]=h
    for i in range(cfg['paths']//8192):
        src=a.cache/f'part{i}'
        folder=a.data/f'part{i}'
        b,x,w,rid=inputs(src,cfg['test']+1009*i)
        n=len(x)
        impulse=np.zeros((64,16))
        mat=[]
        offset=np.empty((n,128,4))
        for l in range(128):
            x=x@b.Fs.T+w[l]
            offset[:,l]=x@b.C.T-limit[rid,l]
            impulse=b.Fs@impulse
            impulse[:,l//8]+=b.Ds
            mat.append(b.C@impulse)
        mat=np.vstack(mat)
        del x,w
        for file in sorted(folder.glob('*.npz')):
            r=read(file)
            assert np.array_equal(rid,r['route'])
            u=r['actions'][:,:16]
            assert np.abs(u).max()<=1.10+1.e-10 and not np.any(r['actions'][:,16:])
            assert np.all(u[np.arange(16)[None,:]>=r['steps'][:,None]]==0)
            sensor=offset+(u@mat.T).reshape(n,128,4)
            over=sensor.max(2).clip(min=0)
            d=over.max(1)
            first=over[np.arange(n),(over>0).argmax(1)]
            np.testing.assert_allclose(d,r['peak'],atol=1.e-11,rtol=0)
            np.testing.assert_allclose(first,r['first'],atol=1.e-11,rtol=0)
            np.testing.assert_array_equal(d>0,r['hit'])
            np.testing.assert_allclose(.009*np.square(u).sum(1),r['effort'],atol=1e-12)
            rows.append(dict(batch=i,method=file.stem,n=n,hits=int((d>0).sum()),
                    error=float(abs(d-r['peak']).max()),checks=int((over>0).sum()),
                    sum_area=float(np.square(over/.02).sum()/8)))
        print('verified impulse responses',i,flush=True)
    save(a.out/'checks.csv',rows)
    for tag in sorted(set(r['method'] for r in rows)):
        rr=[r for r in rows if r['method']==tag]
        n=sum(r['n'] for r in rr)
        checks=sum(r['checks'] for r in rr)
        hits=sum(r['hits'] for r in rr)
        totals.append(dict(method=tag,n=n,hits=hits,excess_checks_per_hit=checks/hits,
                          max_error=max(r['error'] for r in rr),mean_area=sum(r['sum_area'] for r in rr)/n))
    save(a.out/'audit.csv',totals)
