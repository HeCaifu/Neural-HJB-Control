"""Calibration on old disturbances. A sealed mixture selects a controller before each trip."""
from beam_four import *
from scipy.optimize import linprog
from scipy.special import ndtri
from itertools import combinations
import csv
from collections import defaultdict

def parts(tag):
    m,i,j=tag.split('-')
    return m,int(i),int(j)

@lru_cache(None)
def recovery(r):
    return bs.regulator(bs.beam(r),800.,.5)

def dispatch(q,j,r,k,x,m):
    if not j or m[0]==0:return q.action(r,k,x,m)
    if j==2:return np.zeros(1)
    K,b=recovery(r)
    return np.clip(np.rint((b[k]-x[:,:8]@K[k])*12/1.1),-12,12)*1.1/12

def recalc(data,d,j):
    # With no low-order alarm the solution is identical for every action.
    if j==0:return d
    b,x,w,rid=data
    sel=np.flatnonzero(d['peak8']>0)
    ids=[sel[rid[sel]==r] for r in range(3)]
    class Switch:
        def action(self,r,k,x,m):
            u=d['actions'][ids[r],k].copy()
            idx=m>0
            if j==2:u[idx]=0
            else:
                K,off=recovery(r)
                u[idx]=np.rint((off[k]-x[idx,:8]@K[k])*12/1.1).clip(-12,12)*1.1/12
            return u
    res=simulate((b,x[sel],w[:,sel],rid[sel]),Switch())
    out={k:v.copy() for k,v in d.items()}
    for key in res:out[key][sel]=res[key]
    return out

def tail(q):
    return dict(hit=q['hit'],peak=q['peak'],effort=q['effort'],deep=(q['peak']>.04).astype(float))

def summ(q):
    p=q['hit'].mean()
    return dict(success=100*(1-p),risk=p,cond=q['peak'].mean()/p,
          mean_peak=q['peak'].mean(),K=q['effort'].mean(),tail=100*q['deep'].mean())

def mix(d,weights):
    return {key:sum(w*d[tag][key] for tag,w in weights.items()) for key in ('hit','peak','effort','deep')}

def solve(rows,group,exact=False,budget=.08,peak=.022):
    # Each group has unit probability. Exact matching uses the same hit and unconditional
    # mean peak. Conditional peaks then coincide without averaging ratios.
    cand=[r for r in rows if r['method'] in group]
    B=np.array([[float(r['method']==m) for r in cand] for m in group])
    p,q,k=[np.array([r[key] for r in cand]) for key in ('risk','mean_peak','K')]
    A=list(B)
    b=[1.]*len(group)
    if exact:
        for r in B[1:]:
            A.extend([(r-B[0])*p*100,(r-B[0])*q*10000])
            b.extend([0.,0.])
    # Guard against numerical tolerance leaking into reported constraints.
    I=np.vstack([B*p*100,B*(q-peak*p)*10000])
    h=[100*budget]*len(group)+[0.]*len(group)
    def lp(c):
        return linprog(c,A_ub=I,b_ub=h,A_eq=A,b_eq=b,method='highs')
    if exact:
        for col in [p*100,q*10000]:
            t=lp(-col*B[0])
            if not t.success:return {}
            A.append(col*B[0])
            b.append(-t.fun)
    sol=lp(k*100)
    if not sol.success:return {}
    return {m:{r['tag']:float(w) for r,w in zip(cand,sol.x) if w>1.e-8 and r['method']==m} for m in group}

def sha(a,chosen):
    files=[PROTOCOL,Path('theory/beam_four_supplement.md'),bs.CU,
           Path(__file__).with_name('beam_four.cu')]
    for m,i in chosen:
        if m=='value':files.extend(neural_file(a.root,i).glob('*.npz'))
        if m=='policy':files.extend((a.root/'policy').glob('r*.npz'))
        if m in ('spline','dense'):files.extend((a.root/m).glob(f'c{i}_r*.npz'))
    return {str(f):digest(f) for f in files}

def lock(a):
    data=inputs(bs.BASE/'part0',CAL)
    rows=[]
    traces={}
    hashes={}
    for m in METHODS+['dense']:
        for i,c in enumerate(COEFS):
            p=a.root/'cal'/m/f'c{i}.npz'
            d=read(p)
            hashes[str(p)]=digest(p)
            np.testing.assert_array_equal(d['route'],data[-1])
            for j in range(3):
                tag=f'{m}-{i}-{j}'
                traces[tag]=tail(recalc(data,d,j))
                rows.append(dict(tag=tag,method=m,i=i,first=c[0],rho=c[2],rec=j,**summ(traces[tag])))
    save(a.out/'candidates.csv',rows)
    raw=[r for r in rows if r['rec']==0]
    det={}
    plans={}
    for kind,opts in [('base',raw),('recovery',rows)]:
        winners={}
        for m in METHODS:
            candidates=[r for r in opts if r['method']==m and r['risk']<=.08 and r['cond']<=.022]
            if kind=='base':
                if candidates:det[m]=min(candidates,key=lambda r:r['K'])['tag']
                else:det[m]=min((r for r in raw if r['method']==m),key=lambda r:max(r['risk']/.08,r['cond']/.022))['tag']
            winners.update(solve(opts,[m]))
        plans[kind]=winners
        matched=solve(opts,METHODS,True)
        plans[kind+'_match']=matched
        if not matched:
            for m in ('mpc','policy','spline'):
                plans[kind+'_pair_'+m]=solve(opts,['value',m],True)
    expanded=METHODS[:3]+['dense']
    for name,opts in [('dense_base',raw),('dense_recovery',rows)]:
        plans[name]={'dense':solve(opts,['dense']).get('dense',{})}
        if not plans[name]['dense']:plans[name]={}
        plans[name+'_match']=solve(opts,expanded,True)
        if not plans[name+'_match']:
            plans[name+'_trio']=solve(opts,expanded[:3],True)
    if not plans['dense_base']:
        det['dense']=min([r for r in raw if r['method']=='dense'],key=lambda r:max(r['risk']/.08,r['cond']/.022))['tag']
    plans['single']={m:{tag:1.} for m,tag in det.items()}
    table=[]
    for label,pl in plans.items():
        for m,ww in pl.items():
            assert abs(sum(ww.values())-1)<1.e-6
            table.append(dict(plan=label,method=m,weights=str(ww),**summ(mix(traces,ww))))
            print(label,m,ww,*[round(table[-1][k],6) for k in ('success','cond','K')],flush=True)
    chosen=sorted(set(parts(tag)[:2] for p in plans.values() for w in p.values() for tag in w))
    hashes.update(sha(a,chosen))
    save(a.out/'calibration.csv',table)
    write_json(a.out/'lock.json',dict(plans=plans,models=chosen,hashes=hashes,n=len(data[1]),
            seeds=[TEST+1009*i for i in range(NTEST)],cal=CAL))

def loadlock(a):
    p=a.root/'lock'/'lock.json'
    obj=readjson(p)
    for fn,h in obj['hashes'].items():
        assert digest(Path(fn))==h,fn
    return obj

def test(a):
    lock=loadlock(a)
    write_json(a.out/'selection.json',dict(sha=digest(a.root/'lock'/'lock.json')))
    (a.root/'holdout').mkdir(exist_ok=True)
    from concurrent.futures import ThreadPoolExecutor
    pool=ThreadPoolExecutor(max_workers=1)
    tasks=[pool.submit(prepare,a,p) for p in range(NTEST)]
    # The entry computation runs on CPU alongside GPU replays.
    ctrl={(m,i):controller(a.root,m,i) for m,i in lock['models']}
    for part in range(NTEST):
        dst=a.out/f'part{part}'
        dst.mkdir(exist_ok=True)
        tasks[part].result()
        data=data_for(a,part)
        for (m,i),obj in ctrl.items():
            t=time.perf_counter()
            if (dst/f'{m}-{i}-0.npz').exists():
                d=verify_replay(data,dst,f'{m}-{i}-0')
            else:d=simulate(data,obj)
            record(dst,f'{m}-{i}-0',d)
            for j in [1,2]:
                if any(f'{m}-{i}-{j}' in pl.get(m,{}) for pl in lock['plans'].values()):
                    res=recalc(data,d,j)
                    record(dst,f'{m}-{i}-{j}',res)
            print('test batch',part,m,i,len(data[1]),round(time.perf_counter()-t,1),flush=True)
        del data
    pool.shutdown()

def audit(a):
    lock=loadlock(a)
    assert readjson(a.root/'test'/'selection.json')['sha']==digest(a.root/'lock'/'lock.json')
    rows=[]
    b8=bs.beam(0)
    bounds=np.full((3,128,4),np.inf)
    for i in range(3):
        b=bs.beam(i)
        bounds[i,:8*b.N]=b.fine.reshape(-1,4)
    for part in range(NTEST):
        b,x,w,rid=data_for(a,part)
        impulse=np.zeros((64,16))
        z=np.empty((len(x),128,4))
        z8=np.empty_like(z)
        M,M8=[],[]
        for l in range(128):
            x=x@b.Fs.T+w[l]
            z[:,l]=x@b.C.T-bounds[rid,l]
            z8[:,l]=x[:,:8]@b8.C.T-bounds[rid,l]
            impulse=b.Fs@impulse
            impulse[:,l//8]+=b.Ds
            M.append(b.C@impulse)
            M8.append(b8.C@impulse[:8])
        for path in sorted((a.root/'test'/f'part{part}').glob('*.npz')):
            raw=read(path)
            u=raw['actions'][:,:16]
            assert np.max(np.abs(u))<=1.100001 and not raw['actions'][:,16:].any()
            assert not u[np.arange(16)[None,:]>=raw['steps'][:,None]].any()
            assert np.max(abs(u*12/1.1-np.rint(u*12/1.1)))<2e-5
            np.testing.assert_array_equal(rid,raw['route'])
            peak=np.maximum((z+(u@np.vstack(M).T).reshape(z.shape)).max((1,2)),0)
            m=np.maximum((z8+(u@np.vstack(M8).T).reshape(z8.shape)).max((1,2)),0)
            np.testing.assert_allclose(peak,raw['peak'],rtol=0,atol=1e-11)
            np.testing.assert_allclose(m,raw['peak8'],rtol=0,atol=1e-11)
            np.testing.assert_array_equal(peak>0,raw['hit'])
            np.testing.assert_allclose(.009*(u*u).sum(1),raw['effort'],atol=1e-12)
            rows.append(dict(part=part,tag=path.stem,n=len(x),max_error=max(abs(peak-raw['peak'])),
                err8=max(abs(m-raw['peak8'])),sha256=digest(path)))
        del x,w,z,z8
    save(a.out/'audit.csv',rows)
    print('verified',len(rows),max(r['max_error'] for r in rows))



def time_states(a):
    # Sample real decision requests, including post-alarm calls, from one fixed calibration controller.
    b,x,w,rid=inputs(bs.BASE/'part0',CAL)
    u=read(a.root/'cal/mpc/c4.npz')['actions']
    b=bs.beam(0)
    x=x[:,:8].copy()
    m=np.zeros(len(x))
    obs=[]
    for k in range(16):
        edges=np.full((3,8,4),np.inf)
        for r,(_,n) in enumerate(PROFILES):
            if k<n:
                ids=np.flatnonzero(rid==r)
                obs.append(np.column_stack([rid[ids],np.full(len(ids),k),x[ids],m[ids]]))
                edges[r]=bs.beam(r).fine[k].reshape(8,4)
        for j in range(8):
            x=x@b.Fs.T+u[:,k,None]*b.Ds+w[k*8+j,:,:8]
            m=np.maximum(m,(x@b.C.T-edges[rid,j]).max(1))
    rng=np.random.default_rng(151007)
    states=np.vstack(obs)
    return states[rng.choice(len(states),512,replace=False)]

def weighted_percentiles(values,weights):
    idx=np.argsort(values)
    c=np.cumsum(weights[idx])
    return values[idx[np.searchsorted(c,c[-1]*np.array([.50,.95,.99]))]]

def timing(a):
    import gc
    lock=loadlock(a)
    obs=time_states(a)
    rng=np.random.default_rng(125463)
    names={t for pl in lock['plans'].values() for w in pl.values() for t in w}
    alltags=sorted(names|{f'{m}-{i}-0' for m in METHODS+['dense'] for i in range(7)})
    def requests():
        for v in obs:
            yield int(v[0]),int(v[1]),v[2:10].reshape(1,8).copy(),v[10:].copy()
    batch=list(requests())
    times={tag:np.zeros(512 if tag in names else 96) for tag in alltags}
    returned={tag:np.zeros_like(times[tag]) for tag in alltags}
    ctrls={(m,i):controller(a.root,m,i) for m in METHODS+['dense'] for i in range(7)}
    prepared=[]
    for tag in alltags:
        m,i,j=parts(tag)
        q=ctrls[m,i]
        for job in batch[:8]:dispatch(q,j,*job)
        prepared.append((q,j,times[tag],returned[tag]))
    torch.cuda.synchronize()
    gc.disable()
    try:
        for l,job in enumerate(batch):
            for idx in rng.permutation(len(alltags)):
                q,j,z,ret=prepared[idx]
                if l>=len(z):continue
                t=time.perf_counter_ns()
                u=dispatch(q,j,*job)
                z[l]=(time.perf_counter_ns()-t)*.001
                ret[l]=float(u[0])
    finally:gc.enable()
    assert all(np.isfinite(v).all() and np.max(abs(v))<=1.100001 for v in returned.values())
    record(a.out,'latency',times)
    record(a.out,'requests',dict(states=obs,**returned))
    rows=[]
    def add(plan,m,w):
        z=np.concatenate([times[tag] for tag in w])
        p=np.concatenate([np.full(len(times[tag]),val/len(times[tag])) for tag,val in w.items()])
        p50,p95,p99=weighted_percentiles(z,p)
        rows.append(dict(plan=plan,method=m,p50_us=p50,p95_us=p95,p99_us=p99,
                         mean_us=z@p,n=min(len(times[tag]) for tag in w)))
    for tag in alltags:add('component',tag,{tag:1.})
    for label,pl in lock['plans'].items():
        for m,w in pl.items():add(label,m,w)
    save(a.out/'summary.csv',rows)
    for row in rows:
        if row['plan'] in ('base','dense_recovery_match','single'):
            print(row,flush=True)

def estimates(q):
    h=q['hit']
    p=q['peak']
    k=q['effort']
    return dict(success=(100*(1-h.mean()),-100*h),cond=(p.mean()/h.mean(),(p-h*(p.mean()/h.mean()))/h.mean()),
            mean_peak=(p.mean(),p),K=(k.mean(),k),tail=(100*q['deep'].mean(),100*q['deep']))

def interval(v,d,z):
    se=d.std(ddof=1)/np.sqrt(len(d))
    return [v-z*se,v+z*se]

def report(a):
    lock=loadlock(a)
    d={}
    for path in (a.root/'test/part0').glob('*.npz'):
        tag=path.stem
        parts_=[tail(read(a.root/'test'/f'part{i}'/path.name)) for i in range(NTEST)]
        d[tag]={key:np.concatenate([p[key] for p in parts_]) for key in parts_[0]}
    by_batch=[]
    for i in range(NTEST):
        raw={path.stem:tail(read(path)) for path in (a.root/'test'/f'part{i}').glob('*.npz')}
        for label,plan in lock['plans'].items():
            for method,weights in plan.items():
                q=mix(raw,weights)
                by_batch.append(dict(batch=i,seed=TEST+1009*i,plan=label,method=method,n=len(q['hit']),**summ(q)))
    save(a.out/'per_batch.csv',by_batch)
    rows,paired=[],[]
    merged={}
    for label,plan in lock['plans'].items():
        vals={m:mix(d,w) for m,w in plan.items()}
        merged[label]=vals
        for m,q in vals.items():
            n=len(q['hit'])
            row=dict(plan=label,method=m,n=n)
            for metric,(v,z) in estimates(q).items():
                lo,hi=interval(v,z,1.96)
                row.update({metric:v,metric+'_lo':lo,metric+'_hi':hi})
            rows.append(row)
            if label in ('base','single','dense_recovery_match','dense_base','recovery_pair_policy','recovery_pair_mpc'):
                print(label,m,'S,cond,K',round(row['success'],4),round(row['cond'],6),round(row['K'],6))
    # All comparisons in a row are on the same exogenous disturbances.
    for label,vals in merged.items():
        if label in ('base','recovery'):
            vals={**vals,**merged.get('dense_'+label,{})}
        if 'value' not in vals:continue
        v=estimates(vals['value'])
        for ref,q in vals.items():
            if ref=='value':continue
            other=estimates(q)
            for metric,(x,dx) in v.items():
                y,dy=other[metric]
                if metric=='K':
                    # Positive saving is favorable for the value controller.
                    effect=100*(1-x/y)
                    infl=100*((x/y)*dy-dx)/y
                    metric='K_saved_pct'
                else:effect,infl=x-y,dx-dy
                lo,hi=interval(effect,infl,1.96)
                lo9,hi9=interval(effect,infl,ndtri(1-.05/(2*9)))
                paired.append(dict(plan=label,reference=ref,metric=metric,diff=effect,
                          lo=lo,hi=hi,lo9=lo9,hi9=hi9))
    save(a.out/'summary.csv',rows)
    save(a.out/'paired.csv',paired)
    save(a.out/'component.csv',[dict(tag=k,**summ(v)) for k,v in sorted(d.items())])
    hashes={str(p):digest(p) for p in (a.root/'test').glob('part*/*.npz')}
    write_json(a.out/'hashes.json',hashes)
    from beam_four_plot import plot
    plot(a,rows,paired)

@torch.no_grad()
def check(a):
    # Re-evaluate the GPU plans pathwise from the physical increments, in double precision.
    rng=np.random.default_rng(61325)
    rows=[]
    for i,(alpha,beta,rho,_) in enumerate(COEFS):
        ctrl=control_mpc(i)
        for r,k in [(0,0),(1,6),(2,13)]:
            b=bs.beam(r)
            G,_=bs.regulator(b,150.,.5)
            h=b.N-k
            par,w,_,_=ctrl.banks[r,k]
            x=rng.normal(0,.25,(4,8))
            mem=np.array([0.,0.,.004,.03])
            v=rng.normal(0,.32,(4,5,h))
            v[:,:,0]=rng.choice(U,(4,5))
            q=ctrl.kernel(vec(x),vec(mem),vec(v),par,w,False).cpu().numpy()
            z=x[:,None,None]
            peak=mem[:,None,None]
            noise=bs.innovations(k,h,512)
            loss=0.
            distances=[]
            for l in range(h):
                u=v[:,:,l,None]
                if l:
                    unscaled=(u-z@G[k+l])*12/1.1
                    distances.append(np.abs(np.abs(unscaled.clip(-12,12)-np.rint(unscaled.clip(-12,12)))-.5))
                    u=np.round(unscaled).clip(-12,12)*(1.1/12)
                loss=loss+.009*rho*u*u
                for j in range(8):
                    z=z@b.Fs.T+u[...,None]*b.Ds+noise[:,64*l+8*j:64*l+8*j+8]
                    peak=np.maximum(peak,(z@b.C.T-b.fine[k+l,4*j:4*j+4]).max(-1))
            def f(p):return alpha*(p>0)+p/.02+beta*(p/.02)**2
            target=np.mean(loss+f(peak)-f(mem[:,None,None]),2)
            err=np.max(abs(target-q)/(1+abs(target)))
            changed=(q.argmin(1)!=target.argmin(1)).sum()
            assert changed==0
            if err>=2e-5:
                # Localize every discrepant plan to individual forecasts and test rounding ties.
                for ix,iy in zip(*np.nonzero(abs(target-q)/(1+abs(target))>=2.e-5)):
                    cpu=(loss+f(peak)-f(mem[:,None,None]))[ix,iy]
                    xx,mm,vv=vec(x[ix:ix+1]),vec(mem[ix:ix+1]),vec(v[ix:ix+1,iy:iy+1])
                    gpu=torch.stack([ctrl.kernel(xx,mm,vv,par,w[:,g:g+1].expand(-1,128).contiguous(),False)
                                     for g in range(512)]).flatten().cpu().numpy()
                    ids=np.where(abs(cpu-gpu)>.001*(1+abs(cpu)))[0]
                    nearest=np.stack(distances)[:,ix,iy]
                    dist=nearest[:,ids].min(0)
                    assert len(ids)>0 and max(dist)<.0001
                    np.testing.assert_allclose(gpu.mean(),q[ix,iy],rtol=1.e-5)
                    item=dict(coef=i,route=r,k=k,state=int(ix),plan=int(iy),individuals=ids.tolist(),
                             closest_half_step=dist.tolist(),cpu_choice=int(target[ix].argmin()),
                             gpu_choice=int(q[ix].argmin()),cpu_score=float(target[ix,iy]),gpu_score=float(q[ix,iy]))
                    print(item,flush=True)
                    write_json(a.out/f'rounding_{i}_{r}_{k}_{ix}_{iy}.json',item)
            rows.append(dict(method='mpc',i=i,r=r,k=k,n=q.size,error=err,changed=int(changed)))
        for m in ['spline','dense','policy']:
            obj=controller(a.root,m,i)
            for r,k in [(0,0),(1,6),(2,13)]:
                x=rng.normal(0,.21,(32,8))
                mem=np.zeros(32)
                mem[::3]=rng.uniform(.002,.04,len(mem[::3]))
                u=obj.action(r,k,x,mem)
                if m=='policy':
                    W,t,L,d,M,e,K,off=[vec(q[k]) for q in obj.layers[r]]
                    y=vec(x)
                    z=channel(y/.36,vec(mem[:,None]))
                    h=torch.nn.functional.silu(torch.nn.functional.silu(z@W+t)@L+d)
                    v=bs.project((h@M+e).ravel()+off-y@K).cpu().numpy()
                    err=np.max(abs(v-u))
                else:
                    step=obj.step[r]
                    ref=Joint.choose(step,k,vec(x),vec(mem),obj.layers[r][k+1]).cpu().numpy()
                    got=step.choose(k,vec(x),vec(mem),obj.layers[r][k+1]).cpu().numpy()
                    err=np.max(abs(ref[:,0]-got[:,0])/(1+np.abs(ref[:,0])))
                    v=ref[:,1]
                assert err<.0003
                rows.append(dict(method=m,i=i,r=r,k=k,n=len(x),error=err,changed=int((abs(v-u)>1e-5).sum())))
    save(a.out/'checks.csv',rows)
    for m in ['mpc','policy','spline','dense']:
        a1=[p for p in rows if p['method']==m]
        print(m,max(p['error'] for p in a1),sum(p['changed'] for p in a1),flush=True)

def crosscheck(a):
    """Descriptive supplement. All six pairs, no new simulations or model selection."""
    lock=loadlock(a)
    for path,h in readjson(a.root/'report'/'hashes.json').items():
        assert digest(Path(path))==h
    rows=[]
    peaks=[]
    key='dense_recovery_match'
    vals={}
    for label,plan in lock['plans'].items():
        for method,w in plan.items():
            dists=[]
            probs=[]
            h,y,e=0.,0.,0.
            for tag,weight in w.items():
                data=[read(a.root/'test'/f'part{i}'/f'{tag}.npz') for i in range(NTEST)]
                peak=np.concatenate([v['peak'] for v in data])
                dists.append(peak)
                probs.append(np.full(peak.shape,weight/len(peak)))
                h=h+weight*(peak>0)
                y=y+weight*peak
                e=e+weight*np.concatenate([.009*(v['actions']**2).sum(axis=1) for v in data])
            d=np.concatenate(dists)
            q=np.concatenate(probs)
            assert abs(d@q-y.mean())<1e-10
            pcts=[50,90,95,97.5,99,99.5,99.9]
            v=np.quantile(d,np.array(pcts)/100,weights=q,method='inverted_cdf')
            peaks.append(dict(plan=label,method=method,**{f'p{p}':t for p,t in zip(pcts,v)},
                **{f'above_{t:g}_pct':100*q[d>t].sum() for t in [0,.01,.02,.03,.04,.05,.06,.08,.1]}))
            if label==key:
                # First column is the full estimate. Other columns omit one paired path each.
                def jack_mean(x):
                    return np.r_[x.mean(),(x.sum()-x)/(len(x)-1)]
                p=jack_mean(h)
                vals[method]=np.array([100*(1-p),jack_mean(y)/p,jack_mean(e)])
    with (a.root/'report'/'paired.csv').open(encoding='utf8') as f:
        old={(r['reference'],r['metric']):r for r in csv.DictReader(f) if r['plan']==key}
    for i,j in combinations(['value','policy','mpc','dense'],2):
        si,ci,ki=vals[i]
        sj,cj,kj=vals[j]
        eq=True
        for metric,v,b in [('success',si-sj,.5),('cond',ci-cj,.002),('K_saved_pct',100*(1-ki/kj),None)]:
            n=len(v)-1
            x=v[0]
            se=v[1:].std()*np.sqrt(n-1)
            d=ndtri(1-.05/36)*se
            if i=='value':
                r=old[j,metric]
                # Delete-one and delta standard errors differ at order 1/n.
                np.testing.assert_allclose(x,float(r['diff']),rtol=0,atol=1.e-10)
                np.testing.assert_allclose(ndtri(1-.05/18)*se,x-float(r['lo9']),rtol=1.e-3,atol=0)
            if b is not None:
                eq=eq and (abs(x)+d<b)
            rows.append(dict(first=i,second=j,metric=metric,diff=x,lo18=x-d,hi18=x+d))
        print(i,j,'risk_equivalence_18',bool(eq),'K_saved_pct',round(x,4))
    save(a.out/'peaks.csv',peaks)
    save(a.out/'six_pairs.csv',rows)
