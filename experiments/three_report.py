"""Paired, pointwise descriptive intervals. Keep seed variability separate."""
from three_models import *


def read(path):
    with path.open(encoding='utf8') as f:
        return list(csv.DictReader(f))


def data(path):
    with np.load(path) as f:return {k:v for k,v in f.items()}


def run(a):
    cpu,gpu=a.cpu,a.gpu
    contrasts=[]
    levels=[]
    diagnostic={}
    times={}
    def check(base):
        meta=json.loads((base/'meta.json').read_text(encoding='utf8'))
        times[str(base)]=meta['elapsed_s']
        return meta
    def describe(tag,d,pairs):
        for k,v in d.items():
            assert np.isfinite(v).all() and v.min()>=0 and v.max()<=1
            levels.append(dict(group=tag,method=k,n=len(v),risk_percent=100*v.mean()))
        for l,r in pairs:
            z=100*(d[l]-d[r])
            val=z.mean()
            half=1.96*z.std(ddof=1)/np.sqrt(len(z))
            contrasts.append(dict(group=tag,left=l,right=r,n=len(z),diff_pp=val,
                lo_pp=val-half,hi_pp=val+half,lower=int((z<0).sum()),higher=int((z>0).sum())))
    for tag,net,plan in [('beam',gpu/'beam',cpu/'beammpc'),('replica',gpu/'replica',cpu/'replica')]:
        assert check(net)['test']==check(plan)['test']
        assert (net/'input.json').read_bytes()==(plan/'input.json').read_bytes()
        for k,z in data(net/'start.npz').items():
            np.testing.assert_allclose(z,data(plan/'start.npz')[k],atol=1.e-11)
        raw={}
        for base in [net,plan]:
            for row in read(base/'results.csv'):
                name=row['method']
                s=data(base/f'{name}.npz')
                assert s['hit'].mean()==float(row['hit'])
                assert np.abs(s['actions']).max()<=1.100001
                raw[name]=s
        d={k:v['hit'] for k,v in raw.items()}
        pairs=[('8','cov300'),('4','cov300'),('8','4'),('adaptive','random'),
               ('adaptive','8'),('8','fixed0'),('8','fixed2')]
        # No waiting. Each route has a full counterfactual replay with identical
        # noise and fixed 8D tension feedback. Only the route selector varies.
        fixed=np.stack([d[f'fixed{i}'] for i in range(3)],1)
        dec={}
        for k in ['4','8','cov300']:
            dec[k]=raw[k]['scores'][:,:3].argmin(1)
            d['select'+k]=fixed[np.arange(len(fixed)),dec[k]]
        diff=dec['4']!=dec['8']
        diagnostic[tag]=dict(disagreement=float(diff.mean()),count=int(diff.sum()),
            selector4=float(d['select4'][diff].mean()),selector8=float(d['select8'][diff].mean()),
            disagreement4_8_wait=float((raw['4']['wait']!=raw['8']['wait']).mean()),
            effort_ratio=float(raw['8']['effort'].mean()/raw['cov300']['effort'].mean()))
        pairs.extend([('select8','select4'),('select8','selectcov300')])
        if tag=='replica':
            np.testing.assert_array_equal(d['select8'],d['depart'])
            pairs.extend([('8','depart'),('depart','fixed0'),('same_road','fixed0'),
                          ('same_speed','fixed2'),('same_speed','cov300'),('same_speed','8')])
        describe(tag,d,pairs)
    ref=None
    for label in ['tray_v3','trayfit']:
        base=cpu/label
        check(base)
        rows=read(base/'risks.csv')
        values={k:np.array([float(r[k]) for r in rows]) for k in rows[0]}
        control=np.stack([values[k] for k in ['n','seed','optimal','mpc']])
        if ref is None:ref=control
        else:np.testing.assert_array_equal(ref,control)
        assert len(np.unique(values['seed']))==len(rows)
        for n in [0,3,4,5,8,-1]:
            ids=values['n']==n if n>0 else (values['n']!=4 if n==-1 else np.ones(len(rows),bool))
            d={k:values[k][ids] for k in ('optimal','mpc','open') if k in values}
            for kind in ['set','shuffled','ordered']:
                group=[v[ids] for k,v in values.items() if k.startswith(kind+'_')]
                if group:
                    assert len(group)==3
                    d[kind]=np.mean(group,axis=0)
                    diagnostic[f'{label}_{n}_{kind}']=[float(g.mean()) for g in group]
            pairs=[('mpc','optimal'),('set','mpc'),('set','optimal'),('set','shuffled')]
            if 'ordered' in d:pairs.extend([('set','ordered'),('open','optimal')])
            describe(f'{label}_{n}',d,pairs)
    d={}
    mark=None
    probes=[]
    for base in [cpu/'deck',cpu/'deckfit']:
        m=check(base)
        if mark is None:mark=m['test']
        assert m['test']==mark
        for row in read(base/'results.csv'):
            k=row['method']
            d[k]=data(base/(k+'.npz'))['hit']
            assert d[k].mean()==float(row['hit'])
        probes.extend(read(base/'probe.csv'))
    for k in ['uniform','edge','fit']:
        d[k]=np.mean([d[k+str(seed)] for seed in [113,227,331]],0)
        subset=[r for r in probes if r['method'].startswith(k)]
        diagnostic[k]={field:float(np.mean([float(r[field]) for r in subset])) for field in subset[0] if field!='method'}
    describe('deck',d,[('grid4','no_retry'),('grid2','grid4'),('grid2','threshold'),
                       ('edge','uniform'),('edge','grid2'),('fit','grid2'),('fit','threshold'),
                       ('fit','no_retry'),('fit','edge')]+[('edge'+str(s),'uniform'+str(s)) for s in [113,227,331]])
    save(a.out/'paired.csv',contrasts)
    save(a.out/'risk.csv',levels)
    write_json(a.out/'diagnostic.json',diagnostic)
    write_json(a.out/'runtime.json',times)
    print('risk rows',len(levels),'comparisons',len(contrasts))
