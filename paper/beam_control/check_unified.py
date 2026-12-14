"""Recalculate every new table from saved outcomes. No fit or calibration."""
from pathlib import Path
import json,csv,shutil,math
from statistics import NormalDist
import numpy as np
P=Path(__file__).resolve().parent
D=P/'data'
U=P/'unified'
repo=(P.parents[1]/'experiments/compare.py').exists() and P.parent.name=='paper'
R=P.parents[1] if repo else P
log=R/'results/windows_ryzen7h260_cpu/20261213_beam_logloss_n16_w80_i1000_v1' if repo else P/'logloss'
dims=R/'results/windows_ryzen7h260_cpu/20261213_beam_logdims_w80_i400_v2' if repo else P/'logdims'
hy=R/'results/windows_ryzen7h260_cpu/20261213_beam_loghybrid_p4096_v1/trial/middle' if repo else P/'loghybrid'
U.mkdir(exist_ok=True)
seeds=[113,227,331]
mean=lambda a:np.mean(a,axis=0)
def write(name,rows):
    with (U/name).open('w',encoding='utf8',newline='') as f:
        z=csv.DictWriter(f,list(rows[0]))
        z.writeheader()
        z.writerows(rows)
def read(p):
    with p.open(encoding='utf8') as f:return list(csv.DictReader(f))
def get(p,k):
    with np.load(p,allow_pickle=False) as z:return z[k]
def pair(x,y):
    # y is the denominator and reference cost.
    return 100*(1-x.mean()/y.mean())
stats=[row for row in read(D/'stats.csv') if row['method']!='neural']
old=np.load(D/'paired_inputs.npz')
pairs=[]
for case in ['mild','middle','tight']:
    nn={k:mean([get(log/case/f'paths_{s}.npz',k) for s in seeds]) for k in
            ['cost','hit','effort','quad','penalty','terminal','node_hit']}
    assert len(nn['hit'])==8192
    row=dict(case=case,method='neural',success=100*(1-nn['hit'].mean()),
             **{k:v.mean() for k,v in nn.items() if k!='hit'})
    stats.append(row)
    for ref in ['lqr','det','gauss','cov','grid']:
        J=old[f'{case}_{ref}_cost']
        diff=100*(old[f'{case}_{ref}_hit']-nn['hit'])
        ratio=nn['cost'].mean()/J.mean()
        r=dict(case=case,reference=ref)
        for key,est,x in [('success',diff.mean(),diff),('saving',100*(1-ratio),100*(ratio*J-nn['cost'])/J.mean())]:
            half=NormalDist().inv_cdf(1-.05/60)*x.std(ddof=1)/math.sqrt(len(x))
            r[key]=est
            r[key+'_lo']=est-half
            r[key+'_hi']=est+half
        assert (int(r['success_lo']>0)-int(r['success_hi']<0))==dict(lqr=1,det=1,gauss=-1,cov=-1,grid=0)[ref]
        pairs.append(r)
    if case=='middle':
        gauss=next(r for r in stats if r['case']==case and r['method']=='gauss')
        print('4D',row)
        print('components',[(k,row[k]-float(gauss[k])) for k in ['quad','effort','penalty','terminal','cost']])
        print('vs grid',pairs[-1])
write('stats.csv',stats)
write('pairs.csv',pairs)
shutil.copyfile(log/'trace_log.csv',U/'trace_log.csv')
t=read(U/'trace_log.csv')
assert [int(j['index']) for j in t if float(j['log_value'])>0]==[85,86,87]
assert max(float(j['gauss']) for j in t)<0
assert abs(get(log/'middle/paths_113.npz','peak')[6216]-float(t[86]['log_value']))<1.e-10
original=np.load(D/'bounds_inputs.npz')
drows=[]
costs={}
for d in [4,8,16,32,64]:
    for m in ['neural','cov']:
        vals={k:mean([get(dims/'primary'/f'd{d}_s{s}.npz',k) for s in seeds])
                 if m=='neural' else original[f'cov{d}_{k}'] for k in ('hit','cost','effort','peak')}
        costs[f'{m}{d}']=vals['cost']
        drows.append(dict(dim=d,method=m,cost=vals['cost'].mean(),success=100*(1-vals['hit'].mean())))
write('dimensions.csv',drows)
print('dimensions',drows[::2],pair(costs['neural8'],costs['neural4']),pair(costs['neural64'],costs['neural8']))
costs.update({k:original[k+'_cost'] for k in ('lqr','gauss_16_lq')})
lower=mean([get(dims/f'seed{s}/dual.npz','lower') for s in seeds])
assert len(lower)==4096 and np.all(lower<=costs['neural64']+1.e-11)
z=NormalDist().inv_cdf(1-.05/(2*len(costs)))
rows=[]
for name,J in costs.items():
    def metrics(c):
        r=c.mean()/J.mean()
        return 100*(1-r),100*(c-r*J).std(ddof=1)/64/J.mean()
    a,sa=metrics(costs['neural64'])
    b,sb=metrics(lower)
    r=dict(method=name,achieved=a,ceiling=b,low=max(0,a-z*sa),high=b+z*sb)
    if name in ['lqr','gauss_16_lq','cov64']:print('64D',r)
    rows.append(r)
write('bound64.csv',rows)
hybrid=[]
for m in ['cov_16_lq','one','gauss_2_nn']:
    paths=[hy/f'nominal_{m}_{s}.npz' for s in ([0] if m=='cov_16_lq' else seeds)]
    hit,cost,effort=[mean([get(p,k) for p in paths]) for k in ['hit','cost','effort']]
    if m=='cov_16_lq':
        # Compare to the same rolling solver. The grid-certificate benchmark has
        # a distinct numerical implementation and lives in bounds_inputs.npz.
        baseline=P/'unified'/'matched_cov.npz'
        if repo:
            v=R/'results/windows_ryzen7h260_cpu/20261213_lift_hybrid_n16_v1/trial/middle'
            assert json.loads((v/'meta.json').read_text())['hash']==json.loads((hy/'meta.json').read_text())['hash']
            np.savez_compressed(baseline,cost=get(v/'nominal_cov_16_lq_0.npz','cost'))
        np.testing.assert_array_equal(cost,get(baseline,'cost'))
        base=cost
    tm=np.concatenate([get(p,'lat_us') for p in paths])
    assert len(tm)==512*len(paths)
    hybrid.append(dict(method=m,success=100*(1-hit.mean()),cost=cost.mean(),effort=effort.mean(),
                       saving=pair(cost,base),median=np.median(tm),p95=np.percentile(tm,95)))
print('hybrid',hybrid)
write('hybrid.csv',hybrid)

# Section 6.1. Reconstruct the original six-condition family, including the
# four baselines used to choose the simultaneous coverage in the grid study.
cpu=R/'results/windows_ryzen7h260_cpu'
def meta(p):
    return json.loads(p.read_text(encoding='utf8'))
def interval(a,b,z):
    assert a.shape==b.shape==(4096,)
    ratio=a.mean()/b.mean()
    est=100*(1-ratio)
    linear=100*(ratio*b-a)/b.mean()
    half=z*linear.std(ddof=1)/math.sqrt(len(a))
    return est,est-half,est+half,linear

cases=U/'grid6_inputs.npz'
if repo:
    cert=cpu/'20261213_lift_cert_s16_p4096_v1'
    grid=meta(cert/'tight33/run.json')
    cov=meta(cert/'cov/run.json')
    assert grid['seed']==cov['seed']==964703 and grid['n']==33
    data={}
    for tag,info in sorted(grid['results'].items()):
        cd=cert/'mpc'/tag
        assert info['noise_hash']==cov['results'][tag]['noise_hash']==meta(cd/'model.json')['noise_hash']
        for key in ('cost','dual_lower'):
            data[tag+'_'+key]=get(cert/'tight33'/(tag+'.npz'),key)
        data[tag+'_cov']=get(cert/'cov'/(tag+'.npz'),'cost')
        for key in ('lqr','det','gauss'):
            data[tag+'_'+key]=get(cd/(key+'.npz'),'cost')
    np.savez_compressed(cases,**data)
grid_rows=[]
z24=NormalDist().inv_cdf(1-.05/48)
with np.load(cases,allow_pickle=False) as data:
    for sigma in (.18,.36,.60):
        for cap in (.35,1.10):
            prefix=f'd4_s{sigma:g}_c{cap:g}_'
            feasible,lower4=data[prefix+'cost'],data[prefix+'dual_lower']
            assert np.all(lower4<=feasible+1.e-9)
            for ref in ('lqr','det','gauss','cov'):
                J=data[prefix+ref]
                a,lo,_,_=interval(feasible,J,z24)
                b,_,hi,_=interval(lower4,J,z24)
                grid_rows.append(dict(sigma=sigma,cap=cap,base=ref,paths=len(J),achieved=a,
                                      ceiling=b,low=max(0,lo),high=hi,comparisons=24))
                if (sigma,cap)==(.36,1.10):
                    for x,key in ((J,ref+'_cost_4'),(feasible,'grid_cost_4'),(lower4,'dual4')):
                        np.testing.assert_allclose(x,original[key],rtol=1e-12,atol=1e-12)
if repo:
    lookup={(float(r['sigma']),float(r['cap']),r['base']):r
            for r in read(cert/'report/paired.csv') if r['steps']=='16'}
    for r in grid_rows:
        v=lookup[r['sigma'],r['cap'],r['base']]
        assert abs(r['high']-float(v['ideal_family_upper_pct']))<1.e-9
        assert abs(r['low']-max(0,float(v['ideal_family_lower_pct'])))<1.e-9
write('bounds4_six.csv',grid_rows)
for r in grid_rows:
    if r['base']=='cov' or (r['sigma'],r['cap'])==(.36,1.10):
        print('4D',r)

# Table 5 uses the same full plant at every feedback dimension. Compare costs
# on the same disturbance paths; the three training seeds are not extra paths.
series=[]
for d in (4,8,16,32,64):
    a,b=costs[f'neural{d}'],costs[f'cov{d}']
    saving,_,_,linear=interval(a,b,1.)
    if d==4:
        start,influence=saving,linear
    series.append(dict(dim=d,saving_pct=saving,neural_from4=pair(a,costs['neural4']),
                       cov_from4=pair(b,costs['cov4']),neural_from8=pair(a,costs['neural8']),
                       cov_from8=pair(b,costs['cov8'])))
# One exploratory endpoint contrast, in percentage points.
delta=saving-start
half=NormalDist().inv_cdf(.975)*(linear-influence).std(ddof=1)/64
write('dimension_savings.csv',series)
write('dimension_change.csv',[dict(change_pp=delta,low=delta-half,high=delta+half)])
print('Savings',series,'Endpoint contrast:',delta,delta-half,delta+half)

# Fixed window comparisons. Preserve the earlier timing batch (B1) and
# verify the overlap of all non-timing outputs before computing new contrasts.
term=cpu/'20261214_beam_loghybrid_terminals_p4096_v1/trial/middle' if repo else P/'terminals'
prior,current=meta(hy/'meta.json'),meta(term/'meta.json')
for key in ('weights','sources','hash','seed','paths','case','model','timing_seed',
            'python','numpy','scipy','torch','torch_threads'):
    assert prior[key]==current[key],key
assert current['seed']==964703 and current['paths']==4096
for seed in seeds:
    fname=f'nominal_gauss_2_nn_{seed}.npz'
    with np.load(hy/fname) as old_nn, np.load(term/fname) as new_nn:
        for key in old_nn.files:
            if key!='lat_us':
                np.testing.assert_array_equal(old_nn[key],new_nn[key])
rows,contrasts=[],[]
z8=NormalDist().inv_cdf(1-.05/16)
for mode in ('gauss_2','cov_4'):
    vals={}
    for tail in ('lq','nn','analytic'):
        files=[term/f'nominal_{mode}_{tail}_{s}.npz' for s in (seeds if tail=='nn' else [0])]
        h,c,e=[mean([get(t,k) for t in files]) for k in ('hit','cost','effort')]
        assert h.shape==c.shape==(4096,)
        vals[tail]=(h,c)
        tm=np.concatenate([get(t,'lat_us') for t in files])
        rows.append(dict(mode=mode,tail=tail,paths=len(h),success=100*(1-h.mean()),
                         cost=c.mean(),effort=e.mean(),median_us=np.median(tm)))
    hn,cn=vals['nn']
    for ref in ('lq','analytic'):
        hr,cr=vals[ref]
        gain=100*(hr-hn)
        half=z8*gain.std(ddof=1)/64
        save,lo,hi,_=interval(cn,cr,z8)
        contrasts.append(dict(mode=mode,ref=ref,success_pp=gain.mean(),
                              success_low=gain.mean()-half,success_high=gain.mean()+half,
                              saving_pct=save,saving_low=lo,saving_high=hi))
write('terminals.csv',rows)
write('terminal_pairs.csv',contrasts)
print('Terminal controls',rows)
print('Paired effects',contrasts)
print('Tables 1, 4, 4a, 5, 6a, B1 / Figures 2 and 3 recomputed.')
