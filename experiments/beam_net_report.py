"""Conditional paired comparisons across identical test paths and training seeds."""
import csv
from beam_net_eval import (refdirs, beam, arguments, metadata, save, read, write_json,
                           np, hashlib, TEST_SEED, PATHS)


def ratio(row,name,numerator,denominator):
    den = denominator.mean()
    value = numerator.mean()/den
    infl = (numerator-value*denominator)/den
    se = infl.std(ddof=1)/np.sqrt(len(infl))
    row.update({name:100*value,name+'_lo':100*(value-1.96*se),name+'_hi':100*(value+1.96*se)})


def diff(row,name,x):
    se = x.std(ddof=1)/np.sqrt(len(x))
    row.update({name:x.mean(),name+'_lo':x.mean()-1.96*se,name+'_hi':x.mean()+1.96*se})


def plot(directory,summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','DejaVu Sans'],
                         'axes.unicode_minus':False,'font.size':10})
    fig,axes = plt.subplots(1,3,figsize=(12.8,5.5),gridspec_kw={'width_ratios':[1.16,1,1.08]})
    fig.subplots_adjust(left=.153,right=.973,top=.717,bottom=.196,wspace=.23)
    fig.text(.04,.915,'四维柔性梁    网络保留了多少网格 HJB 的成本收益？',size=16,weight='bold',color='#153650')
    fig.text(.04,.848,'每组 8,192 条共同扰动路径，网络取三个训练种子的均值。横线为配对 95% 区间。',color='#415e71')
    colors = {'value':'#0C7366','direct':'#bd591f','grid':'#28548b'}
    labels = ['值函数残差网络','直接策略网络','加密网格']
    fig.legend([Line2D([],[],lw=2,color=c,marker='o') for c in colors.values()],labels,
               loc='upper right',bbox_to_anchor=(.983,.964),frameon=False,ncol=3,columnspacing=1.1)
    y = np.arange(3)
    for j,(key,title) in enumerate([('retained','成本收益保留率（%）'),('hit_delta','越界率相对网格变化（百分点）'),
                                     ('p50_us','在线单次中位数（μs）')]):
        ax = axes[j]
        ax.axhspan(.51,1.49,color='#f2f6f8',zorder=0)
        for i,(method,color) in enumerate(colors.items()):
            data = [r for r in summary if r['method']==method]
            x = np.array([r[key] for r in data])
            err = None if j==2 else np.maximum(0,[r[key+'_hi']-r[key] for r in data])
            ax.errorbar(x,y+(i-1)*.22,xerr=err,fmt='o',capsize=3,color=color,ms=5.7,lw=1.5)
        if j==2:
            ax.set_xscale('log')
            ax.set_xlim(3,max(500,max(r[key] for r in summary)*1.25))
            ax.set_xticks([5,10,30,100,300],labels=['5','10','30','100','300'])
        else:
            ax.axvline([100,0][j],c='#587486',lw=1,ls='--')
        ax.set_title(title,fontsize=11,pad=10,color='#233f55',weight='bold')
        ax.set_ylim(2.5,-.5)
        ax.set_yticks(y,['弱扰动\n0.18 / 1.10','中等扰动\n0.36 / 1.10','强扰动、紧限幅\n0.60 / 0.35'] if j==0 else [])
        ax.grid(axis='x',color='#d2dce0',lw=.6)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=7,labelcolor='#294355')
    fig.text(.04,.067,'每行给出扰动强度 / 输入上限。以第一阶段原三种基线中的最低成本为起点，网格记作 100%。单线程 CPU，批量 1，时间用对数刻度。',color='#415e71',size=9.5)
    fig.savefig(directory/'overview.png',dpi=155)
    plt.close(fig)


def main(argv):
    args = arguments(argv)
    root = args.root
    ed = root/'evaluate'
    td = root/'timing'
    records = read(ed/'run.json')
    assert records['test_seed']==TEST_SEED
    with (ed/'runs.csv').open() as fh:
        runs = {(z['case'],z['method'],int(z['seed'])):z for z in csv.DictReader(fh)}
    meta = dict(**metadata(),seeds=args.seeds,paths=PATHS,seed=TEST_SEED,inputs={})
    def get(path):
        meta['inputs'][str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path) as f:
            return {k:f[k] for k in f.files}
    means,details,paired,per_seed = [],[],[],[]
    for case in args.cases:
        b = beam(case)
        gp,bp = refdirs(b)
        raw = {'grid':get(gp/'49.npz')}
        for name in ['lqr','det','gauss']:
            raw[name] = get(bp/(name+'.npz'))
        best = min(('lqr','det','gauss'),key=lambda m:raw[m]['cost'].mean())
        grid = raw['grid']
        gap = raw[best]['cost']-grid['cost']
        assert gap.mean()>0
        times = get(td/(case+'.npz'))
        for method in ('value','direct'):
            each = []
            for seed in args.seeds:
                tag = method+f'_{case}_{seed}'
                fn = root/method/f'{case}_{seed}.npz'
                assert hashlib.sha256(fn.read_bytes()).hexdigest()==records['models'][tag]
                obj = get(ed/(tag+'.npz'))
                each.append(obj)
                entry = dict(case=case,method=method,seed=seed,base=best)
                ratio(entry,'retained',raw[best]['cost']-obj['cost'],gap)
                diff(entry,'hit_delta',100*(obj['hit']-grid['hit']))
                per_seed.append(entry)
            raw[method] = {k:np.mean([q[k] for q in each],axis=0) for k in grid}
        for method,dat in raw.items():
            assert len(dat['cost'])==PATHS
            np.testing.assert_allclose(dat['cost'],sum(dat[k] for k in ['quad','penalty','terminal','effort']),atol=1e-12)
            row = dict(case=case,sigma=b.sig,cap=b.cap,method=method,base=best,
                       **{k:dat[k].mean() for k in grid})
            ratio(row,'retained',raw[best]['cost']-dat['cost'],gap)
            ratio(row,'excess',dat['cost']-grid['cost'],grid['cost'])
            diff(row,'hit_delta',100*(dat['hit']-grid['hit']))
            neural = method in ('value','direct')
            pooled = np.concatenate([times[f'{method}{s}_us'].ravel() for s in (args.seeds if neural else [''])])
            row['p50_us'],row['p95_us'] = np.percentile(pooled,[50,95])
            for key in ['train_s','value_rel','projected_rel','action_rel','V0_rel','action_unsat_rel','cost','hit','retained']:
                vals = []
                if neural and (method=='value' or key not in ('value_rel','projected_rel','V0_rel')):
                    if key=='retained':
                        vals = [r[key] for r in per_seed if r['case']==case and r['method']==method]
                    else:
                        vals = [float(runs[case,method,s][key]) for s in args.seeds]
                if key not in row:
                    row[key] = np.mean(vals) if vals else ''
                row[key+'_sd'] = np.std(vals,ddof=1) if len(vals)>1 else ''
            means.append(row)
            if method in ('grid','value','direct'):
                details.append(row)
                print(case,method,best,*[round(row[k],6) if row[k]!='' else '-' for k in
                      ['cost','hit','retained','retained_lo','retained_hi','excess','action_rel','projected_rel','p50_us','p95_us']])
            if neural:
                for ref in ('lqr','det','gauss','grid','direct'):
                    if method==ref:
                        continue
                    bas = raw[ref]
                    pair = dict(case=case,method=method,ref=ref)
                    for k in ('cost','fine'):
                        ratio(pair,k+'_saved',bas[k]-dat[k],bas[k])
                    diff(pair,'hit_reduction',100*(bas['hit']-dat['hit']))
                    paired.append(pair)
    args.out.mkdir(parents=True,exist_ok=False)
    save(args.out/'summary.csv',means)
    save(args.out/'paired.csv',paired)
    save(args.out/'seed_effects.csv',per_seed)
    write_json(args.out/'manifest.json',meta)
    plot(args.out,details)
