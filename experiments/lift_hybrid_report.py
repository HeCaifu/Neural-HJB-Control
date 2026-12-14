"""Paired results for the hybrid beam controllers, plus serial single-state timing."""
from lift_hybrid import (Plan, N, CASES, SEEDS, NEURAL, PLAIN, BLIND, ANALYTIC, beam, bounds, choice,
                         layers, np, torch, scipy, write_json)
from lift_preview import Preview
from pathlib import Path
from time import perf_counter_ns
import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
import matplotlib

KEYS = 'cost fine hit node_hit quad effort penalty terminal peak sat'.split()
PREVIEW = ['preview2', 'preview4']


def save(path, rows):
    with path.open('w', newline='', encoding='utf8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def paired(a, b):
    r = a['cost'].mean()/b['cost'].mean()
    influence = (a['cost']-r*b['cost'])*100/b['cost'].mean()
    hits = 100*(a['hit']-b['hit'])
    out = {}
    for name, delta, samples in [('cost_pct', 100*(r-1), influence), ('hit_pp', hits.mean(), hits)]:
        radius = 1.96*samples.std(ddof=1)/np.sqrt(len(samples))
        out.update({name:delta, name+'_lo':delta-radius, name+'_hi':delta+radius})
    return out


def extract(root, grid, case, mode, batch, nets):
    data = {}
    meta = read(root/batch/case/'meta.json')
    if batch == 'trial' and mode == 'nominal':
        tag = 'd4_s%g_c%g' % CASES[case]
        r = read(grid/'run.json')['results'][tag]
        assert r['noise_hash'] == meta['hash']
        with np.load(grid/(tag+'.npz')) as src:
            data['grid'] = {key:src[key] for key in KEYS}
    folders = [root/batch/case,root/('analytic_'+batch)/case]
    if batch == 'trial' and mode == 'limited':
        folders.append(root/'preview'/case)
    if case != 'mild' and mode == 'limited':
        folders.append(root/('blind_'+batch)/case)
    fix = root/'retry'/case
    if batch == 'validation' and fix.exists():
        folders.append(fix)
    grouped = {}
    for folder in folders:
        check = read(folder/'meta.json')
        assert all(check[field] == meta[field] for field in ('model','seed','hash','paths'))
        for name, digest in check['weights'].items():
            file, kind = name.split('.npz')
            assert hashlib.sha256((nets/kind/(file+'.npz')).read_bytes()).hexdigest() == digest
        for row in read(folder/'metrics.json'):
            if row['mode'] == mode:
                grouped[row['method'], row['seed']] = folder, row
    for (method, seed), (folder, row) in grouped.items():
        assert row['kkt'] <= 2.01e-8, row
        with np.load(folder/f'{mode}_{method}_{seed}.npz') as src:
            d = {key:src[key] for key in KEYS}
        assert all(len(x) == meta['paths'] and np.isfinite(x).all() for x in d.values())
        assert np.allclose(d['cost'],sum(d[key] for key in ('quad','effort','penalty','terminal')))
        data.setdefault(method, []).append(d)
    for method, values in data.items():
        if method == 'grid':
            continue
        seeds = SEEDS if method in NEURAL+PREVIEW+BLIND else [0]
        assert sorted(s for m,s in grouped if m==method) == seeds
        # Keep the original path as the sampling unit, even with three frozen networks.
        data[method] = {key:np.mean([v[key] for v in values],axis=0) for key in KEYS}
    return data


def report(args, folder):
    rows, pairs = [], []
    for case in CASES:
        for mode in ('nominal','limited'):
            batches = {'trial':extract(args.root,args.grid,case,mode,'trial',args.nets)}
            expected = PLAIN+NEURAL+ANALYTIC+(PREVIEW if mode=='limited' else ['grid'])
            if case != 'mild' and mode == 'limited':
                expected += BLIND
            assert set(batches['trial']) == set(expected)
            if case != 'mild' and mode=='limited':
                batches['validation'] = extract(args.root,args.grid,case,mode,'validation',args.nets)
                a,b = batches.values()
                assert read(args.root/'trial'/case/'meta.json')['seed'] != read(args.root/'validation'/case/'meta.json')['seed']
                batches['pooled'] = {m:{key:np.r_[a[m][key],b[m][key]] for key in KEYS} for m in b}
            for batch, data in batches.items():
                for m, d in data.items():
                    info = dict(case=case, mode=mode, batch=batch, method=m, paths=len(d['cost']))
                    rows.append({**info,**{key:val.mean() for key,val in d.items()}})
                    refs = ['one','det_16_lq','gauss_16_lq','cov_16_lq','direct','grid']
                    if m.endswith('_nn') and m not in BLIND:
                        refs.append(m[:-2]+'lq')
                        refs.append('blind_'+m)
                        refs.append(m[:-2]+'analytic')
                    if m in ANALYTIC:
                        refs.append(m.replace('analytic','lq'))
                    for ref in refs:
                        if ref != m and ref in data:
                            pairs.append({**info,'ref':ref,**paired(d,data[ref])})
    save(folder/'summary.csv',rows)
    save(folder/'paired.csv',pairs)


def bench(args, folder):
    results, checks, raw = [], [], {}
    for case in CASES:
        b = beam(case)
        x = b.simulate(b.noise(32,76123),lambda k,x:np.clip(-x@b.K[k],-b.cap,b.cap))['states']
        for mode in ('nominal','limited'):
            cap = bounds(b,mode)
            for method in PLAIN + NEURAL + ANALYTIC + (PREVIEW if mode=='limited' else []):
                times = []
                for seed in SEEDS if method in NEURAL+PREVIEW else [0]:
                    kind = 'direct' if method=='direct' else 'value'
                    net = layers(args.nets,case,seed,kind) if seed else None
                    if method in PREVIEW:
                        ctrl = Preview(b,net,cap,int(method[-1]))
                    else:
                        ctrl = choice(b,cap,method,net)
                    if hasattr(ctrl,'audit'):
                        ctrl.audit = False
                    if method == 'one':
                        err = 0.
                        for k in range(N):
                            plan = Plan(b,k,1,'gauss',cap,net)
                            u = plan.opt(x[k],audit=True)[:,0]
                            err = max(err,float(np.max(abs(u-ctrl(k,x[k])))))
                        checks.append(dict(case=case,mode=mode,seed=seed,max_abs_action=err))
                        assert err < 2e-5, checks[-1]
                    samples = []
                    for i in range(-2,args.bench):
                        for k in range(N):
                            state = x[k,max(i,0):max(i,0)+1]
                            tic = perf_counter_ns()
                            ctrl(k,state)
                            elapsed = perf_counter_ns()-tic
                            if i>=0:
                                samples.append(elapsed/1000)
                    raw[f'{case}_{mode}_{method}_{seed}'] = samples
                    times.extend(samples)
                results.append(dict(case=case,mode=mode,method=method,n=len(times),
                                    mean_us=np.mean(times),p50_us=np.median(times),p95_us=np.percentile(times,95)))
            print(case,mode,'ok',flush=True)
    save(folder/'timing.csv',results)
    save(folder/'equivalence.csv',checks)
    np.savez_compressed(folder/'timing.npz',**raw)


def chart(folder):
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.ticker import FormatStrFormatter
    plt.rcParams.update({'font.family':'Microsoft YaHei', 'axes.unicode_minus':False})
    ink = '#142e43'
    teal = '#007e73'
    orange = '#bb4b1b'
    navy = '#386188'
    items = [
        ('det_16_lq','确定性 MPC',navy),
        ('gauss_16_lq','高斯期望 MPC',navy),
        ('cov_16_lq','反馈协方差 MPC',navy),
        ('direct','直接策略网络',navy),
        ('one','神经 HJB 单步反馈',teal),
        ('gauss_2_lq','两步高斯 MPC ＋ 二次终端值',navy),
        ('gauss_2_analytic','两步高斯 MPC ＋ 解析风险估计',navy),
        ('gauss_2_nn','两步高斯 MPC ＋ 神经终端值',orange),
        ('gauss_4_nn','四步高斯 MPC ＋ 神经终端值',orange)]
    def select(name):
        with (folder/(name+'.csv')).open(encoding='utf8') as f:
            return {r['method']:r for r in csv.DictReader(f) if r['case']=='middle'
                    and r['mode']=='nominal' and r.get('batch','trial')=='trial'}
    metrics, timing = select('summary'), select('timing')
    fig, axes = plt.subplots(1,3,figsize=(13.2,6.55))
    fig.subplots_adjust(left=.234,right=.974,top=.746,bottom=.157,wspace=.19)
    fig.text(.034,.914,'四吊点柔性梁   /   成本、净空和计算时间的取舍',fontsize=18,weight='bold',color=ink)
    fig.text(.034,.844,'中等扰动，固定限幅。三列均为数值越小越好，竖虚线标出神经 HJB 单步反馈的结果。',fontsize=11,color='#48627a')
    columns = [
        ('期望总成本估计',metrics,'cost',1,(.04735,.05495),[.048,.050,.052,.054],'%.5f','%.3f'),
        ('至少一次越界的路径占比（%）',metrics,'hit',100,(21,50.5),[25,30,35,40,45],'%.2f','%.0f'),
        ('单步耗时中位数（微秒）',timing,'p50_us',1,(-12,1.27*max(float(timing[m]['p50_us']) for m,_,_ in items)),
         np.arange(0,1.2*max(float(timing[m]['p50_us']) for m,_,_ in items),100),'%.1f','%.0f')]
    y = np.arange(len(items))[::-1]
    for j,(ax,(title,src,key,scale,lim,ticks,fmt,tf)) in enumerate(zip(axes,columns)):
        ax.set_title(title,loc='left',fontsize=11,color=ink,pad=11,weight='bold')
        ax.set(xlim=lim,ylim=(-.55,len(items)-.45),xticks=ticks,yticks=y)
        ax.xaxis.set_major_formatter(FormatStrFormatter(tf))
        ax.set_yticklabels([t if j==0 else '' for _,t,_ in items])
        ax.tick_params(length=0,labelsize=10,pad=8,colors=ink)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.grid(axis='x',color='#e2e9ed',lw=.75)
        ax.axvline(float(src['one'][key])*scale,lw=1,ls='--',color=teal,alpha=.60)
        for i,(method,label,color) in enumerate(items):
            ax.axhspan(y[i]-.47,y[i]+.47,color=color if color!=navy else '#90a4ae',
                       alpha=.072 if color!=navy else .035,zorder=-1,lw=0)
            if j==0:
                ax.get_yticklabels()[i].set_color(color)
            value=float(src[method][key])*scale
            ax.plot(value,y[i],'o',ms=7,color=color)
            ax.annotate(fmt%value,(value,y[i]),xytext=(8,0),textcoords='offset points',
                        va='center',fontsize=9.6,color=color)
    fig.text(.034,.027,'每种方法共用 4,096 条扰动路径。前三行预测到任务终点。耗时在相同的单状态输入上测量，未计离线训练和初始化。',fontsize=10,color='#48627a')
    fig.savefig(folder/'tradeoff.png',dpi=135)
    plt.close(fig)


def main(argv):
    parser = argparse.ArgumentParser()
    for name in ('root','grid','nets'):
        parser.add_argument('--'+name, required=True, type=Path)
    parser.add_argument('--bench',default=32,type=int,choices=range(1,33))
    parser.add_argument('--name',default='report_v3')
    args = parser.parse_args(argv)
    folder = args.root/args.name
    folder.mkdir(exist_ok=False)
    write_json(folder/'meta.json',dict(command=subprocess.list2cmdline(['python',*sys.argv]),
               cpu=platform.processor(),os=platform.platform(),python=sys.version,numpy=np.__version__,
               scipy=scipy.__version__,torch=torch.__version__,threads=torch.get_num_threads(),
               matplotlib=matplotlib.__version__,
               timing_seed=76123,training_seeds=SEEDS,timing_paths=args.bench,
               sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in Path(__file__).parent.glob('lift_*.py')}))
    report(args,folder)
    bench(args,folder)
    chart(folder)
