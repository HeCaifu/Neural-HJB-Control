"""Report paired estimates and convergence tests. No controller is re-fit."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from scipy.stats import norm
from beam_stage1 import Beam, SIGMAS, CAPS, write_json


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def save(path,rows):
    with path.open('w',newline='',encoding='utf8') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def compare(base,test):
    out = {}
    for k in ('cost','fine','hit','node_hit','peak','effort','penalty'):
        x,y = base[k],test[k]
        rel = k in ('cost','fine')
        scale = 100/x.mean() if rel else (100 if k in ('hit','node_hit') else 1)
        delta = (x-y).mean()*scale
        influence = (x-y)*scale
        if rel:
            influence -= delta*x/x.mean()
        se = influence.std(ddof=1)/np.sqrt(len(x))
        out.update({k:delta,k+'_se':se,k+'_lo':delta-1.96*se,k+'_hi':delta+1.96*se})
        if k in ('cost','hit'):
            z = norm.ppf(1-.05/(2*72))
            out[k+'_sim_lo'] = delta-z*se
            out[k+'_sim_hi'] = delta+z*se
    return out


def figure(out,rows):
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    mpl.rcParams.update({'font.sans-serif':['Microsoft YaHei','DejaVu Sans'],
                         'axes.unicode_minus':False,'font.size':10})
    colors = ['#246790','#BF5A27','#067362']
    labels = ['截断 LQR','确定性 MPC','高斯期望 MPC']
    methods = ['lqr','det','gauss']
    fig,axes = plt.subplots(2,2,figsize=(11.3,8.5),sharex='col')
    fig.subplots_adjust(top=.84,left=.132,right=.976,bottom=.122,hspace=.28,wspace=.14)
    fig.text(.036,.946,'网格 HJB 相对三种基线的闭环改善',size=18,weight='bold',color='#142e41')
    fig.text(.037,.908,'每组 8,192 条配对路径，16 次控制更新。正值表示 HJB 更好，横线为逐项 95% 置信区间。',color='#4a6478')
    fig.legend([Line2D([],[],marker='o',lw=1.7,color=c) for c in colors],labels,
               bbox_to_anchor=(.99,.995),loc='upper right',ncol=3,frameon=False,columnspacing=1)
    for r,d in enumerate([2,4]):
        for col,key in enumerate(['cost','hit']):
            ax = axes[r,col]
            for s in [0,2,4]:
                if s!=2:
                    ax.axhspan(s-.48,s+1.48,color='#f2f6f8',zorder=0)
            for i,m in enumerate(methods):
                subset = [z for z in rows if z['dim']==d and z['steps']==16 and z['baseline']==m]
                ax.errorbar([z[key] for z in subset],np.arange(6)+.21*(i-1),
                            xerr=[z[key+'_se']*1.96 for z in subset],capsize=2.5,
                            fmt='o',color=colors[i],ms=4.8,lw=1.55,zorder=3)
            ax.axvline(0,c='#566673',lw=1)
            ax.set_ylim(5.53,-.53)
            ax.set_yticks(range(6),[f'{s:.2f}   /   {a:.2f}' for s in SIGMAS for a in CAPS] if col==0 else [])
            ax.set_xlim((-3,39) if col==0 else (-13,30))
            ax.tick_params(length=0,pad=6,labelcolor='#284354',labelbottom=True)
            ax.grid(axis='x',color='#cad4dc',alpha=.6,lw=.6)
            ax.spines[:].set_visible(False)
            ax.set_title(f'{d} 维    '+('平均成本降幅（%）' if col==0 else '越界率降幅（百分点）'),
                         color='#21394f',loc='left',fontsize=12,pad=9,weight='bold')
    fig.text(.035,.048,'每行左侧为扰动强度 σ / 输入上限。越界指 128 个细时段的采样点中至少一次超出净空。',color='#4a6478')
    fig.savefig(out/'paired.png',dpi=155)
    plt.close(fig)


def main(argv):
    p = argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--root',type=Path,default=Path('results'))
    p.add_argument('--prefix',default='20261213_beam_stage1')
    a = p.parse_args(argv)
    cpu = a.root/'windows_ryzen7h260_cpu'
    gpu = a.root/'windows_rtx5060laptop_cuda128'
    rows,means,tests,temporal,rawfiles = [],[],[],[],{}
    raw16 = {}
    commands = {}
    def take(folder,tag):
        run = folder.parent
        commands[str(run)] = read(run/'run.json')['command']
        path = folder/(str(tag)+'.npz')
        rawfiles[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        meta = read(path.with_suffix('.json'))
        with np.load(path) as f:
            data = {k:f[k] for k in f.files}
        for k,arr in data.items():
            assert np.all(np.isfinite(arr)) and abs(arr.mean()-meta[k])<1e-10
        return data,meta
    for steps,paths,sub in [(16,8192,8),(32,2048,4)]:
        for d in [2,4]:
            suffix = f'_n{steps}_p{paths}'
            root = cpu/(a.prefix+suffix+(f'_d{d}' if steps==32 else '')+'_v1')
            grd = gpu/(a.prefix+suffix+f'_d{d}_v1')
            wide = gpu/(a.prefix+f'_wide_d{d}_v1')
            sizes = ([49,97,161] if d==2 else [25,37,49]) if steps==16 else ([97] if d==2 else [49])
            for sig in SIGMAS:
                for cap in CAPS:
                    tag = f'd{d}_s{sig:g}_c{cap:g}'
                    identifier = dict(steps=steps,dim=d,sigma=sig,cap=cap,paths=paths)
                    b = Beam(d,sig,cap,steps,sub)
                    noise = b.noise(8192,637219)[:,:paths]
                    model = read(root/tag/'model.json')
                    assert model==read(grd/tag/'model.json')
                    assert model['noise_hash']==hashlib.sha256(noise.tobytes()).hexdigest()
                    for k,v in b.info().items():
                        assert np.allclose(model[k],v,rtol=1e-12,atol=1e-12)
                    fine,ref = take(grd/tag,sizes[-1])
                    byname = {'hjb':(fine,ref)}
                    for m in ('lqr','det','gauss'):
                        dat,params = take(root/tag,m)
                        byname[m] = dat,params
                        rows.append(dict(**identifier,baseline=m,**compare(dat,fine)))
                    for m,(dat,params) in byname.items():
                        assert len(dat['cost'])==paths
                        gaps = [s['max_gap'] for s in params.get('solver',[])]
                        means.append(dict(**identifier,method=m,**{k:v.mean() for k,v in dat.items()},
                                          cost_se=dat['cost'].std(ddof=1)/np.sqrt(paths),
                                          V0=params.get('V0',''),outside=params.get('outside',''),
                                          max_gap=max(gaps) if gaps else '',elapsed=params['elapsed']))
                        if steps==16:
                            raw16[tag,m] = {k:v[:2048] for k,v in dat.items()}
                        else:
                            temporal.append(dict(**identifier,method=m,**compare(raw16[tag,m],dat)))
                    if steps==16:
                        assert read(wide/tag/'model.json')==model
                        pr = np.array(ref['probes'])
                        for where,n,kind in [(grd,j,'space') for j in sizes]+[(wide,sizes[-1],'wide')]:
                            dat,par = take(where/tag,n)
                            errors = np.linalg.norm(np.array(par['probes'])-pr,axis=0)/np.linalg.norm(pr,axis=0)
                            tests.append(dict(**identifier,n=n,kind=kind,V0=par['V0'],cost=par['cost'],
                                              hit=par['hit'],outside=par['outside'],
                                              V0_diff_pct=100*(par['V0']/ref['V0']-1),
                                              cost_diff_pct=100*(par['cost']/ref['cost']-1),
                                              hit_diff_pp=100*(par['hit']-ref['hit']),
                                              value_rel=errors[0],proj_rel=errors[1],u_rel=errors[2]))
    assert len(commands)==9 and len(rawfiles)==132
    a.out.mkdir(parents=True,exist_ok=False)
    for fname,table in [('means',means),('comparison',rows),('refinement',tests),('time_change',temporal)]:
        save(a.out/(fname+'.csv'),table)
    figure(a.out,rows)
    write_json(a.out/'manifest.json',dict(commands=commands,input_sha256=rawfiles,
               report_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               report_cmd=subprocess.list2cmdline([sys.executable,*sys.argv])))
    for z in rows:
        if z['baseline']=='gauss':
            print(z['steps'],z['dim'],z['sigma'],z['cap'],
                  'cost/hits',*[round(z[k],3) for k in ['cost','cost_lo','cost_hi','hit','hit_lo','hit_hi']])
