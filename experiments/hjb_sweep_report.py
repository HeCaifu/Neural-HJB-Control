"""Aggregate solver runs and plot scaling. Plotting only needs matplotlib."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

DIMS=[2,4,8,16,32,64]


def main(argv):
    parser=argparse.ArgumentParser()
    for s in ('raw','structured','out'):
        parser.add_argument('--'+s, type=Path, required=True)
    a=parser.parse_args(argv)
    a.out.mkdir(parents=True,exist_ok=False)
    inputs=[('state',a.raw/'evaluate/sweep.json'),('coefficient',a.structured/'evaluate/results.json'),
            ('changing',a.structured/'family/family.json'),('reuse',a.structured/'surrogate/surrogate.json')]
    groups={}
    for experiment,path in inputs:
        doc=json.loads(path.read_text())
        for r in doc['rows']:
            k=(experiment,r.get('profile','random256'),r['d'],r['method'])
            groups.setdefault(k,[]).append(r)
    cols=['vrel','grel','projected','v_mae','g_rmse','setup_s','query1_us','query64_us','query256_us','storage_bytes']
    means={}
    for key,rows in groups.items():
        record=dict(zip(('experiment','profile','dimension','method'),key))
        record['repeats']=len(rows)
        for col in cols:
            if col in rows[0]:
                vals=np.array([r[col] for r in rows])
                assert np.isfinite(vals).all()
                record[col]=vals.mean()
                record[col+'_sd']=vals.std(ddof=1) if len(vals)>1 else ''
        means[key]=record
    fields=list(dict.fromkeys(k for r in means.values() for k in r))
    with (a.out/'summary.csv').open('w',encoding='utf-8-sig',newline='') as out:
        w=csv.DictWriter(out,fieldnames=fields)
        w.writeheader()
        w.writerows(means.values())

    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib import font_manager
    font=next((f for f in ['Microsoft YaHei','PingFang SC','Noto Sans CJK SC','SimHei']
               if f in {a.name for a in font_manager.fontManager.ttflist}),'DejaVu Sans')
    plt.rcParams.update({'font.family':font,'axes.unicode_minus':False,
                         'font.size':10,'text.color':'#20334a','axes.labelcolor':'#20334a',
                         'ytick.color':'#45596c','xtick.color':'#45596c'})
    fig,axes=plt.subplots(2,2,figsize=(12.8,8.45))
    fig.subplots_adjust(left=.08,right=.973,bottom=.125,top=.79,hspace=.45,wspace=.19)
    fig.text(.045,.946,'随机 HJB 求解精度与成本',fontsize=20,weight='bold')
    fig.text(.046,.907,'耦合弹簧链    /    6 种状态维数    /    每维 2,048 个独立测试点    /    CPU 单线程',fontsize=11)
    items=[
        ('pinn','PINN','#c04b25','--','o'),('deeponet','DeepONet','#20649f','--','s'),
        ('struct_pinn','结构化 PINN','#c04b25','-','o'),
        ('struct_deeponet','结构化 DeepONet','#20649f','-','s'),
        ('Sobol1024','Sobol 1,024 点','#8055a7','-','^'),
        ('RK16','四阶 RK，16 步','#008369','-','D')]
    for index,(ax,(field,scale,title)) in enumerate(zip(axes.ravel(),[
            ('vrel',100,'值函数相对误差（%）'), ('grel',100,'完整梯度相对误差（%）'),
            ('setup_s',1000,'离线构建或训练时间（毫秒）'),('query256_us',1,'同一时刻 256 个状态的查询时间（微秒）')])):
        for meth,label,color,style,marker in items:
            phase='coefficient' if meth.startswith('struct_') else 'state'
            series=[means[phase,'flat',d,meth] for d in DIMS]
            yy=np.array([v[field] for v in series])*scale
            ax.plot(range(6), yy, label=label, lw=1.85, ls=style, color=color, marker=marker,
                    ms=5, mfc='white' if style=='--' else color)
        ax.set_yscale('log')
        ax.set_xticks(range(6),DIMS)
        ax.set_xlabel('状态维数')
        ax.set_title(title,loc='left',fontsize=12,pad=8,weight='bold')
        ax.grid(axis='y',which='major',color='#dfe7ed')
        ax.spines[['right','top']].set_visible(False)
        ax.spines[['left','bottom']].set_color('#ccd6df')
        ax.minorticks_off()
    fig.legend(*axes[0,0].get_legend_handles_labels(),ncol=6,frameon=False,loc='upper center',
               bbox_to_anchor=(.5,.893),columnspacing=1.65,handlelength=2.4,fontsize=10)
    fig.text(.046,.032,'纵轴为对数刻度，越低越好。固定强度下同时查询值与梯度。神经方法和 Sobol 取 3 次均值，RK 为确定性计算。',fontsize=10)
    fig.savefig(a.out/'scaling.png',dpi=150)
    plt.close(fig)
    rows=[]
    names=['pinn','deeponet','struct_pinn','struct_deeponet','RK4','RK16','RK64','Sobol64','Sobol1024',
           'FFT16','FFT32','FFT64','FFT128']
    labels=['PINN','DeepONet','结构化 PINN','结构化 DeepONet','四阶 RK 4 步','四阶 RK 16 步','四阶 RK 64 步',
            'Sobol 64 点','Sobol 1024 点','FFT 每轴 16 点','FFT 每轴 32 点','FFT 每轴 64 点','FFT 每轴 128 点']
    for d in DIMS:
        rows.extend([f'\n## {d} 维\n',
              '| 方法 | 值误差 % | 梯度误差 % | 速度方向误差 % | 离线毫秒 | 单次微秒 | 256 点微秒 | 驻留 KiB |',
              '|---|---:|---:|---:|---:|---:|---:|---:|'])
        for m,label in zip(names,labels):
            key=('coefficient' if m.startswith('struct_') else 'state','flat',d,m)
            if key not in means:
                continue
            r=means[key]
            rows.append(f"| {label} | {r['vrel']*100:.4g} | {r['grel']*100:.4g} | {r['projected']*100:.4g} | {r['setup_s']*1e3:.4g} | {r['query1_us']:.4g} | {r['query256_us']:.4g} | {r['storage_bytes']/1024:.4g} |")
    intro=('# 各维度结果表\n\n固定强度，三种误差为相对二范数。驻留量只含推理所需的主要数组或网络权重和缓冲区，不含进程、临时数组或训练优化器。'
           'Sobol 的部分积分位于查询阶段。FFT 只存八个测试时刻，其他方法可在任意时刻计算。'
           'RK 后的步数为整个时域的剖分数，均为四阶。详见[汇总数据](summary.csv)。\n')
    (a.out/'tables.md').write_text(intro+'\n'.join(rows)+'\n',encoding='utf8')


if __name__=='__main__':
    main(None)
