"""Replay the held-out confirmation to distinguish first excess from later peak."""
from beam_modes import ModalBeam, Beam, N, metadata, write_json, R
from beam_stage2 import SEEDS
from lift_limits import clearance_matrix
from beam_findings import read, sha, save_csv, compare
from pathlib import Path
import numpy as np
import argparse
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt


def chart(rows,folder):
    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False})
    ink='#163549'
    blue='#456387'
    teal='#00766e'
    orange='#a44920'
    styles=[(4,'cov4','反馈协方差 MPC · 4 维',blue),
            (4,'priced4','神经 HJB · 4 维',teal),
            (64,'cov64','反馈协方差 MPC · 64 维',blue),
            (64,'cov8','反馈协方差 MPC · 8 维',blue),
            (64,'priced4','神经 HJB · 4 维',teal),
            (64,'priced8','神经 HJB · 8 维',teal),
            (64,'priced64','神经 HJB · 64 维',teal)]
    fig,axes=plt.subplots(1,3,figsize=(12.4,5.55))
    fig.subplots_adjust(left=.232,right=.972,top=.743,bottom=.165,wspace=.18)
    fig.text(.025,.91,'柔性梁过窄段   /   固定参数后的独立测试',weight='bold',fontsize=18,color=ink)
    fig.text(.025,.833,'每个仿真对象使用 8,192 条路径。神经 HJB 加入了在线用力惩罚。各列均为越小越好。',fontsize=11,color='#35556b')
    for c,(ax,key,title,scale,cap) in enumerate(zip(axes,['rate','effort','peak_failed'],
        ['越界率（%）','控制用力成本','越界轨迹平均峰值'],[100,1,1],[9.7,.081,.052])):
        ax.set_title(title,loc='left',pad=9,color=ink,fontsize=11,weight='bold')
        ax.set(xlim=(0,cap),ylim=(-.55,7.55),yticks=[])
        ax.tick_params(length=0,colors=ink,pad=6,labelsize=9)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.grid(axis='x',alpha=.22)
        ax.axhline(5.0,color='#9fb5c3',lw=.9)
        if not c:
            ax.text(-.85,7.25,'4 维梁',transform=ax.get_yaxis_transform(),fontsize=10,color=ink,weight='bold')
            ax.text(-.85,4.46,'64 维梁',transform=ax.get_yaxis_transform(),fontsize=10,color=ink,weight='bold')
        for (plant,method,label,color),y in zip(styles,[6.4,5.6,3.72,2.85,1.98,1.11,.24]):
            val=next(r[key] for r in rows if r['plant']==plant and r['method']==method)*scale
            if not c:
                ax.text(-.045,y,label,ha='right',va='center',transform=ax.get_yaxis_transform(),fontsize=9.7,color=color)
            ax.barh(y,val,height=.40,color=color if c!=2 else orange,alpha=.9)
            ax.annotate(('%.2f' if c==0 else '%.4f')%val,(val,y),xytext=(5,0),
                        textcoords='offset points',va='center',fontsize=9.3,color=ink)
    fig.text(.025,.034,'维数指控制器使用的状态数。峰值按已越界轨迹统计，包含首次越界后继续运行的影响。用力和峰值均为归一化量。',fontsize=9.7,color=ink)
    fig.savefig(folder/'confirmation.png',dpi=140)
    plt.close(fig)


def main(argv):
    p=argparse.ArgumentParser()
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(argv)
    a.out.mkdir(exist_ok=False,parents=True)
    ref=read(a.run)
    rows,pairs=[],[]
    for d,methods in [(4,['cov4','priced4']),(64,['cov8','cov64','priced4','priced8','priced64'])]:
        b=ModalBeam(d) if d==64 else Beam(4,.36,1.1,N,8)
        n=ref['n']
        z=b.noise(n,ref['test'])
        assert sha(z)==ref['hashes'][str(d)]
        M,e=clearance_matrix(b,z)
        del z
        outcomes={}
        for method in methods:
            raw=[]
            for suffix in ([''] if method.startswith('cov') else ['_'+str(s) for s in SEEDS]):
                with np.load(a.run/f'{d}_{method}{suffix}.npz') as f:
                    u=f['actions'].T
                    over=(e+u@M.T).reshape(n,-1,4).max(2).clip(min=0)
                    hit=(over>0).any(1)
                    peak=over.max(1)
                    np.testing.assert_array_equal(hit,f['hit'])
                    np.testing.assert_allclose(peak,f['peak'],atol=1e-10)
                    first=(over>0).argmax(1)
                    count=np.where(hit,first+1,N*b.sub)
                    effort=np.cumsum(np.repeat(u*u,b.sub,axis=1),axis=1)*(.5*b.h*R/b.sub)
                    np.testing.assert_allclose(effort[:,-1],f['effort'],atol=1e-10)
                    raw.append(dict(hit=f['hit'],cost=f['cost'],effort=f['effort'],peak=peak,
                                    first=over[np.arange(n),first],stopped=effort[np.arange(n),count-1]))
            r={k:np.mean([q[k] for q in raw],axis=0) for k in raw[0]}
            outcomes[method]=r
            rows.append(dict(plant=d,method=method,rate=r['hit'].mean(),effort=r['effort'].mean(),
                             stopped=r['stopped'].mean(),first_failed=r['first'].sum()/r['hit'].sum(),
                             peak_failed=r['peak'].sum()/r['hit'].sum(),peak_all=r['peak'].mean(),
                             cost=r['cost'].mean()))
        for key,v in outcomes.items():
            if key.startswith('priced'):
                base=outcomes[f'cov{d}']
                pairs.append(dict(plant=d,method=key,**compare(dict(v,effort=v['stopped']),dict(base,effort=base['stopped']))))
    save_csv(a.out/'severity.csv',rows)
    save_csv(a.out/'stopped.csv',pairs)
    write_json(a.out/'run.json',dict(**metadata(),matplotlib=matplotlib.__version__,seed=ref['test'],n=ref['n']))
    chart(rows,a.out)
