"""Export Chinese comparison figures and tables from measured CSV, no retraining."""
from pathlib import Path
import hashlib
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullLocator
from matplotlib.lines import Line2D

names={'pinn':'PINN','deeponet':'DeepONet','pinn_cached':'PINN 缓存','deeponet_cached':'DeepONet 缓存',
       'adj':'随机伴随','open':'分段开环','scalar':'矩阵与一维网格','grid':'二维网格',
       'bellman':'单步 Bellman','passive':'无控制值函数'}
cases={'B':'B    全节点限幅','C':'C    仅端点施力','BC':'B+C    端点施力并限幅'}
dims=[2,4,8,16,32,64]


def render(raw,out):
    data={(x['case'],x['profile'],x['method'],int(x['dim'])):x for x in raw}
    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,
                         'axes.spines.top':False,'axes.spines.right':False,'font.size':11})
    styles={'pinn':('#be4d16','o','-'),'deeponet':('#7542ae','s','--'),
            'adj':('#0866ac','D','-'),'scalar':('#0866ac','D','-'),'bellman':('#078172','^','-')}
    fig,axes=plt.subplots(3,3,figsize=(13,10))
    fig.subplots_adjust(left=.091,right=.98,top=.84,bottom=.108,wspace=.16,hspace=.24)
    fig.text(.042,.951,'随机 HJB 求解器   |   误差与单次查询成本',fontsize=20,weight='bold',color='#182b46')
    fig.text(.042,.913,'固定扰动强度，八个剩余时刻共 128 个状态。神经网络对三个训练种子取均值，纵轴为对数刻度。',color='#415a72')
    handles=[Line2D([],[],marker=m,color=c,ls=ls,lw=2,label=names[k] if k!='adj' else '随机伴随（B、B+C）或降维数值法（C）')
             for k,(c,m,ls) in styles.items() if k!='scalar']
    fig.legend(handles=handles,loc='upper left',bbox_to_anchor=(.035,.91),frameon=False,ncol=4,fontsize=11)
    for j,(case,title) in enumerate(cases.items()):
        for i,(key,label,scale,lims,ticks) in enumerate([
                ('vrel','值函数误差（%）',100,(.0004,32),[.001,.01,.1,1,10]),
                ('grel','梯度误差（%）',100,(.001,60),[.01,.1,1,10]),
                ('one_us','单点查询（微秒）',1,(8,2300),[10,30,100,300,1000])]):
            ax=axes[i,j]
            if not i:
                ax.set_title(title,fontweight='bold',pad=9,fontsize=13,color='#182b46')
            if not j:
                ax.set_ylabel(label,labelpad=8)
            ax.set_yscale('log')
            series=[scale*float(data[c,'flat',k,d][key]) for c in cases for d in dims
                    for k in ('pinn','deeponet','scalar' if c=='C' else 'adj','bellman')]
            ax.set_ylim(min(lims[0],.8*min(series)),max(lims[1],1.25*max(series)))
            ax.set_yticks(ticks)
            ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:g}'))
            ax.yaxis.set_minor_locator(NullLocator())
            ax.grid(axis='y',color='#dce5ec',lw=.8)
            ax.set_xticks(range(6),dims)
            ax.set_xlim(-.23,5.23)
            ax.tick_params(length=0,pad=4,labelsize=10,colors='#415a72',labelleft=not j)
            for edge in ('left','bottom'):
                ax.spines[edge].set_color('#c8d6e0')
            for k in ['pinn','deeponet','scalar' if case=='C' else 'adj','bellman']:
                c,m,ls=styles[k]
                vals=[scale*float(data[case,'flat',k,d][key]) for d in dims]
                assert min(vals)>0 and np.isfinite(vals).all(),(case,key,vals)
                ax.plot(range(6),vals,marker=m,color=c,ls=ls,lw=1.9,markersize=5,markerfacecolor='white',markeredgewidth=1.6)
            if i==2:
                ax.set_xlabel('状态维数')
    fig.text(.042,.018,'单点同时计算值与梯度。网络使用常规前向计算，缓存优化见数据表。单步 Bellman 在剩余时间内只做一次决策。',fontsize=10,color='#415a72')
    fig.savefig(out/'scaling.png',dpi=155)
    plt.close(fig)
    lines=['# B、C 和 B+C 的全部维度结果','',
           '固定强度与一次换曲线测试。每组共 128 个状态。误差为相对二范数乘以 100。神经网络为三个种子的均值，标准差在 [CSV](summary.csv) 中。第一列时间为训练或构表用时，后两列为值与梯度一起返回的时间。峰形曲线复用同一批 DeepONet 权重，训练只计一次。','',
           '力指代入 HJB 极小化公式所得的输入。无控制值函数一行以零输入的代价为近似值函数，再用它的梯度计算候选力。分段开环和单步 Bellman 都限制决策次数。各参考解的精度见[核验表](../eval/checks.csv)。','']
    for case,title in cases.items():
        for sig,label in [('flat','固定强度'),('peak','峰形曲线')]:
            lines+=['## '+title+' · '+label,'',
                 '| 维数 | 方法 | 值 % | 梯度 % | 有效方向 % | 力 % | 准备 s | 单点 μs | 同刻 16 点 μs |',
                 '|---:|:---|---:|---:|---:|---:|---:|---:|---:|']
            for d in dims:
                for name,cn in names.items():
                    row=data.get((case,sig,name,d))
                    if not row:
                        continue
                    cells=[str(d),cn]+[f'{100*float(row[key]):.4g}' for key in ('vrel','grel','zrel','urel')]
                    cells+=[f'{float(row[key]):.4g}' for key in ('setup_s','one_us','batch_us')]
                    lines+=['| '+' | '.join(cells)+' |']
            lines+=['']
    (out/'tables.md').write_text('\n'.join(lines),encoding='utf8')
    (out/'plot.json').write_text(json.dumps(dict(matplotlib=matplotlib.__version__,
        sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())),encoding='utf8')
