"""Numbers and empirical peak exceedance, from the frozen test only."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from three_models import write_json,save


def plot(a,data):
    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':10})
    ink='#19354A'
    gray='#46657A'
    styles=[('MM','全程 MPC','#456A8E'),('price','旧神经反馈','#B15B28'),('joint','联合目标','#00786E')]
    n=len(data['MM']['hit'])
    fig=plt.figure(figsize=(11.6,6.6),facecolor='#ffffff')
    fig.text(.048,.921,'柔性载荷过窄段    /    越界次数、越界深度与用力',color=ink,weight='bold',size=17)
    fig.text(.048,.867,f'{n:,} 条配对测试路径，三组使用相同的入口选路、巡航速度和扰动。上排三项均为越低越好。',color=gray,size=10.5)
    spec=fig.add_gridspec(2,6,left=.15,right=.967,bottom=.179,top=.768,hspace=.68,wspace=.98,height_ratios=[.67,1])
    for j,title in enumerate(['至少越界一次（%）','越界路径平均峰值','平均张力调节代价']):
        ax=fig.add_subplot(spec[0,2*j:2*j+2])
        ax.set_title(title,loc='left',fontsize=11,color=ink,weight='bold',pad=6)
        values=[]
        for k,label,col in styles:
            r=data[k]
            values.append([r['hit'].mean()*100,r['peak'].sum()/r['hit'].sum(),r['effort'].mean()][j])
        mx=max(values)
        for i,((k,label,col),v) in enumerate(zip(styles,values)):
            y=2-i
            ax.barh(y,v,color=col,height=.48)
            s=f'{v:.2f}' if not j else f'{v:.5f}'
            ax.annotate(s,(v,y),xytext=(5,0),textcoords='offset points',va='center',color=col,size=10)
            if j==0:
                ax.text(-.05,y,label,ha='right',va='center',transform=ax.get_yaxis_transform(),color=col,size=10)
        ax.set_xlim(0,mx*1.44)
        ax.set_ylim(-.45,2.45)
        ax.set_axis_off()
    for j,title in enumerate(['全体路径中超过该深度的比例（%）','已越界路径中超过该深度的比例（%）']):
        ax=fig.add_subplot(spec[1,3*j:3*j+3])
        ax.set_title(title,loc='left',fontsize=11,color=ink,weight='bold',pad=9)
        for k,label,col in styles:
            p=data[k]['peak']
            if j:p=p[p>0]
            x=np.linspace(0,.105,501)
            y=100*(1-np.searchsorted(np.sort(p),x,side='right')/len(p))
            ax.plot(x,y,color=col,label=label,linewidth=2.1 if k=='joint' else 1.6)
        ax.grid(axis='y',alpha=.25)
        ax.set(xlim=(0,.105),xlabel='超限深度（归一化位移）')
        ax.set_ylim(bottom=0)
        ax.tick_params(labelsize=9,length=2,colors=gray)
        ax.spines[['top','right']].set_visible(False)
        ax.spines[['left','bottom']].set_color('#b5c5cb')
        if not j:ax.legend(loc='upper right',frameon=False,fontsize=9,labelcolor=ink)
    fig.text(.048,.042,'按每个控制周期的 8 个监测点统计，每条路径取最大超限量。曲线横轴仅展示 0 至 0.105，均值包含全部样本。',color=gray,size=9.5)
    fig.savefig(a.out/'peak_comparison.png',dpi=160)
    plt.close(fig)
    write_json(a.out/'chart.json',dict(matplotlib=matplotlib.__version__,n=n))
    curves=[]
    for k,r in data.items():
        for d in np.arange(0,.201,.001):
            count=(r['peak']>d).sum()
            curves.append(dict(method=k,threshold=d,all_fraction=count/len(r['peak']),conditional_fraction=count/r['hit'].sum()))
    save(a.out/'curves.csv',curves)
