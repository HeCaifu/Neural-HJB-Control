"""Calibration tradeoffs and holdout outcomes, read only from the locked run."""
import csv
import numpy as np

def load(path):
    with path.open(encoding='utf8') as f:
        return list(csv.DictReader(f))

def plot(a,rows,paired):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter
    plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','DejaVu Sans'],
        'axes.unicode_minus':False,'font.size':10,'text.color':'#20364b',
        'axes.labelcolor':'#20364b','xtick.color':'#365169','ytick.color':'#365169'})
    colors={'mpc':'#3457a4','value':'#08786c','policy':'#ca5a1f','spline':'#725594','dense':'#9891b2'}
    names={'mpc':'随机 MPC','value':'神经 HJB','policy':'直接策略','spline':'固定样条','dense':'加密样条'}
    def style(ax):
        ax.grid(True,linewidth=.6,color='#dfe6eb')
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=5)
        ax.set_axisbelow(True)
    def legend(fig,ms):
        fig.legend(handles=[Line2D([],[],color=colors[m],marker='o',lw=2,label=names[m]) for m in ms],
            ncol=len(ms),loc='upper right',bbox_to_anchor=(.97,.96),frameon=False,columnspacing=1.25)
    cal=load(a.root/'lock/candidates.csv')
    timing=load(a.root/'timing/summary.csv')
    times={r['method']:float(r['p50_us']) for r in timing if r['plan']=='component'}
    fig,axs=plt.subplots(1,3,figsize=(14.5,5.4))
    fig.subplots_adjust(left=.055,right=.976,top=.724,bottom=.218,wspace=.29)
    fig.text(.035,.89,'四吊点柔性梁    校准路径上的取舍',size=16,weight='bold')
    fig.text(.035,.81,'每种方法用相同的 8,190 条扰动路径。实线连接首次越界权重为 1 的五组结果，空心点为权重 0.1 的两组结果。',size=10.5)
    legend(fig,colors)
    for j,ax in enumerate(axs):
        style(ax)
        for m,c in colors.items():
            for group in (1,.1):
                z=[r for r in cal if int(r['rec'])==0 and r['method']==m and float(r['first'])==group]
                x=np.array([float(r['success']) for r in z])
                if j==0:y=[float(r['K']) for r in z]
                if j==1:y=[times[r['tag']]/1000 for r in z]
                if j==2:
                    x=100-x
                    y=[float(r['cond']) for r in z]
                ax.plot(x,y,ls='-' if group==1 else 'none',marker='o',ms=5,lw=1.5,color=c,
                    markerfacecolor=c if group==1 else 'white',markeredgewidth=1.2)
        if j==1:
            ax.set_yscale('log')
            ax.yaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:g}'))
        if j==2:ax.axhline(.022,color='#748597',ls='--',lw=1)
        ax.axvline(8 if j==2 else 92,color='#748597',ls='--',lw=1)
        ax.set_title(['张力调节代价 K','单步中位耗时（毫秒，对数刻度）','越界后的平均峰值'][j],pad=12,weight='bold',size=11)
        ax.set_xlabel('越界率（%）' if j==2 else '成功率（%）',labelpad=8)
    fig.text(.035,.05,'虚线标示 92% 成功率和 0.022 条件峰值。横轴表示每组控制器实际达到的水平，连线仅展示调参顺序。此图不包含报警后切换。',size=9.5)
    fig.savefig(a.out/'tradeoffs.png',dpi=145)
    plt.close(fig)
    table={r['method']:r for r in rows if r['plan'] in ('base','dense_base')}
    plan={m:r['plan'] for m,r in table.items()}
    for r in rows:
        if r['plan']=='single' and r['method'] not in table:
            table[r['method']]=r
            plan[r['method']]='single'
    fig,axs=plt.subplots(1,4,figsize=(14.0,5.0))
    fig.subplots_adjust(left=.135,right=.978,top=.699,bottom=.174,wspace=.23)
    fig.text(.03,.89,'四吊点柔性梁    冻结控制器后的新路径复核',size=16,weight='bold')
    fig.text(.03,.79,'校准时要求成功率至少 92%，越界后平均峰值至多 0.022。短横线为逐项配对样本上的均值 95% 区间，计时另报中位数。',size=10)
    for j,(ax,key,title) in enumerate(zip(axs,['success','cond','K','time'],['成功率（%）','越界后平均峰值','张力调节代价 K','在线单步（毫秒）'])):
        style(ax)
        if j<=1:ax.axvline([92,.022][j],ls='--',lw=1,color='#687a8b')
        vals=[]
        for i,(m,c) in enumerate(colors.items()):
            r=table[m]
            if key=='time':
                x=next(float(t['p50_us'])/1000 for t in timing if t['method']==m and t['plan']==plan[m])
                err=None
            else:x=r[key];err=r[key+'_hi']-x
            ax.errorbar(x,i,xerr=err,color=c,marker='o',ms=6,capsize=3,lw=1.6,mfc='white' if plan[m]=='single' else c)
            vals.append(x)
        ax.set_ylim(4.6,-.6)
        ax.set_yticks(range(5),[names[m]+(' *' if plan[m]=='single' else '') for m in colors] if j==0 else [])
        if j==3:
            ax.set_xscale('log')
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:g}'))
        ax.set_title(title,pad=10,weight='bold',size=11)
        ax.margins(x=.18)
        ax.tick_params(axis='x',labelsize=9)
    fig.text(.03,.045,'* 表示校准时没有满足双门槛的配置，仅列出最接近要求的单一候选。加密样条为补充检验。耗时轴为对数刻度。',size=9.5)
    fig.savefig(a.out/'results.png',dpi=145)
    plt.close(fig)

    # Simultaneous intervals for the matched four-controller comparison.
    label='dense_recovery_match'
    if not any(z['plan']==label for z in paired):return
    fig,axs=plt.subplots(1,3,figsize=(13.5,5.35))
    fig.subplots_adjust(left=.138,right=.97,top=.685,bottom=.26,wspace=.24)
    fig.text(.038,.894,'四方风险匹配    神经 HJB 相对各对照的差值',size=16,weight='bold')
    fig.text(.038,.818,'校准时成功率和越界后平均峰值均相同。下图为新路径的配对结果，误差线按九项比较校正。',size=10.6)
    refs=['mpc','policy','dense']
    for j,(ax,key,title) in enumerate(zip(axs,['success','cond','K_saved_pct'],
        ['成功率差（百分点）','越界后平均峰值差','张力调节代价节省（%）'])):
        style(ax)
        if j<2:
            bound=[.5,.002][j]
            ax.axvspan(-bound,bound,color='#e6f4f0',zorder=0)
        else:ax.axvspan(5,20,color='#e6f4f0',zorder=0)
        ax.axvline(0,color='#76878e',lw=1.1,ls='--')
        records=[]
        for i,m in enumerate(refs):
            e=next(r for r in paired if r['plan']==label and r['reference']==m and r['metric']==key)
            x=e['diff']
            records.append(e)
            ax.errorbar(x,i,xerr=e['hi9']-x,color=colors[m],fmt='o',capsize=3,lw=2,ms=6)
            fmt=f'{x:+.4f}' if j==1 else f'{x:+.2f}'
            ax.text(x,i-.18,fmt,ha='center',va='bottom',color=colors[m],fontsize=10,weight='bold')
        lo,hi=[f(r[k] for r in records) for f,k in [(min,'lo9'),(max,'hi9')]]
        baseline=[.58,.00225,6][j]
        ax.set_xlim(min(lo*1.14,-baseline),max(hi*1.14,baseline))
        ax.locator_params(axis='x',nbins=5)
        ax.tick_params(axis='x',labelsize=9)
        ax.set_title(title,pad=12,weight='bold',size=11)
        ax.set_ylim(2.5,-.66)
        ax.set_yticks(range(3),[names[m]+'组合' for m in refs] if j==0 else [])
    fig.text(.038,.138,'绿色区间表示前两项预设等效范围、第三项至少节省 5% 的范围。峰值差越低越好，另外两项越高越好。',size=9.5)
    values={t['method']:float(t['p50_us'])/1000 for t in timing if t['plan']==label}
    fig.text(.038,.064,'单次在线耗时中位数（毫秒）      '+'          '.join(f'{names[m]}   {values[m]:.3f}' for m in ['value',*refs]),size=10,color='#284d66')
    fig.savefig(a.out/'matched.png',dpi=150)
    plt.close(fig)
