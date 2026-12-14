"""Rebuild the figures from saved long-form CSVs and the first independent replay."""
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from beam_field import GRID,TIMES,ANCHOR,NT,NG,WT,load,table

INK,BLUE,RED,GREY,TEAL = "#172940","#1464ae","#c45318","#63738b","#14766b"
NAMES = {"gm":"高斯混合","poly_best":"多项式","gru_best":"GRU"}
COLORS = {"gm":GREY,"poly_best":RED,"gru_best":BLUE}
STYLES = {"gm":":","poly_best":"--","gru_best":"-"}


def read(path):
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def arrange(ax,title,xlabel,ylabel):
    ax.set_title(title,loc="left",fontsize=14,pad=12,color=INK,fontweight="bold")
    ax.set_xlabel(xlabel,labelpad=5)
    ax.set_ylabel(ylabel,labelpad=5)
    ax.grid(axis="y",alpha=.5,color="#c5cfdc",linewidth=.7)
    ax.set_axisbelow(True)
    ax.spines[["top","right"]].set_visible(False)
    ax.spines[["bottom","left"]].set_color("#b1bfcd")
    ax.tick_params(length=3,color="#a4b2bc")
    ax.yaxis.set_major_locator(MaxNLocator(6))


def setup(title,sub):
    fig,ax = plt.subplots(2,2,figsize=(12.5,8.3))
    fig.subplots_adjust(top=.815,bottom=.095,left=.084,right=.97,hspace=.54,wspace=.26)
    fig.text(.04,.944,title,fontsize=21,fontweight="bold",color=INK)
    fig.text(.04,.891,sub,fontsize=12,color=GREY)
    return fig,ax.ravel()


def run(args):
    plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Microsoft YaHei","SimHei","DejaVu Sans"],
                         "axes.unicode_minus":False,"axes.labelcolor":INK,"text.color":INK,
                         "xtick.color":INK,"ytick.color":INK,"font.size":11,"lines.linewidth":2.1,
                         "legend.frameon":False,"legend.fontsize":10})
    a = read(args.score/"curves.csv")
    field = {k:np.array([float(r["mse"]) for r in a if r["method"]==k]).reshape(NT,NG) for k in NAMES}
    fig,(u,v,w,q) = setup("实验六    从跨中估计到整根梁重建",
           "16,384 条独立轨迹    /    两端 4 路读数    /    41 个位置，17 个时刻    /    正值表示 GRU 误差更小")
    arrange(u,"500 ms 时沿梁长的误差","距左端位置（m）","逐点 RMSE（mm）")
    arrange(v,"500 ms 时多项式与 GRU 的差距","距左端位置（m）","多项式减 GRU（μm）")
    arrange(w,"逐帧的全梁误差","估计时刻（ms）","全梁 RMSE（mm）")
    arrange(q,"GRU 相对多项式的逐帧收益","估计时刻（ms）","全梁 MSE 降幅（%）")
    for k,f in field.items():
        style = dict(color=COLORS[k],ls=STYLES[k],label=NAMES[k])
        u.plot(GRID,np.sqrt(f[ANCHOR]),**style)
        w.plot(TIMES,np.sqrt(f @ WT),**style)
    u.legend(loc="upper right",handlelength=1.8)
    w.legend(loc="best",ncol=3,handlelength=1.6)
    u.set_ylim(bottom=0)
    for ax,grid in [(u,GRID),(v,GRID),(w,TIMES),(q,TIMES)]:
        ax.set_xlim(grid[0],grid[-1])
        ax.set_xticks(grid[::10] if grid is GRID else grid[::4])
    diff = 1000*(field["poly_best"][ANCHOR]**.5-field["gru_best"][ANCHOR]**.5)
    gain = 100*(1-(field["gru_best"] @ WT)/(field["poly_best"] @ WT))
    for ax,x,y in ((v,GRID,diff),(q,TIMES,gain)):
        ax.axhline(0,lw=1,color=GREY)
        ax.fill_between(x,0,y,where=y>=0,interpolate=True,color=BLUE,alpha=.13)
        ax.fill_between(x,0,y,where=y<=0,interpolate=True,color=RED,alpha=.18)
        ax.plot(x,y,color=BLUE,marker="o",ms=3.5)
    fig.savefig(args.out/"field.png",dpi=160)
    plt.close(fig)
    table(args.out/"frames.csv",[dict(t_ms=t,**{k+"_rmse":np.sqrt(z[i] @ WT) for k,z in field.items()},
                                      gain_pct=gain[i]) for i,t in enumerate(TIMES)])
    table(args.out/"locations.csv",[dict(x_m=x,**{k+"_rmse":np.sqrt(z[ANCHOR,i]) for k,z in field.items()},
                                        reduction_um=diff[i]) for i,x in enumerate(GRID)])
    d = load(args.score/"example.npz")
    fig,(u,v,w,q) = setup("一条轨迹上的动态形变重建",
             "固定展示确认集第 1 条轨迹，GRU 取种子 11。左上图为三处载荷，右下图为各帧最差空间点。")
    arrange(u,"受力点移动，圆点面积表示分力大小","时间（ms）","距左端位置（m）")
    for j,col in enumerate((TEAL,"#874aad","#d87a0a")):
        pos = 1+.75*d["loads"][:,j]
        u.plot(TIMES,pos,lw=1.2,color=col)
        u.scatter(TIMES,pos,s=d["loads"][:,j+3]*135,color=col,alpha=.8)
    u.set_ylim(0,2)
    arrange(v,"500 ms 时的下挠曲线","距左端位置（m）","下挠（mm）")
    arrange(w,"500 ms 时的局部偏差","距左端位置（m）","估计减真值（mm）")
    arrange(q,"逐帧最大绝对偏差","时间（ms）","最大偏差（mm）")
    v.plot(GRID,d["truth"][ANCHOR],lw=4,color="#b5c1cd",label="真值")
    w.axhline(0,lw=.9,color=GREY)
    for k in ("poly_best","gru_best"):
        style = dict(color=COLORS[k],ls=STYLES[k],label=NAMES[k])
        v.plot(GRID,d[k][ANCHOR],**style)
        w.plot(GRID,(d[k]-d["truth"])[ANCHOR],**style)
        q.plot(TIMES,np.max(abs(d[k]-d["truth"]),1),**style)
    for ax,grid in ((u,TIMES),(v,GRID),(w,GRID),(q,TIMES)):
        ax.set_xlim(grid[0],grid[-1])
        ax.set_xticks(grid[::10] if grid is GRID else grid[::4])
    v.legend(loc="upper center",ncol=3,handlelength=1.6,columnspacing=1.2)
    v.invert_yaxis()
    q.set_ylim(bottom=0)
    q.legend(loc="best",ncol=2)
    fig.savefig(args.out/"example.png",dpi=160)
    plt.close(fig)
    table(args.out/"first_path.csv",[dict(time_ms=t,x_m=x,truth_mm=d["truth"][i,j],
           **{k+"_mm":d[k][i,j] for k in ("linear","gm","poly_best","gru_best","ens256","ens1024")})
           for i,t in enumerate(TIMES) for j,x in enumerate(GRID)])
    fig,axes = setup("整根梁在 17 个时刻的下挠和重建偏差",
             "确认集第 1 条轨迹    /    上排为下挠，下排为估计减真值    /    单位 mm，红色表示下挠估计偏大")
    P,G = d["poly_best"],d["gru_best"]
    Z = d["truth"]
    span = max(abs(P-Z).max(),abs(G-Z).max())
    for i,(title,h) in enumerate((("仿真真值",Z),("GRU 重建，种子 11",G),("多项式偏差",P-Z),("GRU 偏差",G-Z))):
        ax = axes[i]
        arrange(ax,title,"距左端位置（m）","时间（ms）")
        ax.grid(False)
        low,high,cmap = (min(0.,G.min(),Z.min()),max(G.max(),Z.max()),"viridis") if i<2 else (-span,span,"RdBu_r")
        img = ax.pcolormesh(GRID,TIMES,h,shading="nearest",cmap=cmap,vmin=low,vmax=high)
        ax.set_xticks(GRID[::10])
        ax.set_yticks(TIMES[::4])
        fig.colorbar(img,ax=ax,pad=.028,aspect=22)
    fig.savefig(args.out/"space_time.png",dpi=160)
    plt.close(fig)

