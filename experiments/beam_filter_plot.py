"""Generate the B1 and B2 figures from frozen checks and path summaries."""
import csv
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib import font_manager
import numpy as np


def read(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def render(src,out):
    names={f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams.update({"font.family":next((s for s in ("Microsoft YaHei","PingFang SC",
                        "Noto Sans CJK SC","SimHei") if s in names),"sans-serif"),
                         "axes.unicode_minus":False, "font.size":11.5,"figure.dpi":145,
                         "axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,
                         "axes.edgecolor":"#cbd3d9","text.color":"#132f44","xtick.color":"#465e72",
                         "ytick.color":"#465e72","axes.labelcolor":"#465e72","xtick.major.size":0,
                         "ytick.major.size":0,"axes.axisbelow":True})
    colors=["#195993","#00816b"]
    labels=["只测两端","两端＋跨中应变"]
    a=read(src/"check"/"start_time.csv")
    test={r["view"]:r for r in read(src/"confirm"/"summary.csv") if r["kind"]=="R"}
    fig,ax=plt.subplots(figsize=(9.1,5.1))
    fig.subplots_adjust(left=.157,right=.897,bottom=.205,top=.758)
    fig.text(.045,.91,"记录越早，估计越准。新增应变测点的改善更大",size=17,weight="bold")
    fig.text(.045,.838,"在 0.50 秒估计跨中下挠  /  曲线为模型最优 RMSE  /  空心菱形为 4096 条仿真路径的 RMSE",size=10.6,color="#49647a")
    for s in range(2):
        x,y=np.array([[int(row["from_ms"]),float(row["rmse"])] for row in a if int(row["sensor"])==s]).T
        ax.plot(x,y,color=colors[s],marker="o",lw=2.6,markersize=5)
        ax.text(100,y[4]-.082 if not s else y[4]+.055,labels[s],color=colors[s],ha="center",weight="bold")
        ax.scatter([0,200],[float(test[str(s)+h]["rmse0"]) for h in "FL"],facecolor="white",
                   marker="D",s=48,edgecolor=colors[s],linewidth=1.9,zorder=4)
        for i,side in ((0,-1),(-1,1)):
            ax.annotate(f"{y[i]:.3f}",(x[i],y[i]),xytext=(10*side,0),textcoords="offset points",
                        va="center",ha="right" if i==0 else "left",color=colors[s],weight="bold")
    ax.set(xlim=(-5,205),ylim=(.24,1.04),xticks=np.arange(0,201,25),yticks=[.3,.5,.7,.9])
    ax.set_ylabel("均方根误差（mm）",labelpad=32)
    ax.set_xlabel("开始记录的时刻（ms）",labelpad=7)
    ax.grid(axis="y",color="#dfe6eb",lw=.7)
    fig.text(.045,.042,"0 ms 开始加载，200 ms 完成加载。两组共用相同的端部读数和运动轨迹。",size=10,color="#49647a")
    fig.savefig(out/"timing.png")
    plt.close(fig)
    curve=read(src/"static"/"curve.csv")
    stats=json.loads((src/"static"/"static.json").read_text(encoding="utf-8"))["bayes"]
    fig,axs=plt.subplots(1,2,figsize=(10,4.8))
    fig.subplots_adjust(left=.093,right=.965,bottom=.215,top=.685,wspace=.28)
    fig.text(.04,.901,"静态误差逼近理论下限，三种网络宽度与线性回归重合",size=16,weight="bold")
    fig.text(.04,.823,"三种子合并 RMSE  /  阴影为种子范围  /  虚线为四种载荷等概率下的理论下限",size=10.5,color="#49647a")
    for s,ax in enumerate(axs):
        color=colors[s]
        for width in (0,16,32,64):
            data=[r for r in curve if int(r["sensor"])==s and int(r["width"])==width]
            y,lower,upper=np.array([[float(r[k]) for k in ("rmse","best","worst")] for r in data]).T
            x=np.arange(len(y))
            if not width:
                ax.fill_between(x,lower,upper,color=color,alpha=.115)
                ax.plot(x,y,color=color,lw=2.2)
                reference=y.copy()
            else:
                assert max(abs(y-reference))<1e-6
                ax.scatter(x,y,color=color,s=22)
        floor=stats[s]["rmse"]
        ax.axhline(floor,color="#b95424",ls="--",lw=1.4)
        ax.text(.96,.035,f"下限 {floor:.5f} mm",transform=ax.transAxes,ha="right",color="#a34219",size=10.5)
        ax.set(ylim=(floor-.28*(upper.max()-floor),upper.max()*1.003))
        ax.set_xticks(x,[r["n"] for r in data])
        ax.grid(axis="y",color="#dfe6eb",lw=.7)
        ax.set_xlabel("训练样本数",labelpad=8)
        ax.set_title(labels[s],loc="left",color=color,weight="bold",size=13,pad=9)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y,_:f"{y:.3f}"))
    axs[0].set_ylabel("均方根误差（mm）",labelpad=6)
    fig.text(.04,.044,"两图纵轴范围不同。样本重复抽自 A、B、C、D 四种固定载荷，测试遍历四种工况。",size=10,color="#49647a")
    fig.savefig(out/"static.png")
    plt.close(fig)

