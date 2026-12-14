"""Figures from the frozen dynamic-contact tests."""
import argparse
import csv
from pathlib import Path
import hashlib
import sys
import subprocess
from beam_filter import dump
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt


def read(p):
    with p.open(encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def render(root,out):
    out.mkdir(parents=True,exist_ok=False)
    sources = [root/"audit"/"example.npz",root/"confirm"/"summary.csv",root/"confirm"/"paired.csv",
               root/"timing"/"latency.csv"]
    font = next(n for n in ("Microsoft YaHei","SimHei","Noto Sans CJK SC")
                if n in {f.name for f in font_manager.fontManager.ttflist})
    ink,soft,green,blue,orange,dim = "#162f45","#52697e","#007a65","#2865a6","#bb5629","#758da2"
    plt.rcParams.update({"font.family":font,"font.size":10.5,"text.color":ink,"axes.edgecolor":"#c7d4dc",
        "axes.spines.top":False,"axes.spines.left":False,"axes.spines.right":False,
        "axes.axisbelow":True,"xtick.color":soft,"ytick.color":soft,"xtick.major.size":0,
        "ytick.major.size":0,"axes.unicode_minus":False})
    c = np.load(sources[0])["contact"]
    fig,axes = plt.subplots(1,2,figsize=(10.7,3.8))
    fig.subplots_adjust(left=.072,right=.965,top=.704,bottom=.183,wspace=.235)
    fig.text(.034,.88,"同一条仿真路径中的三个移动受力点",size=16,weight="bold")
    fig.text(.035,.78,"接触位置（m）",size=11.5)
    fig.text(.527,.78,"各点向下的力（N）",size=11.5)
    for j,ax in enumerate(axes):
        ax.set_xlim(0,500)
        ax.set_ylim((.25,1.75) if j==0 else (0,50))
        ax.grid(axis="y",color="#e5edf0")
        ax.axvspan(0,200,color="#e9eff3",alpha=.7)
        ax.axvline(200,color=dim,ls="--",lw=1)
        for i,color in enumerate([blue,green,orange]):
            ax.plot(np.arange(len(c)),1+.75*c[:,i] if j==0 else 72*c[:,3+i],lw=2,color=color)
            if not j:
                fig.text(.625+.116*i,.89,"━  受力点 "+str(i+1),size=10.5,color=color)
    fig.text(.035,.044,"横轴为时间（ms）。灰色区域为前 200 ms 的加载阶段，500 ms 时只凭两端读数估计跨中下挠。",color=soft)
    fig.savefig(out/"motion.png",dpi=165)
    plt.close(fig)
    summary = {r["method"]:r for r in read(sources[1]) if r["split"]=="confirm"}
    pairs = {r["second"]:r for r in read(sources[2]) if r["split"]=="confirm" and r["first"]=="nn_32768_gru"}
    speed = {r["method"]:float(r["median_us"]) for r in read(sources[3])}
    fig = plt.figure(figsize=(10.7,5.6))
    fig.text(.04,.91,"移动载荷下的精度和计算成本",size=17,weight="bold")
    fig.text(.041,.834,"独立逐帧复核 16,384 条路径  /  500 ms 时估计跨中下挠  /  同一 CPU 单线程查询",color=soft)
    ax = fig.add_axes([.265,.223,.355,.52])
    ax.set_xlim(0,.61)
    ax.set_ylim(-.5,5.5)
    ax.set_yticks([])
    ax.set_xticks(np.arange(0,.61,.1))
    ax.grid(axis="x",color="#e8edf0")
    ax.tick_params(pad=7)
    ax.text(0,1.04,"跨中 RMSE（mm）",transform=ax.transAxes,color=soft)
    ax.text(1.24,1.04,"中位耗时",ha="right",transform=ax.transAxes,color=soft)
    ax.text(1.89,1.04,"GRU 相对该行的 MSE 降幅",ha="right",transform=ax.transAxes,color=soft)
    rows = [("kf","线性滤波",dim),("mixture","高斯混合滤波",dim),
            ("poly_32768_recent","近期多项式",blue),("decay_32768","时间衰减多项式",blue),
            ("nn_32768_recent","近期前馈网络",green),("nn_32768_gru","循环网络 GRU",green)]
    for i,(k,label,color) in enumerate(rows):
        y = 5-i
        rmse = float(summary[k]["rmse"])
        ax.barh(y,rmse,height=.445,color=color)
        ax.text(-.025,y,label,ha="right",va="center",size=11)
        ax.text(rmse-.008,y,f"{rmse:.5f}",ha="right",va="center",color="white",weight="bold")
        ax.text(.756,y,f"{speed[k]:.1f} μs",ha="right",va="center")
        if k in pairs:
            r = pairs[k]
            pct,lo,hi = [float(r[v]) for v in ("decrease_pct","pct_lo","pct_hi")]
            txt = f"{pct:.2f}%   [{lo:.2f}, {hi:.2f}]"
        else:
            txt = "—"
        ax.text(1.153,y,txt,ha="right",va="center",color=color)
    fig.text(.04,.098,"括号为逐轨迹配对 95% 区间。降幅为正表示 GRU 的均方误差较低。",color=soft,size=10)
    fig.text(.04,.045,"耗时包含半秒观测历史的线性投影和模型求值，不含采集等待时间。近期模型使用末三个时刻的滤波估计。",color=soft,size=10)
    fig.savefig(out/"comparison.png",dpi=165)
    plt.close(fig)
    dump(out/"figure.json",dict(command=subprocess.list2cmdline([sys.executable,"-B",*sys.argv]),
         matplotlib=matplotlib.__version__,font=font,
         sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources+[Path(__file__)]}))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    render(args.root,args.out)

