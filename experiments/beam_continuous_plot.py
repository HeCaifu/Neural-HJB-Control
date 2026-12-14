"""Static research figure for the continuous-load comparison."""
from pathlib import Path
import argparse
import csv
import json
import platform
import subprocess
import sys
from beam_continuous import digest
from beam_filter import dump,table
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np


def read(path):
    with path.open(encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def main():
    p = argparse.ArgumentParser()
    for k in ("score","cost","out"):
        p.add_argument("--"+k,type=Path,required=True)
    args = p.parse_args()
    args.out.mkdir(exist_ok=False,parents=True)
    files = [args.score/"paired.csv",args.score/"summary.csv",args.cost/"latency.csv",args.cost/"audit.json"]
    pairs = {(r["first"],r["second"]):r for r in read(files[0]) if r["split"]=="fresh"}
    rmse = {r["method"]:float(r["rmse"]) for r in read(files[1]) if r["split"]=="fresh"}
    rmse["is128"] = json.loads(files[3].read_text(encoding="utf8"))["quick_rmse"]
    speed = {r["method"]:float(r["median_us"]) for r in read(files[2])}
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next(f for f in ("Microsoft YaHei","Noto Sans CJK SC","SimHei") if f in fonts)
    ink,soft,blue,green,gray = "#142f46","#50687a","#215e96","#00796e","#718ba2"
    plt.rcParams.update({"font.family":font,"font.size":11,"text.color":ink,"axes.unicode_minus":False,
             "xtick.color":soft,"ytick.color":ink,"axes.axisbelow":True,
             "axes.edgecolor":"#d3dce2","axes.spines.right":False,"axes.spines.top":False,
             "axes.spines.left":False,"xtick.major.size":0,"ytick.major.size":0})
    fig = plt.figure(figsize=(10.6,6.65))
    fig.text(.04,.926,"连续未知载荷下，神经网络的优势取决于输入特征",weight="bold",size=17)
    fig.text(.04,.869,"仅测两端  /  第 500 ms 的跨中下挠  /  独立复核 16,384 条轨迹  /  误差越小越好",color=soft)
    fig.text(.04,.788,"网络相对同输入多项式的 MSE 降幅",size=12.5,weight="bold")
    fig.text(.04,.746,"正值表示网络误差较低，线段为配对 95% 区间",color=soft,size=10)
    ax = fig.add_axes([.237,.447,.476,.26])
    ax.set_xlim(-1,13)
    ax.set_ylim(-.6,3.6)
    ax.axvline(0,color=ink,lw=1.1)
    for i,(view,num) in enumerate([("five",4096),("five",65536),("geometry",4096),("geometry",65536)]):
        y=3-i
        a,b = f"nn_{view}_{num}",f"poly_{view}_{num}"
        row = pairs[a,b]
        label = "五个滤波分量" if i<2 else "另加几何特征"
        v,l,h = [float(row[k]) for k in ("decrease_pct","pct_lo","pct_hi")]
        col = blue if i<2 else green
        ax.text(-1.45,y,label+f"  ·  {num:,}",ha="right",va="center",fontsize=10.2)
        ax.plot([l,h],[y,y],lw=2,color=col,marker="|",ms=8)
        ax.scatter([v],[y],s=48,zorder=5,color=col)
        ax.text(14,y,f"{v:.2f}%   [{l:.2f}, {h:.2f}]",color=col,va="center",weight="bold",size=10.3)
    ax.set_yticks([])
    ax.set_xticks([0,3,6,9,12],["0%","3%","6%","9%","12%"])
    ax.grid(axis="x",color="#e8edf0")
    ax.tick_params(pad=6)
    fig.text(.04,.345,"相近精度下的 CPU 单次查询耗时",size=12.5,weight="bold")
    fig.text(.959,.345,"网络和多项式均用 65,536 条训练轨迹",ha="right",fontsize=10,color=soft)
    ax = fig.add_axes([.291,.086,.406,.221])
    ax.set_xlim(0,4200)
    ax.set_ylim(-.5,3.5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines["bottom"].set_visible(False)
    for i,(k,label,c) in enumerate([("nn_65536","神经网络",green),("poly_65536","多项式",blue),
                                 ("is128","贝叶斯滤波，128 点",gray),("adaptive","贝叶斯滤波，2 × 2,048 点",gray)]):
        y=3-i
        ax.text(-130,y,label,ha="right",va="center",size=10.2)
        ax.barh(y,speed[k],height=.45,color=c)
        ax.text(4540,y,f"{speed[k]:,.1f} μs",ha="left",va="center",weight="bold",size=10.2)
        ax.text(6990,y,f"{rmse[k]:.5f} mm",ha="right",va="center",size=10.2)
    fig.text(.04,.032,"上图行末数字为训练路径数。下图列出 512 次查询的中位耗时及独立复核 RMSE，包含观测压缩。",size=9.9,color=soft)
    fig.savefig(args.out/"comparison.png",dpi=165)
    plt.close(fig)
    dump(args.out/"figure.json",dict(command=subprocess.list2cmdline([sys.executable,"-B",*sys.argv]),
        python=platform.python_version(),font=font,matplotlib=matplotlib.__version__,
        sha256={p.name:digest(p) for p in files+[Path(__file__)]}))


if __name__=="__main__":
    main()

