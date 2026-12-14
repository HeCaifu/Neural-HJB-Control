"""Static figure for the E2 research note, using only frozen tables."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
from beam_filter_score import read, dump
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scores",type=Path,required=True)
    p.add_argument("--pair",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    src = args.scores/"summary.csv"
    rep = args.pair/"replication.csv"
    data = {r["method"]:r for r in read(src) if r["cfg"]=="R0F"}
    fresh = {r["method"]:r for r in read(rep)}
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next(f for f in ("Microsoft YaHei","Noto Sans CJK SC","SimHei") if f in fonts)
    navy,gray,blue,teal,muted = "#142f46","#516c80","#215e96","#00796e","#7390a5"
    plt.rcParams.update({"font.family":font,"font.size":11,"text.color":navy,
        "axes.unicode_minus":False,"xtick.color":gray,"ytick.color":navy,"axes.axisbelow":True})
    fig,ax=plt.subplots(figsize=(10.4,5.95))
    fig.subplots_adjust(left=.287,right=.742,top=.755,bottom=.213)
    fig.text(.039,.912,"只测两端时，滤波器保留的载荷信息能帮网络多少？",weight="bold",size=17.5)
    fig.text(.04,.849,"在 0.50 s 估计跨中下挠  /  完整加载历史  /  线性滤波到贝叶斯最优的 MSE 降幅上限为 10.60%",color=gray,size=11)
    rows = [("M4","梯度提升树","M4",muted),("M3scalar_32","GRU 只读创新与下挠","M3scalar",blue),
            ("M3_32","GRU 再读载荷分量","M3",blue),("MLP_32","只读载荷分量的前馈网络","MLP",blue),
            ("Pair_2","按载荷分组的双神经元","Pair",teal),("poly","五次多项式","poly",muted)]
    ax.set_xlim(0,100)
    ax.set_ylim(-.5,len(rows)-.5)
    for col,txt in [(1.185,"原测试"),(1.46,"独立复核")]:
        ax.text(col,1.036,txt,transform=ax.transAxes,ha="right",color=gray,fontsize=10.5)
    ax.text(0,1.036,"已利用的改善空间",transform=ax.transAxes,color=gray,fontsize=10.5)
    for i,(key,label,repkey,color) in enumerate(rows):
        y = len(rows)-i-1
        row = data[key]
        val = float(row["capture_pct"])
        ax.barh(y,100,height=.44,color="#e8eff3")
        ax.barh(y,val,height=.44,color=color)
        ax.plot([float(row["capture_pct_lo"]),float(row["capture_pct_hi"])],[y,y],
                marker="|",markersize=7,color=navy,lw=1)
        ax.text(-4,y,label,ha="right",va="center",fontsize=11.1)
        ax.text(118.5,y,f"{val:.2f}%",ha="right",va="center",color=navy,weight="bold")
        second = f"{float(fresh[repkey]['capture_pct']):.2f}%" if repkey else "—"
        ax.text(146,y,second,ha="right",va="center",color=gray)
    ax.set_yticks([])
    ax.set_xticks([0,25,50,75,100],["0","25%","50%","75%","100%"])
    ax.tick_params(length=0,pad=6,labelsize=10)
    ax.grid(axis="x",color="#ecf1f4")
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.text(.04,.091,"原测试 4,096 条，黑线为分层自助法 95% 区间。独立复核使用 16,384 条新轨迹，全部模型保持冻结。",size=10,color=gray)
    raw = float(data["M2_32"]["raw_decrease_pct"])
    fig.text(.04,.043,f"图中方法均修正线性滤波。直接读传感器的 GRU 在原测试上的 MSE 高出线性滤波 {abs(raw):.2f}%，未列入正收益图。",size=10,color=gray)
    args.out.mkdir(exist_ok=False,parents=True)
    fig.savefig(args.out/"capture.png",dpi=175)
    plt.close(fig)
    dump(args.out/"figure.json",dict(command=subprocess.list2cmdline([sys.executable,"-B",*sys.argv]),
         font=font,matplotlib=matplotlib.__version__,sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                                                          for p in (src,rep,Path(__file__))}))


if __name__=="__main__":
    main()

