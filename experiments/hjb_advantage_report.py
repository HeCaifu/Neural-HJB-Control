"""从高维 HJB 实验的路径级记录重建统计表、图和中文报告。"""
import argparse
import csv
import json
import os
from pathlib import Path
from urllib.parse import quote

import numpy as np


LQR, APF, MP16, MP128 = "Clipped_LQR", "Tuned_APF_LQR", "Online_MPPI_16", "Online_MPPI_128"
DIRECT, PINN, GRAD, ONE, GRID = "Direct_Policy", "Naive_PINN_Grad", "Neural_HJB_Grad", "Neural_HJB_1Step", "Grid_HJB_4D"
METHODS = [LQR, APF, MP16, MP128, DIRECT, PINN, GRAD, ONE, GRID]
SHORT = dict(zip(METHODS, ["LQR", "APF", "MPPI-16", "MPPI-128", "直接策略", "PINN", "HJB 梯度", "HJB 一步", "四维网格"]))
FIELDS = ("d method seeds_n id_cost_mean id_cost_se id_seed_sd id_diff_vs_hjb_grad id_diff_ci95 "
          "id_hit_rate ood_cost_mean ood_cost_se ood_hit_rate offline_s_mean cpu1_p50_us cpu1_p95_us "
          "cpu256_p50_us gpu256_p50_us model_bytes grid_value_rel grid_action_rel dual_local_id_mean "
          "dual_certified_id_mean").split()


def mean(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def se(paths):
    return float(np.std(paths, ddof=1) / np.sqrt(len(paths))) if len(paths) > 1 else None


def summarize(dim):
    groups = {}
    for run in dim["runs"]:
        groups.setdefault(run["method"], []).append(run)
    rows, costs = {}, {}
    for name, runs in groups.items():
        row = dict(d=dim["d"], method=name, seeds_n=len({r["seed"] for r in runs if r["seed"] is not None}))
        for domain in ("ID", "OOD"):
            data = [r["metrics"][domain] for r in runs]
            samples = np.stack([v["cost"] for v in data])
            paths = samples.mean(axis=0)
            prefix = domain.lower()
            costs[name, prefix] = paths
            row.update({prefix + "_cost_mean": mean(paths), prefix + "_cost_se": se(paths),
                        prefix + "_hit_rate": float(np.mean([v["hit"] for v in data]))})
            if domain == "ID":
                row["id_seed_sd"] = float(samples.mean(axis=1).std(ddof=1)) if len(runs) > 1 else None
        row["offline_s_mean"] = mean(r["offline_s"] for r in runs)
        row["train_s"] = mean(r.get("fit", {}).get("train_s") for r in runs)
        row["model_bytes"] = runs[0]["bytes"]
        for device, quantile in [("cpu1", "p50_us"), ("cpu1", "p95_us"), ("cpu256", "p50_us"), ("gpu256", "p50_us")]:
            row[device + "_" + quantile] = mean(r["timing"].get(device, {}).get(quantile) for r in runs)
        for metric in ("action_rel", "value_rel"):
            row["grid_" + metric] = mean(r["grid_errors"].get(metric) for r in runs)
        if name == GRAD:
            for field, key in [("dual_local_id_mean", "local_mean"), ("dual_certified_id_mean", "lower_mean")]:
                row[field] = mean(entry["domains"]["ID"][key] for entry in dim["dual"])
        rows[name] = row
    if GRAD in rows:
        for name, row in rows.items():
            for domain in ("id", "ood"):
                delta = costs[name, domain] - costs[GRAD, domain]
                err = se(delta)
                row[domain + "_diff_vs_hjb_grad"] = mean(delta)
                row[domain + "_diff_ci95"] = 1.96 * err if err is not None else None
    return rows


def fmt(x):
    return "—" if x is None else f"{x:.5g}"


def paired(row, domain):
    delta = row.get(domain + "_diff_vs_hjb_grad")
    half = row.get(domain + "_diff_ci95")
    if half is None:
        return fmt(delta)
    return f"{fmt(delta)} [{fmt(delta-half)}, {fmt(delta+half)}]"


def plot(path, by_dim, dims):
    import matplotlib as mpl
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    with mpl.rc_context({"font.family": "sans-serif", "font.sans-serif": [
            "Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"], "axes.unicode_minus": False}):
        fig = Figure(figsize=(15, 10), constrained_layout=True)
        FigureCanvasAgg(fig)
        (a, b), (c, e) = fig.subplots(2, 2)
        ds = sorted(by_dim)
        high = max(dims, default=None)
        last = by_dim.get(high, {})
        frontier = []
        for i, name in enumerate(METHODS):
            xs = [d for d in ds if name in by_dim[d]]
            if not xs:
                continue
            rows = [by_dim[d][name] for d in xs]
            color = f"C{i}"
            errs = [r["id_cost_se"] for r in rows]
            a.errorbar(xs, [r["id_cost_mean"] for r in rows], yerr=errs if all(x is not None for x in errs) else None,
                       marker="o", color=color, capsize=3, label=SHORT[name])
            if name in last:
                r = last[name]
                x, y = r["cpu1_p50_us"], r["id_cost_mean"]
                if x is not None and x > 0:
                    frontier.append((x, y))
                    b.scatter(x, y, color=color, label=SHORT[name], zorder=3)
            if name in (DIRECT, PINN, GRAD):
                e.plot(xs, [r["train_s"] for r in rows], "o-", color=color, label=SHORT[name])
        for key, label, marker in [("dual_local_id_mean", "对偶局部目标", "--x"),
                                   ("dual_certified_id_mean", "区间下界均值", ":s")]:
            xs = [d for d in ds if by_dim[d].get(GRAD, {}).get(key) is not None]
            if xs:
                a.plot(xs, [by_dim[d][GRAD][key] for d in xs], marker, label=label)
        best, edge = np.inf, []
        for x, y in sorted(frontier):
            if y < best:
                edge.append((x, y))
                best = y
        if edge:
            b.plot(*zip(*edge), color="0.55", ls="--", lw=1, label="实测非支配点")
        b.set_xscale("log")
        a.set(title="(a) 状态维数与 ID 闭环成本（均值 ± 1 SE）", xlabel="状态维数 d", ylabel="闭环总成本", xticks=ds)
        b.set(title=f"(b) 实时控制成本与延迟（d = {high}）", xlabel="CPU 单线程单点延迟 P50（μs，对数轴）", ylabel="ID 闭环总成本")
        names = [n for n in (APF, DIRECT, PINN, GRAD, ONE) if n in last]
        x = np.arange(len(names))
        rate = c.twinx()
        for domain, offset, color, marker in [("id", -.19, "#4385ad", "o"), ("ood", .19, "#dc8a38", "D")]:
            label = domain.upper()
            c.bar(x+offset, [last[n][domain+"_cost_mean"] for n in names], .36, color=color, label=label+" 成本")
            rate.scatter(x+offset, [last[n][domain+"_hit_rate"] for n in names], marker=marker, color="black",
                         facecolors="white" if domain == "id" else "black", label=label+" 侵入率")
        rate.set(ylim=(-.03, 1.05), ylabel="至少一次侵入的路径占比")
        rate.yaxis.set_major_formatter(PercentFormatter(1))
        c.set(title=f"(c) 初态与阵风分布偏移（d = {high}）", ylabel="闭环总成本", xticks=x, xticklabels=[SHORT[n] for n in names])
        mem = e.twinx()
        if ds:
            mem.plot(ds, [dims[d]["grid_history_bytes"]/2**30 for d in ds], "k:^", label="全时间网格（理论）")
            mem.set_yscale("log")
        mem.set_ylabel("理论网格内存（GiB，对数轴）")
        e.set(title="(d) 单种子训练耗时与理论网格内存", xlabel="状态维数 d", ylabel="训练时间（秒，种子均值）", xticks=ds)
        for ax, extra in [(a, None), (b, None), (c, rate), (e, mem)]:
            handles, labels = ax.get_legend_handles_labels()
            if extra is not None:
                h, l = extra.get_legend_handles_labels()
                handles += h
                labels += l
            if handles:
                ax.legend(handles, labels, fontsize=8, ncol=2)
            ax.grid(axis="y", alpha=.18)
        fig.savefig(path, dpi=220)


def table(lines, headings, data):
    lines.extend(["", "| " + " | ".join(headings) + " |", "|" + "---|" * len(headings)])
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in data)
    lines.append("")


def markdown(result, dims, by_dim, img):
    lines = ["# 高维受限随机 HJB 闭环控制实验", "",
             f"运行模式 `{result['mode']}`，完成标记 `{result.get('complete', False)}`。"
             "下列比较限于已记录的维数、训练预算和测试分布。"]
    if result["mode"] == "smoke" or not result.get("complete"):
        lines.append("本次为流程短测或中间快照，排序仅描述当前样本。")
    lines += ["", f"![闭环性能、延迟、分布偏移与训练扩展性]({img})", "", "## 闭环成本与实时控制的优势边界", "",
              "下表逐项比较各基线与 HJB 梯度反馈。成本差取基线减去 HJB；区间跨零时，当前路径样本未分辨差异。"]
    comparisons = []
    for d, rs in by_dim.items():
        for n in (LQR, APF, GRID, MP16, MP128):
            if n not in rs or GRAD not in rs:
                continue
            r = rs[n]
            delta, half = r["id_diff_vs_hjb_grad"], r["id_diff_ci95"]
            verdict = "区间不可估" if half is None else ("HJB 成本较低" if delta > half else
                       "基线成本较低" if delta < -half else "区间含零")
            comparisons.append([d, SHORT[n], paired(r, "id"), verdict, fmt(r["cpu1_p50_us"]), fmt(rs[GRAD]["cpu1_p50_us"])])
    table(lines, ["d", "基线", "ID 成本差 [95% CI]", "成本比较", "基线 P50（μs）", "HJB P50（μs）"], comparisons)
    lines += ["帕累托图同时最小化成本与单点延迟。MPPI 的两个采样预算均为在线规划；此实验未评估高算力离线全局规划的闭环成本。", "",
              "## 四维 PDE 网格一致性与高维存储预算"]
    grid = next((r for r in dims.get(4, {}).get("runs", []) if r["method"] == GRID), None)
    if grid:
        g = grid["metrics"]["ID"]
        delta = np.asarray(g["cost"]) - g["grid_initial_values"]
        lines += ["", f"ID 初态的 E[V_grid(0,x₀)] 样本均值为 {fmt(mean(g['grid_initial_values']))}，"
                  f"网格反馈的闭环 MC 成本为 {fmt(mean(g['cost']))}，逐路径 MC 减网格值的均值为 {fmt(mean(delta))}"
                  f"（SE {fmt(se(delta))}）。ID / OOD 域外查询比例分别为 {fmt(g['outside_query_fraction'])} / "
                  f"{fmt(grid['metrics']['OOD']['outside_query_fraction'])}。名义 PDE 仅与 ID 核验，离散化与边界处理也会影响差值。",
                  "", "动作和值误差在共同的 ID LQR 轨迹切片上计算，表中为相对 L2 误差的种子均值；无值函数输出的方法留空。"]
        table(lines, ["四维方法", "相对动作误差", "相对值误差"], [
            [n, fmt(r["grid_action_rel"]), fmt(r["grid_value_rel"])] for n, r in by_dim[4].items()])
    else:
        lines += ["", "本次记录尚无四维网格闭环核验。"]
    lines += ["", "以下为 float32 张量网格的理论存储需求。单层为 4 × 节点数ᵈ 字节，全历史另乘时间层数。"]
    table(lines, ["d", "单层（GiB）", "全时间层（GiB）"], [
        [d, fmt(v["grid_slice_bytes"]/2**30), fmt(v["grid_history_bytes"]/2**30)] for d, v in dims.items() if d >= 8])
    lines += ["## 全维度闭环结果", "",
              "每条路径先对训练种子取均值，再跨路径估计均值与 SE。配对差为本方法减 HJB 梯度，"
              "区间取配对差均值 ± 1.96 × 路径标准误，条件于已训练模型，未计入重训不确定性。"
              "种子 SD 对各训练种子的 ID 平均成本取样本标准差；无训练的方法种子数记 0。侵入率为全轨迹至少一次侵入的比例。"]
    for dom in ("id", "ood"):
        lines += ["", "### " + dom.upper()]
        table(lines, ["d", "方法", "训练种子数", "成本均值", "路径 SE", "相对 HJB 配对差 [95% CI]", "侵入率"] +
              (["种子 SD"] if dom == "id" else []), [
            [d, n, r["seeds_n"], fmt(r[dom+"_cost_mean"]), fmt(r[dom+"_cost_se"]), paired(r, dom),
             f"{r[dom+'_hit_rate']:.2%}"] + ([fmt(r["id_seed_sd"])] if dom == "id" else [])
            for d, rs in by_dim.items() for n, r in rs.items()])
    lines += ["## 策略训练、值梯度反馈与一步规划", "",
              "直接策略通过轨迹成本训练网络输出动作。HJB 梯度控制从值网络的空间梯度求盒约束反馈；一步法复用同一冻结值网络评价后继状态，再优化当前动作。"
              "OOD 同时改变初态分布并将速度扰动标准差乘以 1.35，两种偏移的影响无法单独识别。", "",
              "下表用有符号差值比较策略和一步规划相对 HJB 梯度的表现，正值表示对应指标更高。"]
    table(lines, ["d", "方法", "ID 成本差", "OOD 成本差", "OOD 侵入率差（百分点）", "CPU P50（μs）"], [
        [d, n, fmt(r["id_diff_vs_hjb_grad"]), fmt(r["ood_diff_vs_hjb_grad"]),
         fmt(100*(r["ood_hit_rate"]-rs[GRAD]["ood_hit_rate"])), fmt(r["cpu1_p50_us"])]
        for d, rs in by_dim.items() for n, r in rs.items() if GRAD in rs and n in (DIRECT, ONE)])
    lines += ["## 显式二阶导与随机伴随求解", "",
              "PINN 逐速度坐标求二阶导，拟合 PDE 残差。随机求解器用噪声补偿的 Bellman 目标和冻结动作的路径伴随导数训练值网络，避免显式空间 Hessian，训练仍需参数与状态的混合导数。"
              "图中使用 fit.train_s 的单种子均值；CSV 的 offline_s_mean 还包括生产脚本计入的预计算。高维精度用闭环成本衡量，四维另有网格误差。"]
    table(lines, ["d", "训练方法", "训练秒数", "ID 成本", "OOD 成本", "相对网格值误差"], [
        [d, n, fmt(r["train_s"]), fmt(r["id_cost_mean"]), fmt(r["ood_cost_mean"]), fmt(r["grid_value_rel"])]
        for d, rs in by_dim.items() for n, r in rs.items() if n in (DIRECT, PINN, GRAD)])
    lines += ["## 信息松弛与逐路径区间下界", "",
              "松弛允许预知扰动，目标从路径成本扣除由左端值梯度构造的鞅增量。对适应控制该增量期望为零，取全局路径下确界后求期望可给出下界。"
              "非凸局部搜索仅产生候选目标，可能高于全局下确界，不能认证最优性差距。另一路径计算在零惩罚松弛下用可达区间逐项下估非负成本，"
              "区间过宽时后续贡献取零。认证对应离散模型的逐路径下界；其有限样本均值仍有抽样误差。"]
    table(lines, ["d", "域", "训练种子", "路径数", "热启动均值", "局部目标均值", "局部 SE", "区间下界均值", "下界 SE"], [
        [d, dom, entry["seed"], len(v["certified_path_lower"]), fmt(mean(v["warm_start_objective"])),
         fmt(v["local_mean"]), fmt(v["local_se"]), fmt(v["lower_mean"]), fmt(v["lower_se"])]
        for d, dim in dims.items() for entry in dim["dual"] for dom, v in entry["domains"].items()])
    meta = {k: v for k, v in result.items() if k not in ("dimensions", "command")}
    meta["path_seeds_by_dimension"] = {d: dim["path_seeds"] for d, dim in dims.items()}
    lines += ["## 环境、配置与复算", "", "```json", json.dumps(meta, ensure_ascii=False, indent=2), "```", "",
              "原始运行命令如下。重新训练时将输出位置指向空目录。", "", "```text", result["command"], "```", ""]
    return "\n".join(lines)


def generate(out: Path):
    out = Path(out).resolve()
    result = json.loads((out / "results.json").read_text(encoding="utf-8"))
    dims = {dim["d"]: dim for dim in sorted(result["dimensions"], key=lambda v: v["d"])}
    rows = {d: summarize(dim) for d, dim in dims.items()}
    report = out / "report"
    report.mkdir(exist_ok=True)
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(r for group in rows.values() for r in group.values())
    picture = report / "advantage_scaling.png"
    plot(picture, rows, dims)
    (report / "hjb_advantage.md").write_text(markdown(result, dims, rows, picture.name), encoding="utf-8")
    if result["mode"] == "full" and result.get("complete") is True:
        root = Path(__file__).resolve().parents[1] / "results"
        root.mkdir(exist_ok=True)
        try:
            link = quote(Path(os.path.relpath(picture, root)).as_posix())
        except ValueError:  # Windows 跨盘没有相对路径。
            link = picture.as_uri()
        (root / "hjb_advantage.md").write_text(markdown(result, dims, rows, link), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    generate(parser.parse_args().out)
