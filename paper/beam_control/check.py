"""Recalculate paired contrasts from the 4-D paths and check the later study tables.
Run with Python 3.10+ and NumPy. Does not load weights or train a model.
"""
import csv
import json
import math
from pathlib import Path
from statistics import NormalDist

import numpy as np

DATA = Path(__file__).resolve().parent / "data"


def table(name, **keys):
    with (DATA / (name + ".csv")).open(encoding="utf-8-sig", newline="") as stream:
        return [r for r in csv.DictReader(stream)
                if all(r[k] == v for k, v in keys.items())]


def one(rows, **keys):
    found = [r for r in rows if all(r[k] == v for k, v in keys.items())]
    assert len(found) == 1, keys
    return found[0]


def same(a, b, tol=2e-9):
    assert math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol), (a, b)


def obj(name):
    return json.loads((DATA / (name + ".json")).read_text(encoding="utf-8"))


def bounds():
    keys = dict(steps="16", sigma="0.36", cap="1.1")
    values = table("bound_values", **keys)
    grid = one(values, method="tight33")
    for r in table("bounds", **keys):
        base = float(one(values, method=r["base"])["cost"])
        for col, name in [("cost", "save_pct"), ("dual_lower", "ideal_upper_est_pct")]:
            same(100 * (1 - float(grid[col]) / base), r[name])
        assert float(r["ideal_family_lower_pct"]) <= float(r["save_pct"]) <= \
               float(r["ideal_upper_est_pct"]) <= float(r["ideal_family_upper_pct"])
    cov = one(table("bounds", **keys), base="cov")
    assert round(float(cov["ideal_upper_est_pct"]), 3) == 0.485
    limits = obj("limits")["rows"]
    mid, tight = (one(limits, case=c) for c in ["middle", "tight"])
    same(grid["dual_lower"], mid["mean_dual"])
    assert round(mid["max_extra_pct_upper"], 3) == 0.098
    assert tight["undecided"] == 0 and tight["impossible"] == 2341
    assert round(100 * (1 - tight["impossible"] / tight["paths"]), 2) == 42.85
    print("Table 4: cost bounds and pathwise feasibility OK")


def four_dim():
    pairs, stats = table("pairs"), table("stats")
    assert len(pairs) == 15 and len(stats) == 18
    z = NormalDist().inv_cdf(1 - 0.05 / 60)
    same(z, obj("meta")["z"])
    with np.load(DATA / "paired_inputs.npz", allow_pickle=False) as data:
        for r in stats:
            prefix = r["case"] + "_" + r["method"]
            hit, cost = [data[prefix + "_" + k] for k in ["hit", "cost"]]
            assert hit.shape == cost.shape == (8192,)
            same(r["success"], 100 * (1 - hit.mean()))
            same(r["cost"], cost.mean())
            same(r["cost"], sum(float(r[k]) for k in ["quad", "penalty", "terminal", "effort"]))
        for r in pairs:
            ref, net = (r["case"] + "_" + name for name in (r["reference"], "neural"))
            x, y = data[net + "_cost"], data[ref + "_cost"]
            delta = 100 * (data[ref + "_hit"] - data[net + "_hit"])
            ratio = x.mean() / y.mean()
            for key, point, vec in [("success", delta.mean(), delta),
                                    ("saving", 100*(1-ratio), 100*(ratio*y-x)/y.mean())]:
                margin = z * vec.std(ddof=1) / np.sqrt(vec.size)
                same(r[key], point)
                same(r[key + "_lo"], point - margin)
                same(r[key + "_hi"], point + margin)
            sign = int(float(r["success_lo"]) > 0) - int(float(r["success_hi"]) < 0)
            assert sign == dict(lqr=1, det=1, gauss=-1, cov=-1, grid=0)[r["reference"]]
    trace = table("trace")
    clip = obj("meta")["illustration"]
    assert [int(r["index"]) for r in trace if float(r["neural"]) > 0] == [85, 86, 87]
    assert max(float(r["gauss"]) for r in trace) < 0
    same(trace[86]["neural"], clip["neural"]["peak"])
    assert clip["neural"]["penalty"] == clip["gauss"]["hit"] == 0
    assert clip["neural"]["cost"] < clip["gauss"]["cost"]
    print("Table 1 and Figures 2-3: 30 intervals, direction of success effects, trace OK")


def crossing():
    for name, n in [("paired", 32765), ("fresh", 8192)]:
        rows = table(name)
        rates = {}
        for r in rows:
            assert int(r["n"]) == n
            rates[r["method"]] = 100 * (1 - int(r["hits"]) / n)
            same(float(r["conditional"]) * float(r["risk"]), r["mean_peak"])
        effects = table(name + "_effects", metric="success_pp")
        assert len(effects) == 5
        for r in effects:
            if r["contrast"] == "interaction":
                point = rates["n1"] - rates["n0"] - rates["m1"] + rates["m0"]
            else:
                a, b = r["contrast"].split("-")
                point = rates[a] - rates[b]
            same(point, r["diff"])
            assert float(r["lo"]) <= point <= float(r["hi"])
        assert (float(one(effects, contrast="n1-m1")["lo"]) > 0) == (name == "paired")
    print("Table 2 and Figure 4: within-method, within-objective and interaction effects OK")


def thresholds():
    n, m = (obj("lock")["selected"][key]["tag"] for key in ["N", "M"])
    assert (n, m) == ("N_128_0_0.006", "M_512_2_0.018")
    cal = table("cal")
    assert len(cal) == 32
    for tag in (n, m):
        candidates = [r for r in cal if r["method"][0] == tag[0] and r["buffer_ok"] == "True"]
        assert min(candidates, key=lambda row: float(row["effort"]))["method"] == tag
    for name in ["test", "fine"]:
        rows = table(name)
        for r in rows:
            assert int(r["n"]) == 32764
            same(r["success"], 100 * (1 - int(r["hits"]) / 32764))
            same(float(r["conditional"]) * float(r["risk"]), r["mean_peak"])
            same(r["success_lower"], float(r["success"]) - NormalDist().inv_cdf(.99) * float(r["se_success"]))
            same(r["severity_upper"], float(r["conditional"]) + NormalDist().inv_cdf(.99) * float(r["se_cond"]))
            passed = float(r["success_lower"]) >= 93 and float(r["severity_upper"]) <= .022
            assert passed == (r["main_bound"] == "True")
        pairs = table(name + "_pairs")
        for r in pairs:
            a, b = [one(rows, method=r[k]) for k in ("left", "right")]
            metric = "success" if r["metric"] == "success_pp" else r["metric"]
            x, y = float(a[metric]), float(b[metric])
            same(x - y, r["diff"])
            same(x / y - 1, r["relative"])
        if name == "test":
            main = [one(rows, method=k) for k in (n, m)]
            assert all(r["main_bound"] == "True" for r in main)
            assert [float(r["severity_upper"]) <= .020 for r in main] == [False, True]
            assert int(main[1]["hits"]) - int(main[0]["hits"]) == 12
            for size, expected in [(128, .568), (512, -.107)]:
                rate = one(pairs, left=f"N_{size}_0_0", right=f"M_{size}_2_0", metric="success_pp")
                assert round(float(rate["diff"]), 3) == expected
                assert (float(rate["lo"]) <= 0 <= float(rate["hi"])) == (size == 512)
            peak = one(pairs, left=n, right=m, metric="conditional")
            assert round(100 * float(peak["relative"]), 2) == 8.02
        else:
            assert one(rows, method="M_512_0_0.02989645")["main_bound"] == "False"
        cost = one([p for p in pairs if p["right"].startswith("M_512_2_")
                    and p["left"].startswith("N_128_")], metric="effort")
        assert float(cost["hi"]) < 0
        assert round(-100 * float(cost["relative"]), 2) == (2.36 if name == "test" else 1.98)
    print("Tables 3, 6 and S3: selected controls, successes, quality limits and price sensitivity OK")


def latency():
    for name in ["time", "recheck"]:
        raw = table(name + "_raw")
        for r in table(name, trial="-1"):
            t = np.array([float(a["us"]) for a in raw if a["method"] == r["method"]]) / 1000
            assert len(t) == int(r["n"]) == 3072
            same(np.median(t), r["median_ms"])
            same(np.percentile(t, 95), r["p95_ms"])
    def actions(tag):
        return {(r["trial"], r["index"]): r["action"] for r in raw if r["method"] == tag}
    orig = actions("M_512_2_0.018")
    assert len(orig) == 3072 and orig == actions("merged_M_512_2_0.018")
    print("Figure 5: individual timings, P50/P95 and action equality OK")


def matching():
    for plan, ref, saving, equivalent in [("base_pair_policy", "policy", -2.83, True),
                                         ("single", "policy", -1.25, True),
                                         ("dense_recovery_match", "mpc", 1.26, True),
                                         ("dense_recovery_match", "dense", 9.61, False)]:
        rows = table("four", plan=plan)
        x, y = [one(rows, method=k) for k in ("value", ref)]
        assert x["n"] == y["n"] == "32765"
        diffs = table("four_diffs", plan=plan, reference=ref)
        ok = True
        for k, limit in [("success", .5), ("cond", .002)]:
            r = one(diffs, metric=k)
            same(float(x[k]) - float(y[k]), r["diff"])
            ok = ok and -limit <= float(r["lo9"]) <= float(r["hi9"]) <= limit
        assert ok == equivalent
        effect = one(diffs, metric="K_saved_pct")
        same(100 * (1 - float(x["K"]) / float(y["K"])), effect["diff"])
        assert round(float(effect["diff"]), 2) == saving
    t = table("four_times", plan="base_pair_policy")
    assert round(float(one(t, method="value")["p50_us"]) /
                 float(one(t, method="policy")["p50_us"]), 1) == 14.1
    print("Tables 7 and C1: conditional equivalence, savings and policy timing ratio OK")


def optimality_and_budget():
    with np.load(DATA / "bounds_inputs.npz", allow_pickle=False) as f:
        for dim in (4,64):
            for row in table("bound"+str(dim)):
                m = row["method"]
                if dim == 4 and (row["case"] != "middle" or m not in ("lqr","det","gauss","cov")):
                    continue
                baseline = f[m + ("_cost_4" if dim == 4 else "_cost")]
                feasible = f["grid_cost_4" if dim == 4 else "neural64_cost"]
                lower = f["dual" + str(dim)]
                assert baseline.size == lower.size == feasible.size == 4096
                assert np.all(lower <= feasible + 1e-12)
                z = NormalDist().inv_cdf(1-.025/int(row["nref"]))
                for x, name in [(baseline,"cost"),(feasible,"feasible"),(lower,"dual")]:
                    same(x.mean(),row[name])
                for vec, key, end, sign in [(lower,"upper_est_pct","hi_pct",1),
                                             (feasible,"achieved_pct","lo_pct",-1)]:
                    ratio = vec.mean()/baseline.mean()
                    gain = 100*(1-ratio)
                    se = 100*(vec-ratio*baseline).std(ddof=1)/baseline.mean()/math.sqrt(len(vec))
                    same(gain,row[key])
                    same(max(0,gain+sign*z*se),row[end])
        for r in table("dimensions"):
            for k in ["cost","hit","peak","effort"]:
                same(r[k],f[r["method"]+r["dim"]+"_"+k].mean())
        assert round(100*(f["neural64_hit"]-f["cov64_hit"]).mean(),2) == 2.31
    rows = table("terms")
    for r in rows:
        same(sum(float(r[n]) for n in ["failure","linear","square","effort"]), r["loss"])
        s = one(table("test"),method=r["method"])
        same(s["joint_loss"],r["loss"])
        same(s["hits"],r["hits"])
    pairs = table("budget")
    assert len(pairs) == 10
    assert float(one(pairs,contrast="N128-M128",metric="loss")["upper"]) < 0
    assert float(one(pairs,contrast="N512-M512",metric="loss")["lower"]) > 0
    assert float(one(pairs,contrast="change_in_gap",metric="success_pp")["upper"]) < 0
    print("Tables 3-5: paired loss, 4-D and 64-D optimality intervals and dimensions OK")


def interpretation():
    # Keep the grid certificate, the neural result and the timing comparison distinct.
    grid = one(table("bound4", case="middle"), method="cov")
    assert round(float(grid["achieved_pct"]), 3) == 0.399
    for name, base, method, gain in [("bound4", "cov", "one", 0.400),
                                     ("bound64", "cov64", "neural64", 0.273)]:
        rows = table(name, case="middle") if name == "bound4" else table(name)
        b, v = [float(one(rows, method=m)["cost"]) for m in [base, method]]
        assert round(100 * (1-v/b), 3) == gain
    hybrid = table("hybrid", case="middle", mode="nominal", batch="trial")
    s, t = [float(one(hybrid, method=m)["hit"]) for m in ["one", "gauss_2_nn"]]
    assert round(100 * (s-t), 2) == 2.03
    for case, errors in [("mild", (0.082, 0.794, 0.296, 0.194)),
                         ("middle", (0.218, 2.192, 0.883, 0.494)),
                         ("tight", (0.400, 2.078, 0.620, 0.715))]:
        row = one(table("network", case=case), method="value")
        deriv = one(table("derivative", case=case), method="value")
        vals = row["value_rel"], row["projected_rel"], deriv["dcontinuation_rel"], row["action_rel"]
        assert tuple(round(100*float(x), 3) for x in vals) == errors
    a, b = "N_128_0_0", "M_512_2_0"
    n, m = [one(table("test"), method=tag) for tag in [a, b]]
    assert round(100*(1-float(m["joint_loss"])/float(n["joint_loss"])), 2) == 6.74
    assert round(100*(float(m["effort"])/float(n["effort"])-1), 2) == 13.73
    x, y = [float(one(table("time", trial="-1"), method=tag)["median_ms"]) for tag in [a, b]]
    assert round(x-y, 3) == 0.028
    print("Sections 4.3 and 6.1-6.4: neural savings, table S1a errors, hybrid and cross-budget comparisons OK")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run this audit without -O")
    for check in (bounds, four_dim, crossing, thresholds, latency, matching, optimality_and_budget, interpretation):
        check()
