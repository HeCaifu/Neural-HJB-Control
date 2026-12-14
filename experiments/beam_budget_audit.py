"""Paired post-hoc comparison of archived forecast counts. No training or calibration."""
from pathlib import Path
from statistics import NormalDist
import argparse
import csv
import hashlib
import json
import platform
import sys
import numpy as np

FOLDER = "20261213_beam_equal_v1/test"
NAMES = ["N_128_0_0", "M_128_2_0", "N_512_0_0", "M_512_2_0"]
CONTRASTS = {"N128-M128": [1,-1,0,0], "N512-M512": [0,0,1,-1],
             "N512-N128": [-1,0,1,0], "M512-M128": [0,-1,0,1],
             "change_in_gap": [-1,1,1,-1]}


def records(source):
    batches = []
    paths = []
    with (source / "scores.csv").open(encoding="utf8") as f:
        scores = {r["method"]: r for r in csv.DictReader(f)}
    for i in range(4):
        vals = []
        for tag in NAMES:
            path = source / f"part{i}" / (tag + ".npz")
            paths.append(path)
            with np.load(path, allow_pickle=False) as saved:
                if not vals:
                    route, steps = saved["route"], saved["steps"]
                np.testing.assert_array_equal(route, saved["route"])
                np.testing.assert_array_equal(steps, saved["steps"])
                d = saved["peak"].astype(float)
                h = (d > 0).astype(float)
                k = .009 * (saved["actions"].astype(float)**2).sum(1)
                np.testing.assert_array_equal(h, saved["hit"])
                np.testing.assert_allclose(k, saved["effort"], atol=1e-12, rtol=1e-9)
                vals.append(np.array([h, d/.02, .25*(d/.02)**2, .4*k]))
        batches.append(np.array(vals))
    terms = np.concatenate(batches, axis=2)
    assert terms.shape == (4,4,32764)
    success = 100 * (1-terms[:,0,:])
    loss = terms.sum(axis=1)
    for i, tag in enumerate(NAMES):
        np.testing.assert_allclose([success[i].mean(),loss[i].mean()],
                                   [float(scores[tag][k]) for k in ["success","joint_loss"]],
                                   atol=1e-12, rtol=1e-9)
    quantile = NormalDist().inv_cdf(1 - .05/(2*len(CONTRASTS)*2))
    rows = []
    for name, weights in CONTRASTS.items():
        for col, y in [("success_pp",success), ("loss",loss)]:
            diff = np.array(weights) @ y
            half = quantile * diff.std(ddof=1) / np.sqrt(len(diff))
            rows.append(dict(contrast=name, metric=col, estimate=diff.mean(),
                             lower=diff.mean()-half, upper=diff.mean()+half))
    terms_out = []
    for i, tag in enumerate(NAMES):
        terms_out.append(dict(method=tag, hits=int(terms[i,0].sum()), success=success[i].mean(),
                              loss=loss[i].mean(), **dict(zip(("failure","linear","square","effort"),
                                                            terms[i].mean(axis=1)))))
    return {"budget": rows, "terms": terms_out}, paths + [source/"scores.csv"]


def main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    rows, paths = records(Path("results/windows_rtx5060laptop_cuda128") / FOLDER)
    meta = dict(command=sys.argv, python=sys.version, numpy=np.__version__, os=platform.platform(),
                seed_start=7813901, seed_stride=1009, n=32764, training_seed=194,
                note="Archived trials only. Normal approximation, Bonferroni over ten contrasts.",
                inputs={p.as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in paths+[Path(__file__).resolve().relative_to(Path.cwd())]})
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/"meta.json").write_text(json.dumps(meta, indent=2),encoding="utf8")
    for name, vals in rows.items():
        with (args.out/(name+".csv")).open("w", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, fieldnames=vals[0])
            writer.writeheader()
            writer.writerows(vals)


if __name__ == "__main__":
    if Path("rollouts/data").is_dir() and len(sys.argv) == 1:
        tables, _ = records(Path("rollouts/data")/FOLDER)
        for name, vals in tables.items():
            with Path("data",name+".csv").open(encoding="utf8") as f:
                saved = list(csv.DictReader(f))
            assert len(saved) == len(vals)
            for a,b in zip(vals,saved):
                for k,v in a.items():
                    if isinstance(v,str):
                        assert v == b[k]
                    else:
                        np.testing.assert_allclose(v,float(b[k]),atol=1e-10,rtol=1e-10)
        print("Budget and loss decomposition checks passed.")
    else:
        main(sys.argv[1:])
