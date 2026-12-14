"""Descriptive paired checks, no model fitting. Works in the project or the source bundle."""
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE / "rollouts/data"
if not BASE.is_dir():
    BASE = HERE.parents[1] / "results/windows_rtx5060laptop_cuda128"
EQ = BASE / "20261213_beam_equal_v1"
SAME = BASE / "20261213_beam_same_v1"


def read_paths(folder, tag, n):
    rows = []
    for i in range(4):
        with np.load(folder / f"part{i}" / f"{tag}.npz", allow_pickle=False) as a:
            np.testing.assert_array_equal(a["peak"] > 0, a["hit"])
            rows.append(np.column_stack([a[key] for key in ("route", "steps", "peak", "peak8")]))
    data = np.vstack(rows)
    assert data.shape == (n, 4) and np.isfinite(data).all() and data.min() >= 0
    return data


def compare(label, before, after):
    np.testing.assert_array_equal(before[:, :2], after[:, :2])
    x, y = before[:, 2], after[:, 2]
    a, b = x > 0, y > 0
    common = a & b
    saved, lost = a & ~b, ~a & b
    assert a.sum() - b.sum() == saved.sum() - lost.sum()
    for d, fail in [(x, a), (y, b)]:
        np.testing.assert_allclose(d.mean(), fail.mean() * d[fail].mean())
    print(label, "saved/new failures/both fail/net successes", saved.sum(), lost.sum(),
          common.sum(), saved.sum() - lost.sum())
    print("   mean peak all, before/after", x.mean(), y.mean(),
          "change (%)", 100 * (y.mean() / x.mean() - 1))
    print("   peak both fail, before/after", x[common].mean(), y[common].mean())
    print("   peak saved/new failures", x[saved].mean(), y[lost].mean())
    return int(saved.sum() - lost.sum())


if __name__ == "__main__":
    print("Python", sys.version.split()[0], "NumPy", np.__version__)
    for ctrl, old, joint, net in [("N", "n0", "joint", 651), ("M", "mpc_old_score", "mpc_joint", 857)]:
        node = read_paths(EQ / "old/paired" if old == "n0" else SAME / "paired", old, 32765)
        peak = read_paths(SAME / "paired", joint, 32765)
        gain = compare(ctrl + " node to joint", node, peak)
        assert gain == net
    cases = {}
    for ctrl, rounds in [("N", 0), ("M", 2)]:
        for count in (128, 512):
            name = f"{ctrl}{count}"
            rows = read_paths(EQ / "test", f"{ctrl}_{count}_{rounds}_0", 32764)
            cases[name] = rows
            h, h8 = rows[:, 2] > 0, rows[:, 3] > 0
            print(name, "full/low failures, missed/extra low alarms",
                  h.sum(), h8.sum(), (h & ~h8).sum(), (~h & h8).sum())
        gain = compare(ctrl + " 128 to 512", cases[ctrl + "128"], cases[ctrl + "512"])
        assert gain == (11 if ctrl == "N" else 232)
    for count, expected in [("128", 186), ("512", -35)]:
        gain = compare(count + " M to N", cases["M" + count], cases["N" + count])
        assert gain == expected
    print("All path-level identities passed.")
