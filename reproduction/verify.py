"""Recompute the paper's tables in a temporary directory. No network or training."""
import csv
import hashlib
import math
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PAPER = ROOT / "paper" / "beam_control"


def compare_table(expected, actual):
    with expected.open(encoding="utf-8-sig", newline="") as left, actual.open(encoding="utf-8-sig", newline="") as right:
        for row_number, (a, b) in enumerate(zip(csv.reader(left), csv.reader(right), strict=True), 1):
            for i, (x, y) in enumerate(zip(a, b, strict=True), 1):
                if x == y:
                    continue
                try:
                    if math.isclose(float(x), float(y), rel_tol=1e-8, abs_tol=1e-9):
                        continue
                except ValueError:
                    pass
                raise ValueError(f"{expected.name} row {row_number} column {i}: {x!r} vs {y!r}")


def replay(work):
    archive = HERE / "beam-data.zip"
    if hashlib.sha256(archive.read_bytes()).hexdigest() != (HERE / "SHA256SUMS").read_text().split()[0]:
        raise ValueError("beam-data.zip checksum mismatch")
    with ZipFile(archive) as z:
        for member in z.namelist():
            path = (work / member).resolve()
            if not path.is_relative_to(work) or path.suffix not in {".csv", ".npz", ".json"}:
                raise ValueError(member)
        z.extractall(work)
    shutil.copytree(PAPER / "data", work / "data")
    results = work / "unified"
    results.mkdir()
    for source in (PAPER / "unified").glob("*.npz"):
        shutil.copyfile(source, results / source.name)
    checks = {
        "check_unified.py": PAPER / "check_unified.py",
        "beam_budget_audit.py": ROOT / "experiments" / "beam_budget_audit.py",
        "rollouts/check.py": HERE / "check_rollouts.py",
        "check_logic.py": PAPER / "check_logic.py",
        "check_logloss.py": PAPER / "check_logloss.py",
        "check.py": PAPER / "check.py",
    }
    for name, source in checks.items():
        shutil.copyfile(source, work / name)
        print(f"Running {name}", flush=True)
        subprocess.run([sys.executable, "-I", name], cwd=work, check=True)
    tables = sorted((PAPER / "unified").glob("*.csv"))
    for expected in tables:
        compare_table(expected, results / expected.name)
    print(f"Verified {len(tables)} unified CSV tables and {len(checks)} replay scripts.")


if __name__ == "__main__":
    with TemporaryDirectory(prefix="beam-replay-") as tmp:
        replay(Path(tmp).resolve())
