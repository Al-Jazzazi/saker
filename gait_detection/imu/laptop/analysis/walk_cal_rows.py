"""Board WALK calibration (walk_cal binary = GaitFsm.h analyseWalk) on the first 12 s of each
walking task, gyro bias from the first 300 stand samples. Prints CSV rows for
results/walk_cal_thresholds.csv.  Usage: walk_cal_rows.py REC [REC ...]"""
import csv
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import saker_data as sd  # noqa: E402


def rows(rec):
    name = sd.ALL[rec]
    with open(sd.DATA / (name + ".csv")) as f:
        r = list(csv.DictReader(f))
    t = sd.board_ms(rec, [float(x["t_ms"]) for x in r]) / 1000
    task = np.array([x["task"] for x in r])
    g = {k: np.stack([np.array([float(x[f"{k}_g{a}"]) for x in r]) for a in "xyz"], 1) for k in ("shank", "thigh")}
    stand = np.flatnonzero(task == "stand")[:300]
    for k in g:
        g[k] = g[k] - g[k][stand].mean(0)
    out = []
    for part in ("walk_normal", "walk_slow", "walk_fast"):
        idx = np.flatnonzero(task == part)
        if not len(idx):
            continue
        m = idx[t[idx] < t[idx[0]] + 12.0]
        txt = "\n".join(" ".join(f"{v:.3f}" for v in np.r_[g["shank"][i], g["thigh"][i]]) for i in m)
        res = subprocess.run([str(HERE / "walk_cal")], input=txt, capture_output=True, text=True).stdout.split()
        st, sp, pp, se, pe, hs, n, sa, ta = res
        out.append([name + ".csv", part, round(float(se)), round(float(pe)), round(float(hs)), round(float(sp)),
                    round(float(pp)), n, sa, ta, st])
    return out


if __name__ == "__main__":
    w = csv.writer(sys.stdout)
    for rec in sys.argv[1:]:
        w.writerows(rows(rec))
