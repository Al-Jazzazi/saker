"""Held-out validation on a new person (the stranger, SR1).

Nothing from SR1 is used for training or for picking settings. Every method is
built exactly as in benchmark.py, with all 7 benchmark recordings as training data:
  - FSM: the board's WALK calibration on the first 12 s of SR1's walk_normal;
  - ML: all model families (+ heel-strike gate), settings picked on one held-out
    training recording; two variants: 'tuned' (network size/weighting and
    debounce picked on validation AL1, like the leave-one-recording-out folds)
    and 'fixed' (first network setting, debounce picked on validation YL2, like
    the leave-one-person-out folds);
  - online learning for every model on the first 12 / 30 s (6 / 20 too for the
    neural nets) of SR1's walk_normal, labels from the hand marks, the FSM or
    the offline rule.
Test set: the benchmark rule, everything after walk_normal start + 30 s.
If the recording has a slow walk BEFORE its walk_normal (the first SR1 did), that
stretch is scored separately for the methods that do not adapt (online-learning runs
would be scored on data that came before their fine-tuning window). The current SR1
follows the standard order, so its walk_slow is part of the test set (per-task scores).
Usage: stranger_validation.py run    -> results/stranger/raw_results.npz
       stranger_validation.py score  -> results/stranger/*.csv, summary.json
SMOKE=1 makes a fast, low-quality run for testing the code only.
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze as A  # noqa: E402
import benchmark as B  # noqa: E402
import labels as lb  # noqa: E402
import methods as M  # noqa: E402
import saker_data as sd  # noqa: E402
import scoring as S  # noqa: E402

TEST = "SR1"
# Stretches excluded from scoring: treated as 'unclear', so not scored and detections ignored.
# SR1 (2026-12-10): during walk_fast the IMUs were handled and refitted (from 260.40 s) and the
# sender restarted (no samples 267.99-270.35 s); afterwards the shank sensor sits reversed on the
# leg (gravity direction changed, shank rate anti-correlated with the thigh), and the board's own
# WALK axis detection on the walking after the restart keeps the old sign (it counts 17 "steps" in
# 12 s). So everything from 260.40 s to the end (rest of walk_fast, turns, stop_go, final stand)
# is left out of scoring.
EXCLUDE = {"SR1": [[260.40, 450.10]]}
_load_marks = lb.load_marks


def _marks_with_exclusions(rec, kind="merged"):
    m = _load_marks(rec, kind)
    if rec in EXCLUDE:
        # unclear: detections there are ignored and samples unlabelled; marks there are dropped,
        # so they are not scored either
        inside = lambda t: any(a <= t < b for a, b in EXCLUDE[rec])
        m = dict(m, unclear=sorted(m.get("unclear", []) + EXCLUDE[rec]),
                 events=[e for e in m["events"] if not inside(e["t"])])
    return m


lb.load_marks = _marks_with_exclusions
OUT = sd.LAPTOP / "results" / ("stranger_smoke" if os.environ.get("SMOKE") else "stranger")
JOBS = [dict(variant="tuned", scheme="loro", val="AL1"), dict(variant="fixed", scheme="lopo", val="YL2")]

if os.environ.get("SMOKE"):
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    B.EPOCHS, B.X_LIST, B.ZOO_X = 2, (12,), (12,)
    B.CONFIGS = B.CONFIGS[:2]
    B.ZOO["rf"] = lambda: RandomForestClassifier(10, max_depth=8, class_weight="balanced_subsample", random_state=0)
    B.ZOO["hgb"] = lambda: HistGradientBoostingClassifier(max_iter=20, class_weight="balanced", random_state=0)


def fold(job):
    res = B.run_fold(dict(scheme=job["scheme"], test=TEST, train=list(B.RECS), val=job["val"]))
    res["scheme"] = job["variant"]
    return res


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    R = B.prep(TEST)
    results = {"fsm": {TEST: B.run_fsm_all(R)}, "folds": []}
    if slow_before_setup(R.task, R.tg):
        # FSM on the slow walk that precedes walk_normal, with the same (walk_normal) calibration
        t_slow = R.tg[np.flatnonzero(R.task == "walk_slow")[0]]
        ph, ev = M.run_fsm(R, results["fsm"][TEST]["thr"], t_slow, R.walk0)
        results["fsm_slow"] = {TEST: dict(phase=ph.astype(np.int8), ev=ev)}
    with ProcessPoolExecutor(len(JOBS)) as ex:
        for res in ex.map(fold, JOBS):
            np.save(OUT / f"fold_{res['scheme']}.npy", res, allow_pickle=True)
            print("done", res["scheme"], "cfg", res["cfg"], "debounce", res["debounce"], flush=True)
            results["folds"].append(res)
    np.savez_compressed(OUT / "raw_results.npz", results=np.array([results], dtype=object))
    print("saved", OUT / "raw_results.npz")


def slow_before_setup(task, tg):
    """True if a walk_slow stretch starts before walk_normal."""
    slow = np.flatnonzero(task == "walk_slow")
    return len(slow) > 0 and tg[slow[0]] < tg[np.flatnonzero(task == "walk_normal")[0]]


class SlowLite(A.Lite):
    """Same recording, scored only on the walk_slow stretch before walk_normal."""
    def __init__(self, rec):
        super().__init__(rec)
        idx = np.flatnonzero(self.task == "walk_slow")
        a, b = self.tg[idx[0]], self.tg[idx[-1]] + 0.01
        self.setup_end = a
        self.test_mask = (self.tg >= a) & (self.tg < b) & (self.tg < self.tg[np.flatnonzero(self.task == "walk_normal")[0]]) & self.received
        self.ev = S.event_sets(self.marks, a, b)
        self.block = np.floor((self.tg - a) / A.BLOCK_S).astype(int)


def score():
    raw = np.load(OUT / "raw_results.npz", allow_pickle=True)["results"][0]
    runs = A.method_runs(raw)
    L = A.Lite(TEST)
    Ls_ = SlowLite(TEST) if "fsm_slow" in raw else None
    rows, task_rows, slow_rows, summary = [], [], [], {"methods": {}, "per_task": {}, "slow_walk": {}}
    for name, rm in runs.items():
        p = A.pooled(rm, {TEST: L})
        summary["methods"][name] = p
        rows.append(A.flat(name, TEST, p))
        for task in A.TASKS:
            if (L.test_mask & (L.task == task)).any():
                pt = A.pooled(rm, {TEST: L}, task)
                summary["per_task"].setdefault(name, {})[task] = pt
                task_rows.append(A.flat(name, task, pt))
        if Ls_ is not None and "online" not in name and Ls_.test_mask.any():
            src = raw["fsm_slow"] if name == "fsm" else rm
            try:
                ps = A.pooled(src, {TEST: Ls_})
            except ValueError:
                continue
            summary["slow_walk"][name] = ps
            slow_rows.append(A.flat(name, "walk_slow_before_setup", ps))
    A.write_table(OUT / "stranger_scores.csv", rows)
    A.write_table(OUT / "stranger_scores_by_task.csv", task_rows)
    if slow_rows:
        A.write_table(OUT / "stranger_slow_walk.csv", slow_rows)
    key = [m for m in ["fsm", "ml@tuned", "rf@tuned", "hgb@tuned", "mlp_shank@tuned", "ml+gate@tuned", "rf+gate@tuned",
                       "rf_online_manual_30@tuned", "online_manual_30@tuned", "online_manual_30+gate@tuned",
                       "ml@fixed", "rf@fixed", "hgb@fixed"] if m in runs]
    summary["ci"], summary["paired_diff"] = A.bootstrap(runs, {TEST: L}, key)
    # side by side with the main benchmark (new recording / new person), same metric definitions
    bench = json.load(open(sd.LAPTOP / "results" / "benchmark" / "summary.json"))["methods"]
    comp = []
    for name in runs:
        base = name.split("@")[0]
        p = summary["methods"][name]
        row = dict(method=name, stranger_macro_f1=round(p["phase"]["macro_f1"], 4),
                   stranger_HS_recall=round(p["events"]["HS"]["recall"], 4),
                   stranger_HS_fa_per_100=round(p["events"]["HS"]["fa_per_100"], 2),
                   stranger_HS_err_median_ms=round(p["events"]["HS"]["err_median_ms"], 1))
        for sc in ("loro", "lopo"):
            b = bench.get("fsm" if base == "fsm" else f"{base}@{sc}")
            if b:
                row[f"{sc}_macro_f1"] = round(b["phase"]["macro_f1"], 4)
                row[f"{sc}_HS_recall"] = round(b["events"]["HS"]["recall"], 4)
                row[f"{sc}_HS_fa_per_100"] = round(b["events"]["HS"]["fa_per_100"], 2)
        comp.append(row)
    A.write_table(OUT / "stranger_vs_benchmark.csv", comp)
    summary["folds"] = [{k: f[k] for k in ("scheme", "test", "val", "cfg", "debounce", "ft_choice", "n_params")}
                        for f in raw["folds"]]
    summary["fsm_thresholds"] = raw["fsm"][TEST]["thr"]
    summary["test_set"] = dict(setup_end=float(L.setup_end), test_samples=int(L.test_mask.sum()),
                               labelled=int((L.test_mask & (L.lab >= 0)).sum()),
                               **{f"sure_{k}": int(len(L.ev["sure"][k])) for k in S.TYPES})
    if Ls_ is not None:
        summary["test_set"].update(slow_samples=int(Ls_.test_mask.sum()), slow_sure_HS=int(len(Ls_.ev["sure"]["HS"])))

    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.floating, float)):
            return None if not np.isfinite(o) else float(o)
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.ndarray):
            return clean(o.tolist())
        return o
    json.dump(clean(summary), open(OUT / "summary.json", "w"), indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    {"run": run, "score": score}[sys.argv[1]]()
