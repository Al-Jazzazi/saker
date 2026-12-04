"""Input window (100 ms, 200 ms, 500 ms, 1 s) x model family, new recording and new person.

Same test set as benchmark.py (scored after walk_normal start + 30 s), same features
(size_study.features_hist limited to the window), same models as benchmark.ZOO plus
the MLP on both IMUs and on the shank only. Fixed settings (debounce 2, MLP 32-16),
so the 1 s row can differ by about 0.01 from the main benchmark, which tunes those
on a validation recording.
Usage: window_study.py  -> results/benchmark/window_study.csv
"""
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark as B  # noqa: E402
import methods as M  # noqa: E402
import saker_data as sd  # noqa: E402
import scoring as S  # noqa: E402
import size_study as Z  # noqa: E402

WINDOWS = (10, 20, 50, 100)   # samples at 100 Hz
MODELS = ("hgb", "rf", "mlp", "mlp_shank", "logreg", "linsvm")
NAMES = {"hgb": "Gradient boosting", "rf": "Random forest", "mlp": "Neural net, both IMUs",
         "mlp_shank": "Neural net, shank only", "logreg": "Logistic regression", "linsvm": "Linear SVM"}
SHANK = ("shank_sag", "shank_acc_dyn")


def feats(R, h, shank_only):
    """size_study.features_hist, optionally restricted to the shank signals."""
    keys = SHANK if shank_only else ("shank_sag", "thigh_sag", "shank_acc_dyn", "thigh_mag")
    cols = []
    for key in keys:
        x = R.sig[key]
        cols.append(x)
        cols += [x - M._lag(x, k) for k in M.LAGS if k < h]
        w = min(M.W_SHORT, h)
        if w >= 2:
            win = sliding_window_view(np.concatenate([np.full(w - 1, x[0]), x]), w)
            cols += [win.min(1), win.max(1), win.mean(1), win.std(1),
                     (w - 1 - win.argmax(1)).astype(float), (w - 1 - win.argmin(1)).astype(float)]
        if key in ("shank_sag", "thigh_sag"):
            for lw in M.W_LONG:
                if lw <= h:
                    v = sliding_window_view(np.concatenate([np.full(lw - 1, x[0]), x]), lw)
                    cols += [v.min(1), v.max(1), (lw - 1 - v.argmax(1)).astype(float),
                             (lw - 1 - v.argmin(1)).astype(float)]
    return np.stack(cols, 1).astype(np.float32)


def size_of(name, m, n_feat):
    if name in ("logreg", "linsvm"):
        clf = m[-1]
        n = clf.coef_.size + clf.intercept_.size + 2 * n_feat   # weights + scaler mean/scale
        return 4 * n, clf.coef_.size
    b, ops, _ = Z.size_of(m)
    return b, ops


def fit(name, X, y):
    if name.startswith("mlp"):
        return M.MLP(X.shape[1], (32, 16)).fit(X, y, epochs=B.EPOCHS, class_weight=M.balanced_weights(y))
    st = B.ZOO_STRIDE.get(name, 1)
    return B.ZOO[name]().fit(X[::st], y[::st])


def run(job):
    name, h, scheme = job
    R = {r: B.prep(r) for r in B.RECS}
    X = {r: feats(R[r], h, name == "mlp_shank") for r in B.RECS}
    cms, evs, sizes = [], [], []
    for test in B.RECS:
        train = [r for r in B.RECS if r != test and (scheme == "loro" or sd.PERSON[r] != sd.PERSON[test])]
        rows = [B.train_rows(R[r]) for r in train]
        m = fit(name, np.concatenate([X[r][k] for r, k in zip(train, rows)]),
                np.concatenate([R[r].lab[k] for r, k in zip(train, rows)]))
        T = R[test]
        ph = M.debounce(m.predict(X[test]).astype(int), Z.DEBOUNCE_K)
        cms.append(S.confusion(ph, T.lab, T.test_mask))
        evs.append(S.event_scores(M.events_from_phases(ph, T.tg), T.ev))
        sizes.append(size_of(name, m, X[test].shape[1]))
    p = S.phase_scores(np.sum(cms, 0))
    e = S.summarize_events(evs)
    return dict(model=NAMES[name], window_ms=10 * h, scheme=scheme, n_features=X[B.RECS[0]].shape[1],
                macro_f1=round(p["macro_f1"], 4), HS_recall=round(e["HS"]["recall"], 4),
                HS_false_per_100=round(e["HS"]["fa_per_100"], 1), HS_f1=round(e["HS"]["f1"], 4),
                size_kB=round(np.mean([s[0] for s in sizes]) / 1024, 1),
                ops_per_prediction=int(np.mean([s[1] for s in sizes])))


if __name__ == "__main__":
    jobs = [(n, h, s) for n in MODELS for h in WINDOWS for s in ("loro", "lopo")]
    jobs.sort(key=lambda j: j[0] != "rf")   # slowest first
    out = []
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", 7))) as ex:
        for r in ex.map(run, jobs):
            out.append(r)
            print(r["model"], r["window_ms"], r["scheme"], r["macro_f1"], r["HS_false_per_100"], r["size_kB"], flush=True)
    out.sort(key=lambda r: (MODELS.index(next(k for k, v in NAMES.items() if v == r["model"])), r["window_ms"], r["scheme"]))
    with open(B.OUT / "window_study.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print("wrote", B.OUT / "window_study.csv")
