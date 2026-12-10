"""Two figures for the final report, drawn from the stored benchmark outputs.

  trace_overlay.png       5 s of normal walking from a test portion (YL3, 53-58 s):
                          shank angular velocity with the FSM thresholds, the annotated
                          events, the FSM detections, and phase ribbons for the
                          annotation, the FSM and the random forest (new recording).
  confusion_matrices.png  row-normalised phase confusion matrices over the shared test
                          set for the FSM, MLP, random forest and gradient boosting
                          (all "new recording" = leave-one-recording-out folds).

Nothing is retrained: the per-sample phases stored by benchmark.py in
results/benchmark/raw_results.npz are scored against the merged manual labels.
The script also checks that the confusion counts reproduce the published
macro F1 (summary.json / Table tab:mainresults).
Usage: report_figures.py   -> results/benchmark/figures/
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import labels as lb  # noqa: E402
import methods as M  # noqa: E402
import saker_data as sd  # noqa: E402
import scoring as S  # noqa: E402

BENCH = sd.LAPTOP / "results" / "benchmark"
FIG = BENCH / "figures"
CM = 1 / 2.54

TRACE_REC, TRACE_T0, TRACE_S = "YL3", 53.0, 5.0   # walk_normal, test portion, no unclear span
# Same methods and folds as Table tab:mainresults ("new recording" = leave-one-recording-out).
METHODS = [("fsm", "FSM (12 s calibration)"), ("ml@loro", "MLP, new recording"),
           ("rf@loro", "Random forest, new recording"), ("hgb@loro", "Gradient boosting, new recording")]
PUBLISHED = {"fsm": 0.588, "ml@loro": 0.879, "rf@loro": 0.901, "hgb@loro": 0.897}

PHASES = ["STANCE", "PRE_SWING", "SWING", "TERMINAL_SWING"]   # firmware / report names
# Same hues as the report's gait-cycle figure (grey, orange, blue, green), one step deeper so
# neighbouring phases stay apart for colour-blind readers (checked with the dataviz validator).
PHASE_COL = ["#a8a8a8", "#f39c3c", "#4a8fd4", "#5cb85c"]
EVENT_PHASE = {"HS": 0, "PO": 1, "TO": 2, "MS": 3}       # the phase each event opens
EVENT_COL = {"HS": "#4d4d4d", "PO": "#d9771a", "TO": "#2f6fb3", "MS": "#3d8f40"}
EVENT_MARK = {"HS": "v", "PO": "D", "TO": "^", "MS": "o"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "legend.fontsize": 8, "font.family": "DejaVu Sans",
                     "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK})


def load_runs():
    raw = np.load(BENCH / "raw_results.npz", allow_pickle=True)["results"][0]
    runs = {"fsm": dict(raw["fsm"])}
    for f in raw["folds"]:
        for k, v in f["runs"].items():
            runs.setdefault(f"{k}@{f['scheme']}", {})[f["test"]] = v
    return runs


# ---------------------------------------------------------------- confusion matrices

def confusion_matrices(runs):
    """Pooled 4x4 counts per method over the shared test set, recomputed from the stored phases."""
    cms = {m: np.zeros((4, 4), int) for m, _ in METHODS}
    for rec in sd.RECORDINGS:
        R = M.Rec(rec)
        lab = lb.phase_labels(lb.load_marks(rec), R.tg)
        test = (R.tg >= R.setup_end) & R.received
        for m, _ in METHODS:
            run = runs[m][rec]
            cm = S.confusion(run["phase"].astype(int), lab, test)
            if not (cm == np.array(run["cm"])).all():
                raise RuntimeError(f"{m} {rec}: recomputed confusion differs from the stored one")
            cms[m] += cm
    return cms


def check_against_published(cms):
    with open(BENCH / "summary.json") as f:
        summ = json.load(f)["methods"]
    print(f"{'method':10s} {'recomputed':>10s} {'summary':>8s} {'table':>6s}  per-phase F1")
    for m, _ in METHODS:
        ps = S.phase_scores(cms[m])
        ok = round(ps["macro_f1"], 3) == PUBLISHED[m] and (cms[m] == np.array(summ[m]["cm"])).all()
        print(f"{m:10s} {ps['macro_f1']:10.4f} {summ[m]['phase']['macro_f1']:8.4f} {PUBLISHED[m]:6.3f}  "
              + " ".join(f"{x:.3f}" for x in ps["f1"]) + ("" if ok else "   MISMATCH"))


def plot_confusion(cms):
    cmap = LinearSegmentedColormap.from_list(
        "blue", ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
    fig, axes = plt.subplots(2, 2, figsize=(15 * CM, 14 * CM), sharex=True, sharey=True)
    for ax, (m, name) in zip(axes.flat, METHODS):
        cm = cms[m]
        pct = 100 * cm / np.maximum(cm.sum(1, keepdims=True), 1)
        im = ax.imshow(pct, cmap=cmap, vmin=0, vmax=100)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{pct[i, j]:.1f}%", ha="center", va="center", fontsize=8,
                        color="white" if pct[i, j] > 55 else INK)
        ax.set_xticks(range(4), PHASES, rotation=30, ha="right", rotation_mode="anchor")
        ax.set_yticks(range(4), PHASES)
        ax.set_xticks(np.arange(-0.5, 4), minor=True)
        ax.set_yticks(np.arange(-0.5, 4), minor=True)
        ax.grid(which="minor", color="white", lw=2)
        ax.tick_params(which="both", length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(f"{name}\nmacro F1 {S.phase_scores(cm)['macro_f1']:.3f}", fontsize=8)
    for ax in axes[:, 0]:
        ax.set_ylabel("True phase")
    for ax in axes[1]:
        ax.set_xlabel("Predicted phase")
    fig.subplots_adjust(left=0.20, right=0.86, bottom=0.18, top=0.92, wspace=0.08, hspace=0.32)
    cax = fig.add_axes([0.89, 0.18, 0.02, 0.74])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("% of true-phase samples (row-normalised)")
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0)
    fig.savefig(FIG / "confusion_matrices.png", dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------- trace

def runs_of(ph, t):
    """[(start, end, phase)] for consecutive equal phases."""
    cut = np.flatnonzero(np.diff(ph)) + 1
    a = np.r_[0, cut]
    b = np.r_[cut, len(ph)]
    dt = t[1] - t[0]
    return [(t[i], t[j - 1] + dt, ph[i]) for i, j in zip(a, b)]


def plot_trace(runs):
    R = M.Rec(TRACE_REC)
    marks = lb.load_marks(TRACE_REC)
    lab = lb.phase_labels(marks, R.tg)
    t0, t1 = TRACE_T0, TRACE_T0 + TRACE_S
    i, j = R.idx(t0), R.idx(t1)
    t, w = R.tg[i:j], R.sig["shank_sag"][i:j]
    assert t0 >= R.setup_end and (R.task[i:j] == "walk_normal").all() and (lab[i:j] >= 0).all()
    fsm, rf = runs["fsm"][TRACE_REC], runs["rf@loro"][TRACE_REC]
    rows = [("Annotated", lab[i:j]), ("FSM", fsm["phase"][i:j].astype(int)),
            ("RF, new rec.", rf["phase"][i:j].astype(int))]

    fig = plt.figure(figsize=(16 * CM, 8.4 * CM))
    gs = fig.add_gridspec(2, 1, height_ratios=[3.3, 1.25], hspace=0.08,
                          left=0.15, right=0.775, top=0.84, bottom=0.14)
    ax = fig.add_subplot(gs[0])
    rb = fig.add_subplot(gs[1], sharex=ax)

    # signal and FSM thresholds
    ax.axhline(0, color=INK2, lw=0.6)
    thr = fsm["thr"]
    for key, name in (("swingEnter", "swing enter"), ("pushOffEnter", "push-off"), ("heelStrike", "heel strike")):
        ax.axhline(thr[key], color=INK2, lw=0.7, ls=(0, (4, 3)), alpha=0.6)
        ax.text(t1 + 0.04, thr[key], f"{name}\n{thr[key]:.0f}".replace("\n-", "\n\u2212"), fontsize=8, color=INK2, va="center",
                ha="left", linespacing=0.9, clip_on=False)
    ax.plot(t, w, color=INK, lw=1.0, zorder=3)

    # annotated events: thin vertical lines, labelled at the top (dashed if marked unsure)
    ylo, yhi = w.min() - 25, w.max() + 25
    for e in marks["events"]:
        if t0 <= e["t"] < t1:
            ls = (0, (2, 2)) if e.get("conf") == "unsure" else "-"
            ax.axvline(e["t"], color=EVENT_COL[e["type"]], lw=0.9, ls=ls, zorder=2)
            # two label rows (PO/MS low, TO/HS high) so close events don't overlap
            up = 9 if e["type"] in ("TO", "HS") else 0
            ax.annotate(e["type"], (e["t"], yhi), xytext=(0, 1 + up), textcoords="offset points",
                        color=EVENT_COL[e["type"]], fontsize=8, ha="center", va="bottom", fontweight="bold",
                        annotation_clip=False)
    # FSM detections: markers on the signal at the moment the board's FSM fires
    for te, ty in fsm["ev"]:
        if t0 <= te < t1:
            ax.plot(te, np.interp(te, t, w), EVENT_MARK[ty], ms=6, mfc=EVENT_COL[ty], mec="white", mew=0.8,
                    zorder=4)
    ax.set_ylim(ylo, yhi)
    ax.set_ylabel("shank angular\nvelocity (deg/s)")
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.tick_params(labelbottom=False, length=2)
    ax.tick_params(axis="y", length=0)
    # no left spine: at t0 it would read as an annotated event line
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)

    # phase ribbons, 1 px white gap at each phase change
    for k, (name, ph) in enumerate(rows):
        y = len(rows) - 1 - k
        for a, b, p in runs_of(ph, t):
            rb.barh(y, b - a, left=a, height=0.78, color=PHASE_COL[p], edgecolor="white", lw=0.6)
    rb.set_yticks(range(len(rows)), [n for n, _ in rows][::-1])
    rb.set_ylim(-0.5, len(rows) - 0.5)
    rb.set_xlim(t0, t1)
    rb.set_xlabel(f"time in recording {TRACE_REC} (s)")
    rb.tick_params(axis="y", length=0)
    rb.tick_params(axis="x", length=2)
    for s in ("top", "right", "left"):
        rb.spines[s].set_visible(False)

    # legends: phases (bottom right), event markers (top)
    rb.legend([Patch(color=c) for c in PHASE_COL], PHASES, loc="center left", bbox_to_anchor=(1.01, 0.5),
              frameon=False, handlelength=1.2, borderaxespad=0, labelspacing=0.3)
    handles = [Line2D([], [], color=INK2, lw=0.9, label="annotated event")]
    handles += [Line2D([], [], ls="none", marker=EVENT_MARK[k], ms=6, mfc=EVENT_COL[k], mec="white", label=f"FSM {k}")
                for k in ("PO", "TO", "MS", "HS")]
    handles += [Line2D([], [], color=INK2, lw=0.7, ls=(0, (4, 3)), alpha=0.6, label="FSM threshold")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 1.0), ncol=6, frameon=False,
               handlelength=1.4, columnspacing=0.9, handletextpad=0.4)
    fig.savefig(FIG / "trace_overlay.png", dpi=300)
    plt.close(fig)

    for name, ph in rows[1:]:
        cm = S.confusion(ph, rows[0][1], np.ones(len(ph), bool))
        print(f"trace window {TRACE_REC} {t0}-{t1} s: {name} macro F1 {S.phase_scores(cm)['macro_f1']:.3f}")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    runs = load_runs()
    cms = confusion_matrices(runs)
    check_against_published(cms)
    plot_confusion(cms)
    plot_trace(runs)
    print("saved", FIG / "trace_overlay.png", FIG / "confusion_matrices.png")
