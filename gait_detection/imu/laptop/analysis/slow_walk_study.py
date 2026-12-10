"""Why the board FSM misses heel strikes on slow walking, and which small change fixes it.

1. Diagnoses every missed heel strike (HS) on slow walking with the board's own
   GaitFsm.h (fsm_replay), calibrated exactly as in the published numbers:
   walk_slow of the new person SR1 (held out, stranger_validation.py) and of the
   7-recording benchmark (benchmark.py), inside the published test sets.
2. Compares slow and normal strides (swing peak, stride time, time in
   TERMINAL_SWING, HS dip).
3. Re-runs the FSM with candidate threshold / timing changes (nothing is
   retrained; scoring, test sets and EXCLUDE spans are the published ones) and
   scores each on SR1 walk_slow, SR1 test set and the benchmark (all + per task).
Usage: slow_walk_study.py  -> results/slow_walk/ (CSVs, SLOW_WALK.md, slow_walk_miss.png)
"""
import csv
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stranger_validation as SV  # noqa: E402  (imports first: applies SR1's EXCLUDE spans)
import analyze as A  # noqa: E402
import benchmark as B  # noqa: E402
import methods as M  # noqa: E402
import saker_data as sd  # noqa: E402
import scoring as S  # noqa: E402

OUT = sd.LAPTOP / "results" / "slow_walk"
PN = ["STANCE", "PRE_SWING", "SWING", "TERMINAL_SWING"]
BASE = dict(se=0.30, po=0.60, hs=0.10)  # analyseWalk() fractions of swingPeak / pushOffPeak

# name -> (threshold fractions, GaitTiming overrides for fsm_replay, calibration window)
CANDIDATES = {
    "baseline (published)": ({}, {}, "normal"),
    "swingEnter 0.25": (dict(se=0.25), {}, "normal"),
    "swingEnter 0.20": (dict(se=0.20), {}, "normal"),
    "calibrate on slow walk": ({}, {}, "slow"),
    "minSwing 150 ms": ({}, dict(minSwingMs=150), "normal"),
    "midSwingDrop 0.6": ({}, dict(midSwingDropRatio=0.6), "normal"),
    "maxTermSwing 500 ms": ({}, dict(maxTerminalSwingMs=500), "normal"),
    "maxTermSwing 600 ms": ({}, dict(maxTerminalSwingMs=600), "normal"),
    "maxTermSwing 800 ms": ({}, dict(maxTerminalSwingMs=800), "normal"),
    "maxTermSwing 0.35 x last stride": ({}, dict(adaptTs=0.35), "normal"),
    "heelStrike 0.05": (dict(hs=0.05), {}, "normal"),
    "heelStrike 0 (zero crossing)": (dict(hs=0.0), {}, "normal"),
    "heelStrike 0.05 + midSwingDrop 0.6": (dict(hs=0.05), dict(midSwingDropRatio=0.6), "normal"),
    "heelStrike 0.05 + minSwing 150 ms": (dict(hs=0.05), dict(minSwingMs=150), "normal"),
    "heelStrike 0.05 + maxTermSwing 600 ms": (dict(hs=0.05), dict(maxTerminalSwingMs=600), "normal"),
    "heelStrike 0.05 + maxTermSwing 500 ms": (dict(hs=0.05), dict(maxTerminalSwingMs=500), "normal"),
}
RECOMMENDED = "heelStrike 0.05 + maxTermSwing 500 ms"


# ---------------------------------------------------------------- FSM runs

def calibrate(R, which):
    """analyseWalk() on the first 12 s of walk_normal (as published) or of walk_slow."""
    if which == "normal":
        return M.walk_cal(R, sd.CAL_S)
    t0 = R.tg[np.flatnonzero(R.task == "walk_slow")[0]]
    a, b = R.idx(t0), R.idx(t0 + sd.CAL_S)
    lines = "\n".join(" ".join(f"{v:.3f}" for v in np.r_[R.shank3[i], R.thigh3[i]]) for i in range(a, b))
    out = subprocess.run([str(M.CAL_BIN)], input=lines, capture_output=True, text=True, check=True).stdout.split()
    if out[7] != R.d["shank_axis"]:
        raise RuntimeError(f"{R.rec}: slow-walk calibration picked shank axis {out[7]}")
    return dict(status=out[0], swingPeak=float(out[1]), pushOffPeak=float(out[2]), swingEnter=float(out[3]),
                pushOffEnter=float(out[4]), heelStrike=float(out[5]))


def thresholds(cal, frac):
    """analyseWalk()'s threshold formulas with other fractions (same clamps)."""
    if not frac:
        return cal
    f = dict(BASE, **frac)
    clamp = lambda v, lo, hi: min(max(v, lo), hi)
    return dict(cal, swingEnter=clamp(f["se"] * cal["swingPeak"], 30, 200),
                pushOffEnter=-clamp(f["po"] * cal["pushOffPeak"], 20, 200),
                heelStrike=-clamp(f["hs"] * cal["pushOffPeak"], 0 if f["hs"] == 0 else 5, 40))


def run_fsm(R, thr, t0, t1=None, timing=None):
    """methods.run_fsm with optional GaitTiming overrides. Also returns timeouts [(t, from phase)]."""
    a, b = R.idx(t0), (R.n if t1 is None else R.idx(t1))
    s, m = R.sig["shank_sag"], R.sig["thigh_mag"]
    lines = "\n".join(f"{int(round(R.tg[i] * 1000))} {s[i]:.3f} {m[i]:.3f}" for i in range(a, b))
    args = [str(M.FSM_BIN), f"{thr['swingEnter']}", f"{thr['pushOffEnter']}", f"{thr['heelStrike']}"]
    args += [f"{k}={v}" for k, v in (timing or {}).items()]
    out = np.array(subprocess.run(args, input=lines, capture_output=True, text=True, check=True).stdout.split(),
                   int).reshape(-1, 2)
    phase = np.full(R.n, -1, int)
    phase[a:b] = out[:, 0]
    ev = [(R.tg[a + i], M.EVENT_TYPE[e]) for i, e in enumerate(out[:, 1]) if e in M.EVENT_TYPE]
    to = [(R.tg[a + i], PN[out[i - 1, 0]]) for i, e in enumerate(out[:, 1]) if e == 5]
    return phase, ev, to


class Rec:
    """A recording with its scoring object(s) and calibrations."""

    def __init__(self, rec):
        self.R = M.Rec(rec)
        self.L = A.Lite(rec)
        self.cal = {"normal": M.walk_cal(self.R, sd.CAL_S)}

    def cal_for(self, which):
        if which not in self.cal:
            self.cal[which] = calibrate(self.R, which)
        return self.cal[which]


def runs_for(recs, cand):
    """{set name: (runs, Ls)} for one candidate, using the published start/stop times."""
    frac, timing, which = CANDIDATES[cand]
    bench, Lb = {}, {}
    for r in B.RECS:
        X = recs[r]
        thr = thresholds(X.cal_for(which), frac)
        ph, ev, to = run_fsm(X.R, thr, X.R.walk0 + sd.CAL_S, None, timing)
        bench[r], Lb[r] = dict(phase=ph, ev=ev, to=to, thr=thr), X.L
    X = recs[SV.TEST]
    thr = thresholds(X.cal_for(which), frac)
    ph, ev, to = run_fsm(X.R, thr, X.R.walk0 + sd.CAL_S, None, timing)
    sr_test = {SV.TEST: dict(phase=ph, ev=ev, to=to, thr=thr)}
    # SR1's walk_slow is part of its test set (standard task order): same run, scored on walk_slow only
    return {"bench": (bench, Lb), "sr1_test": (sr_test, {SV.TEST: X.L}),
            "sr1_slow": (sr_test, {SV.TEST: X.L}, "walk_slow")}


def hs_numbers(runs, Ls, task=None):
    e = A.pooled(runs, Ls, task)["events"]["HS"]
    hits = int(round(e["recall"] * e["n_true"])) if e["n_true"] else 0
    return dict(n=e["n_true"], hits=hits, recall=e["recall"], fa100=e["fa_per_100"], med_ms=e["err_median_ms"])


# ---------------------------------------------------------------- diagnosis of each miss

def missed(ev, Sev):
    tp = np.array(sorted(t for t, ty in ev if ty == "HS"))
    tt = Sev["sure"]["HS"]
    hit = {i for i, _ in S._match(tt, tp)}
    return [float(tt[i]) for i in range(len(tt)) if i not in hit]


def diagnose(rec, R, run, Sev, marks, task=None):
    """One row per missed sure HS: the FSM's path through the stride and the rule that failed."""
    s, ph, thr = R.sig["shank_sag"], run["phase"], run["thr"]
    tr = [(R.tg[i], ph[i - 1], ph[i]) for i in range(1, R.n) if ph[i] != ph[i - 1] and ph[i - 1] >= 0]
    hs_ev = np.array([t for t, ty in run["ev"] if ty == "HS"])
    all_hs = np.array(sorted(e["t"] for e in marks["events"] if e["type"] == "HS"))
    rows = []
    for h in missed(run["ev"], Sev):
        if task and R.task[R.idx(h)] != task:
            continue
        prev = all_hs[all_hs < h - 0.05]
        stride = h - prev[-1] if len(prev) else np.nan
        i0, i1 = R.idx(h - min(stride if stride == stride else 1.0, 1.0) + 0.2), R.idx(h)
        peak = float(s[i0:i1].max())
        near = s[R.idx(h - 0.10):R.idx(h + 0.15) + 1]
        row = dict(recording=rec, set="SR1 slow walk" if rec == SV.TEST else "benchmark walk_slow", t_s=round(h, 2),
                   stride_s=round(stride, 2), swing_peak=round(peak), swingEnter=round(thr["swingEnter"]),
                   heelStrike=round(thr["heelStrike"], 1), hs_dip=round(float(near.min()), 1),
                   # Wi-Fi gap: laptop-side samples filled by straight lines (the board itself sees every sample)
                   gap_ms=int(10 * (~R.received[R.idx(h - 1.0):R.idx(h + 0.15) + 1]).sum()))
        # last entry into SWING before the HS (+150 ms) and what followed it
        sw = [t for t, a, b in tr if b == 2 and h - 1.5 < t <= h + 0.15]
        near_hs = hs_ev[np.abs(hs_ev - h) < 0.4] if len(hs_ev) else hs_ev
        if not sw:
            started = 10 * (R.idx(h) - np.flatnonzero(ph >= 0)[0])
            if started < 300:
                cause = f"no swing seen: FSM started {started} ms before this HS (start of the scored stretch)"
            else:
                cause = ("no swing: peak below swingEnter" if peak <= thr["swingEnter"]
                         else "no swing: thigh not moving / timing")
            row.update(fsm_path="no SWING", cause=cause)
            rows.append(row)
            continue
        t_sw = sw[-1]
        nxt = [(t, a, b) for t, a, b in tr if t > t_sw][:2]
        path = ["SWING@%+.2f" % (t_sw - h)] + [f"{PN[b]}@{t - h:+.2f}" for t, a, b in nxt]
        row["fsm_path"] = " > ".join(path)
        if not nxt or nxt[0][2] == 0:
            row["cause"] = "SWING timeout (no mid-swing drop)"
            rows.append(row)
            continue
        t_ms = nxt[0][0]
        t_exit = nxt[1][0] if len(nxt) > 1 else R.tg[-1]
        a, b = R.idx(t_sw), R.idx(t_ms)
        sw_max = float(s[a:b + 1].max())
        later = float(s[b:R.idx(t_exit)].max()) if t_exit > t_ms else -np.inf
        below = np.flatnonzero(s[b:R.idx(h + 0.6)] < thr["heelStrike"])
        t_cross = R.tg[b + below[0]] - h if len(below) else np.nan
        row.update(swing_ms=round(1000 * (t_ms - t_sw)), swing_max_at_ms=round(sw_max), peak_after_ms=round(later),
                   term_swing_ms=round(1000 * (t_exit - t_ms)), first_below_hs_s=round(t_cross, 2))
        if len(near_hs):
            row["cause"] = f"HS detected {1000 * (near_hs[0] - h):+.0f} ms (outside +-150 ms)"
        elif later >= 0.9 * sw_max:   # the shank sped up again after "mid-swing": the real peak was still to come
            row["cause"] = "premature MID_SWING (drop rule on toe-off bump) -> TERMINAL_SWING timeout"
        elif near.min() > thr["heelStrike"]:
            row["cause"] = "shallow HS dip (never below heelStrike) -> TERMINAL_SWING timeout"
        else:
            row["cause"] = "HS dip came after the 400 ms TERMINAL_SWING timeout"
        rows.append(row)
    return rows


def short_cause(c):
    for key, short in (("premature", "premature mid-swing"), ("shallow", "shallow HS dip"),
                       ("after the 400", "dip after 400 ms timeout"), ("outside", "HS >150 ms late"),
                       ("no swing", "no swing seen (FSM started 90 ms before)"), ("SWING timeout", "swing timeout")):
        if key in c:
            return short
    return c


# ---------------------------------------------------------------- slow vs normal strides

def stride_stats(R, marks, run, tasks, t_lo, t_hi):
    """Per task: annotated strides (sure HS to sure HS < 2.5 s) and the FSM's time in TERMINAL_SWING."""
    s = R.sig["shank_sag"]
    hs = np.array(sorted(e["t"] for e in marks["events"] if e["type"] == "HS" and e.get("conf") != "unsure"))
    ms = np.array(sorted(e["t"] for e in marks["events"] if e["type"] == "MS"))
    out = {}
    for task in tasks:
        st, pk, ts, dip = [], [], [], []
        for a, b in zip(hs, hs[1:]):
            if not (t_lo <= a and b < t_hi and b - a < 2.5 and R.task[R.idx(a)] == task == R.task[R.idx(b)]):
                continue
            m = ms[(ms > a) & (ms < b)]
            st.append(b - a)
            pk.append(s[R.idx(a + 0.2):R.idx(b)].max())
            dip.append(s[R.idx(b - 0.10):R.idx(b + 0.15) + 1].min())
            if len(m):
                ts.append(b - m[-1])
        # the FSM's own TERMINAL_SWING duration on strides where it fired HS
        ev = run["ev"]
        fsm_ts = [t2 - t1 for (t1, y1), (t2, y2) in zip(ev, ev[1:])
                  if y1 == "MS" and y2 == "HS" and t_lo <= t2 < t_hi and R.task[R.idx(t2)] == task]
        out[task] = dict(st=st, pk=pk, ts=ts, dip=dip, fsm_ts=fsm_ts)
    return out


def merge_stats(parts):
    out = {}
    for p in parts:
        for task, d in p.items():
            for k, v in d.items():
                out.setdefault(task, {}).setdefault(k, []).extend(v)
    return out


# ---------------------------------------------------------------- output

def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


def figure(X, runs_base, runs_fix, fix_name, cases):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    colors = ["#d9d9d9", "#fdd0a2", "#9ecae1", "#c7e9c0"]
    R, run = X.R, runs_base
    thr = run["thr"]
    fig, axs = plt.subplots(1, len(cases), figsize=(3.4 * len(cases), 2.9), sharey=True)
    for ax, (h, title) in zip(np.atleast_1d(axs), cases):
        a, b = R.idx(h - 1.0), R.idx(h + 0.5)
        t = R.tg[a:b] - h
        for i in range(a, b):
            if run["phase"][i] >= 0:
                ax.axvspan(R.tg[i] - h - 0.005, R.tg[i] - h + 0.005, color=colors[run["phase"][i]], lw=0)
        ax.plot(t, R.sig["shank_sag"][a:b], color="k", lw=1)
        ax.axhline(thr["swingEnter"], color="#3182bd", lw=0.8, ls="--")
        ax.axhline(thr["heelStrike"], color="#e6550d", lw=0.8, ls="--")
        ax.axhline(runs_fix["thr"]["heelStrike"], color="#2ca02c", lw=0.8, ls=":")
        ax.axvline(0, color="#d62728", lw=1.2)
        for tt, ty in runs_fix["ev"]:
            if ty == "HS" and -1.0 <= tt - h <= 0.5:
                ax.plot(tt - h, R.sig["shank_sag"][R.idx(tt)], marker="v", color="#2ca02c", ms=6, zorder=5)
        for tt, frm in run["to"]:
            if -1.0 <= tt - h <= 0.5:
                ax.annotate("timeout", (tt - h, 0), (tt - h + 0.05, -75), fontsize=7,
                            arrowprops=dict(arrowstyle="->", lw=0.6))
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("time from annotated heel strike (s)")
        ax.set_xlim(-1.0, 0.5)
    np.atleast_1d(axs)[0].set_ylabel("shank rate (deg/s)")
    handles = [Patch(color=c, label=n) for c, n in zip(colors, ["STANCE", "PRE_SWING", "SWING", "TERM. SWING"])]
    handles += [plt.Line2D([], [], color="#3182bd", ls="--", label="swingEnter"),
                plt.Line2D([], [], color="#e6550d", ls="--", label=f"heelStrike ({thr['heelStrike']:.0f})"),
                plt.Line2D([], [], color="#2ca02c", ls=":", label=f"heelStrike with fix ({runs_fix['thr']['heelStrike']:.0f})"),
                plt.Line2D([], [], color="#d62728", label="annotated HS"),
                plt.Line2D([], [], color="#2ca02c", marker="v", ls="", label=f"HS with fix ({fix_name})")]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.24, 1, 1))
    fig.savefig(OUT / "slow_walk_miss.png", dpi=300)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    recs = {r: Rec(r) for r in [*B.RECS, SV.TEST]}
    allruns = {c: runs_for(recs, c) for c in CANDIDATES}

    # ---- 1. diagnosis (baseline = the published runs)
    base = allruns["baseline (published)"]
    diag = []
    for r in B.RECS:
        X = recs[r]
        Sev = A.restrict(X.L.ev, lambda v: X.L.task_at(v) == "walk_slow")
        diag += diagnose(r, X.R, base["bench"][0][r], Sev, X.L.marks, "walk_slow")
    X = recs[SV.TEST]
    Sev = A.restrict(X.L.ev, lambda v: X.L.task_at(v) == "walk_slow")
    diag += diagnose(SV.TEST, X.R, base["sr1_test"][0][SV.TEST], Sev, X.L.marks, "walk_slow")
    write_csv(OUT / "missed_heel_strikes.csv", diag)
    tally = {}
    for d in diag:
        k = (d["set"], short_cause(d["cause"]))
        tally[k] = tally.get(k, 0) + 1

    # ---- 2. slow vs normal strides
    parts = []
    for r in B.RECS:
        X = recs[r]
        parts.append(stride_stats(X.R, X.L.marks, base["bench"][0][r], ("walk_normal", "walk_slow"),
                                  X.R.setup_end, X.R.tg[-1] + 1))
    X = recs[SV.TEST]
    sr = stride_stats(X.R, X.L.marks, base["sr1_test"][0][SV.TEST], ("walk_normal", "walk_slow"),
                      X.R.setup_end, X.R.tg[-1] + 1)
    comp = []
    for name, st in (("benchmark", merge_stats(parts)), ("SR1", sr)):
        for task in ("walk_normal", "walk_slow"):
            d = st[task]
            q = lambda v, p=50: round(float(np.percentile(v, p)), 2) if len(v) else None
            comp.append(dict(set=name, task=task, strides=len(d["st"]), stride_s_median=q(d["st"]),
                             swing_peak_median=round(q(d["pk"])), annotated_term_swing_ms_median=round(1000 * q(d["ts"])),
                             hs_dip_median=round(q(d["dip"]), 1), hs_dip_shallowest10pct=round(q(d["dip"], 90), 1),
                             fsm_term_swing_ms_median=round(1000 * q(d["fsm_ts"])),
                             fsm_term_swing_ms_p95=round(1000 * q(d["fsm_ts"], 95)),
                             fsm_term_swing_over_300ms=round(float(np.mean(np.array(d["fsm_ts"]) > 0.3)), 3)))
    write_csv(OUT / "slow_vs_normal_strides.csv", comp)

    # ---- 3. candidates
    rows, task_rows = [], []
    for c, rr in allruns.items():
        row = dict(candidate=c)
        for key, label in (("sr1_slow", "SR1slow"), ("sr1_test", "SR1test"), ("bench", "bench")):
            n = hs_numbers(*rr[key])
            row.update({f"{label}_HS_hits": n["hits"], f"{label}_HS_n": n["n"], f"{label}_HS_recall": round(n["recall"], 4),
                        f"{label}_false_HS_per100": round(n["fa100"], 2), f"{label}_HS_median_ms": n["med_ms"]})
        for key, label, tasks in (("bench", "bench", A.TASKS), ("sr1_test", "SR1test", A.TASKS)):
            for task in tasks:
                n = hs_numbers(*rr[key], task)
                row[f"{label}_{task}_recall"] = round(n["recall"], 4)
                row[f"{label}_{task}_fa100"] = round(n["fa100"], 2)
                task_rows.append(dict(candidate=c, set=label, task=task, HS_n=n["n"], HS_hits=n["hits"],
                                      HS_recall=round(n["recall"], 4), false_HS_per100=round(n["fa100"], 2),
                                      HS_median_ms=n["med_ms"]))
        rows.append(row)
    write_csv(OUT / "candidates.csv", rows)
    write_csv(OUT / "candidates_by_task.csv", task_rows)
    write_md(diag, tally, comp, rows, recs)
    X = recs[SV.TEST]
    cases = [(d["t_s"], f"SR1 slow walk, {d['t_s']:.1f} s: {short_cause(d['cause'])}")
             for d in diag if d["recording"] == SV.TEST][:2]
    if cases:
        figure(X, allruns["baseline (published)"]["sr1_test"][0][SV.TEST], allruns[RECOMMENDED]["sr1_test"][0][SV.TEST],
               "heelStrike 0.05, 500 ms", cases)
    print("wrote", OUT)


def write_md(diag, tally, comp, rows, recs):
    """Tables only: every number comes from this run (no hand-written conclusions)."""
    pct = lambda r, k: f"{r[f'{k}_HS_hits']}/{r[f'{k}_HS_n']} ({100 * r[f'{k}_HS_recall']:.1f}%)"
    sr = recs[SV.TEST].cal["normal"]
    L = ["# Slow walking: why the FSM misses heel strikes, and candidate fixes", "",
         "Produced by `analysis/slow_walk_study.py`. Board FSM = `SAKER_Sender/GaitFsm.h` via `fsm_replay`, calibrated "
         "as in the published numbers (first 12 s of walk_normal). The baseline row reproduces the published FSM numbers.", "",
         f"SR1 thresholds: swingEnter {sr['swingEnter']:.0f}, heelStrike {sr['heelStrike']:.0f} deg/s "
         f"(swingPeak {sr['swingPeak']:.0f}, pushOffPeak {sr['pushOffPeak']:.0f}).", "",
         "## 1. Every missed walk_slow heel strike (baseline)", "",
         "| Set | Rec | t (s) | Swing peak | swingEnter | FSM path | HS dip (deg/s) | Wi-Fi gap (ms) | Cause |",
         "|---|---|---|---|---|---|---|---|---|"]
    for d in diag:
        L.append(f"| {d['set']} | {d['recording']} | {d['t_s']:.2f} | {d['swing_peak']} | {d['swingEnter']} "
                 f"| {d['fsm_path']} | {d['hs_dip']} (thr {d['heelStrike']}) | {d['gap_ms']} | {d['cause']} |")
    L += ["", "**Cause tally**", "", "| Cause | Benchmark walk_slow | SR1 slow walk | Total |", "|---|---|---|---|"]
    for c in dict.fromkeys(c for _, c in tally):
        b, s_ = tally.get(("benchmark walk_slow", c), 0), tally.get(("SR1 slow walk", c), 0)
        L.append(f"| {c} | {b} | {s_} | {b + s_} |")
    L += ["", "## 2. Slow vs normal strides", "", "| Set | Task | Strides | Stride (s) | Swing peak | HS dip median "
          "| HS dip shallowest 10% | FSM TERMINAL_SWING median / p95 (ms) | FSM TS > 300 ms |", "|---|---|---|---|---|---|---|---|---|"]
    for c in comp:
        L.append(f"| {c['set']} | {c['task']} | {c['strides']} | {c['stride_s_median']} | {c['swing_peak_median']} "
                 f"| {c['hs_dip_median']} | {c['hs_dip_shallowest10pct']} | {c['fsm_term_swing_ms_median']} / "
                 f"{c['fsm_term_swing_ms_p95']} | {100 * c['fsm_term_swing_over_300ms']:.0f}% |")
    L += ["", "## 3. Candidates (HS recall within +-150 ms; false HS per 100 strides)", "",
          "| Candidate | SR1 walk_slow | SR1 test set | SR1 false/100 | Benchmark walk_slow | Benchmark all "
          "| Bench false/100 | Bench median (ms) |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['candidate']} | {pct(r, 'SR1slow')} | {pct(r, 'SR1test')} | {r['SR1test_false_HS_per100']:.1f} "
                 f"| {100 * r['bench_walk_slow_recall']:.1f}% / {r['bench_walk_slow_fa100']:.1f} | {pct(r, 'bench')} "
                 f"| {r['bench_false_HS_per100']:.2f} | {r['bench_HS_median_ms']} |")
    L += ["", f"Recommended in the report: **{RECOMMENDED}**. Per task: `candidates_by_task.csv`."]
    (OUT / "SLOW_WALK.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
