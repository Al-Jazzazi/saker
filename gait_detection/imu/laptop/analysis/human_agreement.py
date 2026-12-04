"""Agreement between the human second annotator (portal) and annotator A (merged marks).

Input: a folder of portal JSON docs (w01.json ...), annotations/human_agreement/windows.json,
annotations/merged/<rec>_marks.json. Only the scored 8 s of each window, minus any stretch
either annotator called unclear (or A called still), is compared.
Events: one-to-one nearest matching within a tolerance; human vs A time differences.
  A pair whose two marks straddle a window edge (one inside, one in the 1 s context) counts
  as one in-window pair, so an edge never turns one stride into two unmatched marks.
Phases: per-sample labels from each annotator's marks; percent agreement and Cohen's kappa.
Outputs (results/human_agreement/): per_window.csv, per_event.csv, pace_breakdown.csv,
  person_breakdown.csv, confusion.csv, disagreements.csv, summary.json.
  If results/human_agreement/disagreement_classes.csv exists (the by-eye classification of
  every disagreement, class a/b/c/d), its classes are joined into disagreements.csv and a
  second variant "excl_classA_HS" is computed: the HS pairs where the human departed from the
  guide's HS rule (class a) are left out of event scoring, and the samples between the two
  marks are left out of phase scoring.
Usage: human_agreement.py DB_DIR [--all]   (--all: include windows not marked done)
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import labels as lb  # noqa: E402
import saker_data as sd  # noqa: E402

TYPES = ("HS", "PO", "TO", "MS")
TOLS = (0.05, 0.10, 0.15)
OUT = sd.LAPTOP / "results" / "human_agreement"
CLASSES_FILE = OUT / "disagreement_classes.csv"
CONTEXT_S = 1.0      # context marks either side of the scored window, used only to pair edge marks
NEAR_S = 0.40        # unmatched human/A marks of one type closer than this are listed as one far pair
CLASS_NAMES = {"a": "human departs from guide", "b": "A departs from guide",
               "c": "genuinely ambiguous", "d": "missed / invented stride"}


def match(a, b, tol):
    """Greedy one-to-one matching of sorted times, closest pairs first."""
    # marks are on a 10 ms grid; the 1e-6 keeps a pair exactly at the tolerance from failing on float error
    pairs = sorted((abs(x - y), i, j) for i, x in enumerate(a) for j, y in enumerate(b) if abs(x - y) <= tol + 1e-6)
    ua, ub, out = set(), set(), []
    for d, i, j in pairs:
        if i not in ua and j not in ub:
            ua.add(i), ub.add(j), out.append((i, j))
    return out


def inside(t, spans):
    return any(x <= t < y for x, y in spans)


def person_of(rec):
    return "Amjad" if rec.startswith("A") else "Yousef"


def scoped(th, ta, start, end):
    """Marks of one type that belong to the scored window: those inside it, plus a context mark
    whose +-150 ms partner is inside (edge pairs)."""
    m = match(th, ta, max(TOLS))
    inh = {i for i, t in enumerate(th) if start <= t < end}
    ina = {j for j, t in enumerate(ta) if start <= t < end}
    kh = inh | {i for i, j in m if j in ina}
    ka = ina | {j for i, j in m if i in inh}
    return [th[i] for i in sorted(kh)], [ta[j] for j in sorted(ka)]


def kappa(lh, la):
    if not len(lh):
        return None, None
    po = float((lh == la).mean())
    pe = sum((lh == c).mean() * (la == c).mean() for c in range(4))
    return po, float((po - pe) / (1 - pe))


def confusion(lh, la):
    cm = np.zeros((4, 4), int)
    np.add.at(cm, (la, lh), 1)
    return cm


def agree3(cm):
    """Agreement with STANCE and PRE_SWING merged (as in the benchmark's 3-phase F1)."""
    m = np.array([[1, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    c3 = m @ cm @ m.T
    return float(np.trace(c3) / max(c3.sum(), 1))


def load_classes():
    """By-eye classes keyed by (window id, type, t_h, t_a); t as '%.2f' or ''."""
    if not CLASSES_FILE.exists():
        return {}
    with open(CLASSES_FILE) as f:
        return {(r["id"], r["type"], r["t_h"], r["t_a"]): r for r in csv.DictReader(f)}


def fmt_t(t):
    return "" if t is None else f"{t:.2f}"


def collect(db_dir, include_all):
    """Per window: scoped marks per type, phase labels, disagreements."""
    wins = json.load(open(sd.ANNOT / "human_agreement" / "windows.json"))
    out = []
    for w in wins:
        p = Path(db_dir) / f"{w['id']}.json"
        if not p.exists():
            continue
        doc = json.load(open(p))
        H = doc.get("data", doc)
        if not [e for e in H.get("events", []) if w["start"] <= e["t"] < w["end"]]:
            continue
        if not H.get("done") and not include_all:
            continue
        A = lb.load_marks(w["rec"])
        excl = [s for s in H.get("unclear", [])] + A.get("unclear", []) + A.get("still", [])
        lo, hi = w["start"] - CONTEXT_S, w["end"] + CONTEXT_S
        hc = [e for e in H.get("events", []) if lo <= e["t"] < hi and not inside(e["t"], excl)]
        ac = [e for e in A["events"] if lo <= e["t"] < hi and not inside(e["t"], excl)]
        ev = {}
        for k in TYPES:
            th = sorted(e["t"] for e in hc if e["type"] == k)
            ta = sorted(e["t"] for e in ac if e["type"] == k)
            ev[k] = scoped(th, ta, w["start"], w["end"])
        # per-sample phases on the window's 100 Hz grid, both from the same labeller
        tg = np.round(np.arange(w["start"], w["end"], 0.01), 2)
        hm = dict(events=[e for e in H.get("events", []) if w["start"] - 3 <= e["t"] < w["end"] + 3],
                  still=[], unclear=H.get("unclear", []))
        am = dict(events=list(A["events"]), still=A.get("still", []), unclear=A.get("unclear", []))
        lh, la = lb.phase_labels(hm, tg), lb.phase_labels(am, tg)
        keep = (lh >= 0) & (la >= 0) & np.array([not inside(t, excl) for t in tg])
        out.append(dict(w=w, done=bool(H.get("done")), ev=ev, tg=tg, lh=lh, la=la, keep=keep))
    return out


def disagreements(wd):
    """Every pair differing by > 50 ms, every far pair (unmatched at 150 ms but within NEAR_S)
    and every mark with no partner, from the scoped marks of each window."""
    rows = []
    for x in wd:
        w = x["w"]
        for k in TYPES:
            th, ta = x["ev"][k]
            m = match(th, ta, max(TOLS))
            for i, j in m:
                if abs(th[i] - ta[j]) > 0.05 + 1e-6:
                    rows.append((w, k, th[i], ta[j], "differs >50 ms"))
            uh = [th[i] for i in range(len(th)) if i not in {i for i, _ in m}]
            ua = [ta[j] for j in range(len(ta)) if j not in {j for _, j in m}]
            far = match(uh, ua, NEAR_S)
            for i, j in far:
                rows.append((w, k, uh[i], ua[j], "far (>150 ms)"))
            rows += [(w, k, uh[i], None, "human only") for i in range(len(uh)) if i not in {i for i, _ in far}]
            rows += [(w, k, None, ua[j], "A only") for j in range(len(ua)) if j not in {j for _, j in far}]
    out = []
    for w, k, t_h, t_a, kind in sorted(rows, key=lambda r: (r[0]["id"], r[2] if r[2] is not None else r[3])):
        d = None if t_h is None or t_a is None else round((t_h - t_a) * 1000)
        out.append(dict(id=w["id"], rec=w["rec"], pace=w["pace"], person=person_of(w["rec"]), type=k,
                        t_h=fmt_t(t_h), t_a=fmt_t(t_a), diff_ms="" if d is None else d, kind=kind))
    return out


def apply_drop(wd, drop):
    """Copy of wd with the class-(a) HS pairs removed (marks from events, span from phases)."""
    res = []
    for x in wd:
        wid = x["w"]["id"]
        ev = dict(x["ev"])
        dh = {float(r["t_h"]) for r in drop if r["id"] == wid and r["t_h"]}
        da = {float(r["t_a"]) for r in drop if r["id"] == wid and r["t_a"]}
        th, ta = ev["HS"]
        ev["HS"] = ([t for t in th if round(t, 2) not in dh], [t for t in ta if round(t, 2) not in da])
        keep = x["keep"].copy()
        for r in drop:
            if r["id"] == wid and r["t_h"] and r["t_a"]:
                a, b = sorted((float(r["t_h"]), float(r["t_a"])))
                keep &= ~((x["tg"] >= a - 1e-6) & (x["tg"] < b - 1e-6))
        res.append(dict(x, ev=ev, keep=keep))
    return res


def score(wd):
    """Event and phase agreement for a list of windows."""
    counts = {k: dict(h=0, a=0, **{f"m{int(t*1000)}": 0 for t in TOLS}) for k in TYPES}
    diffs = {k: [] for k in TYPES}
    per_win, lab_h, lab_a = [], [], []
    for x in wd:
        w = x["w"]
        wrow = dict(id=w["id"], rec=w["rec"], person=person_of(w["rec"]), pace=w["pace"], done=x["done"],
                    n_h=sum(len(x["ev"][k][0]) for k in TYPES), n_a=sum(len(x["ev"][k][1]) for k in TYPES))
        for k in TYPES:
            th, ta = x["ev"][k]
            counts[k]["h"] += len(th)
            counts[k]["a"] += len(ta)
            wrow[f"{k}_n_h"], wrow[f"{k}_n_a"] = len(th), len(ta)
            for tol in TOLS:
                n = len(match(th, ta, tol))
                counts[k][f"m{int(tol*1000)}"] += n
                wrow[f"{k}_m{int(tol*1000)}"] = n
            m = match(th, ta, max(TOLS))
            diffs[k] += [th[i] - ta[j] for i, j in m]
            wrow[f"{k}_matched150"] = f"{len(m)}/{len(ta)}"
        lh, la = x["lh"][x["keep"]], x["la"][x["keep"]]
        lab_h.append(lh), lab_a.append(la)
        po, kp = kappa(lh, la)
        wrow["phase_agree"] = None if po is None else round(po, 3)
        wrow["kappa"] = None if kp is None else round(kp, 3)
        wrow["n_samples"] = int(len(lh))
        per_win.append(wrow)
    lh = np.concatenate(lab_h) if lab_h else np.zeros(0, int)
    la = np.concatenate(lab_a) if lab_a else np.zeros(0, int)
    po, kp = kappa(lh, la)
    ev_rows = []
    for k in TYPES:
        c, d = counts[k], np.array(diffs[k]) * 1000
        r = dict(event=k, n_h=c["h"], n_a=c["a"])
        for t in TOLS:
            ms = int(t * 1000)
            n = c[f"m{ms}"]
            r[f"m{ms}"] = n
            r[f"recall_refA_{ms}"] = round(n / c["a"], 3) if c["a"] else None      # share of A marks the human also placed
            r[f"precision_refA_{ms}"] = round(n / c["h"], 3) if c["h"] else None   # share of human marks A also placed
            r[f"recall_refH_{ms}"] = r[f"precision_refA_{ms}"]                     # same numbers, human as reference
            r[f"precision_refH_{ms}"] = r[f"recall_refA_{ms}"]
        r.update(n_pairs150=len(d),
                 median_ms=round(float(np.median(d)), 1) if len(d) else None,
                 mean_ms=round(float(d.mean()), 1) if len(d) else None,
                 sd_ms=round(float(d.std()), 1) if len(d) else None,
                 median_abs_ms=round(float(np.median(np.abs(d))), 1) if len(d) else None,
                 p90_abs_ms=round(float(np.percentile(np.abs(d), 90)), 1) if len(d) else None)
        ev_rows.append(r)
    return dict(per_win=per_win, counts=counts, diffs=diffs, ev_rows=ev_rows, lh=lh, la=la,
                phase_agree=po, kappa=kp, cm=confusion(lh, la) if len(lh) else np.zeros((4, 4), int))


def print_report(s, wd):
    print(f"windows compared: {len(s['per_win'])}  ({sum(r['done'] for r in s['per_win'])} marked done)")
    for r in s["per_win"]:
        print("  ", {k: r[k] for k in ("id", "rec", "pace", "done", "n_h", "n_a")}
              | {f"{k}_matched150": r[f"{k}_matched150"] for k in TYPES} | {"phase_agree": r["phase_agree"]})
    print("\nevent  human  A   matched<=50ms  <=100ms  <=150ms   human-A median  mean   SD    |diff| median  (ms)")
    for k in TYPES:
        c, d = s["counts"][k], np.array(s["diffs"][k]) * 1000
        st = (f"{np.median(d):+6.0f} {d.mean():+6.0f} {d.std():5.0f}   {np.median(np.abs(d)):5.0f}" if len(d) else "  -")
        print(f"{k:5}  {c['h']:5d} {c['a']:4d}   " + "  ".join(f"{c[f'm{int(t*1000)}']:3d} ({c[f'm{int(t*1000)}']/max(c['a'],1):4.0%})" for t in TOLS) + "   " + st)
    print(f"\nphase agreement per sample: {s['phase_agree']:.1%}  Cohen's kappa {s['kappa']:.3f}  (n = {len(s['lh'])} samples)")
    print(f"3-phase agreement (STANCE+PRE_SWING merged): {agree3(s['cm']):.1%}")
    print("confusion (rows = A, cols = human; STANCE PRE_SWING SWING TERMINAL_SWING):")
    print(s["cm"])


def groups(wd, key):
    out = {}
    for x in wd:
        out.setdefault(key(x["w"]), []).append(x)
    return out


def write_csv(path, rows, fields=None):
    fields = fields or list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        wr.writerows(rows)


def breakdown_rows(wd, key, label, variant):
    rows = []
    for g, sub in sorted(groups(wd, key).items()):
        s = score(sub)
        for r in s["ev_rows"]:
            rows.append(dict(variant=variant, **{label: g}, windows=len(sub), **r))
        rows.append(dict(variant=variant, **{label: g}, windows=len(sub), event="phase",
                         phase_agree=round(s["phase_agree"], 4), kappa=round(s["kappa"], 4),
                         n_samples=int(len(s["lh"]))))
    return rows


def summary_block(s, wd):
    def ph(sub):
        t = score(sub)
        return dict(windows=len(sub), phase_agree=round(t["phase_agree"], 4), kappa=round(t["kappa"], 4),
                    n_samples=int(len(t["lh"])), confusion_rows_A_cols_human=t["cm"].tolist())
    return dict(windows=len(wd), events=s["ev_rows"],
                phase=dict(phase_agree=round(s["phase_agree"], 4), kappa=round(s["kappa"], 4),
                           agree_3phase=round(agree3(s["cm"]), 4),
                           n_samples=int(len(s["lh"])), confusion_rows_A_cols_human=s["cm"].tolist(),
                           per_pace={g: ph(v) for g, v in sorted(groups(wd, lambda w: w["pace"]).items())},
                           per_person={g: ph(v) for g, v in sorted(groups(wd, lambda w: person_of(w["rec"])).items())}))


def main(db_dir, include_all=False):
    wd = collect(db_dir, include_all)
    if not wd:
        print("no finished windows yet (use --all to include unfinished ones)")
        return
    s = score(wd)
    print_report(s, wd)

    OUT.mkdir(parents=True, exist_ok=True)
    dis = disagreements(wd)
    cls = load_classes()
    for r in dis:
        c = cls.get((r["id"], r["type"], r["t_h"], r["t_a"]), {})
        r["class"], r["note"] = c.get("class", ""), c.get("note", "")
    unclassified = [r for r in dis if not r["class"]]
    drop = [r for r in dis if r["type"] == "HS" and r["class"] == "a"]
    variants = [("raw", wd, s)]
    if cls:
        wd2 = apply_drop(wd, drop)
        variants.append(("excl_classA_HS", wd2, score(wd2)))

    write_csv(OUT / "per_window.csv", [dict(variant=v, **{k: r[k] for k in r if not k.endswith("_matched150")})
                                       for v, _, sv in variants for r in sv["per_win"]])
    write_csv(OUT / "per_event.csv", [dict(variant=v, **r) for v, _, sv in variants for r in sv["ev_rows"]]
              + [dict(variant=v, event="phase", phase_agree=round(sv["phase_agree"], 4),
                      kappa=round(sv["kappa"], 4), n_samples=int(len(sv["lh"]))) for v, _, sv in variants])
    write_csv(OUT / "pace_breakdown.csv", [r for v, w_, _ in variants for r in breakdown_rows(w_, lambda w: w["pace"], "pace", v)])
    write_csv(OUT / "person_breakdown.csv", [r for v, w_, _ in variants for r in breakdown_rows(w_, lambda w: person_of(w["rec"]), "person", v)])
    cm_rows = []
    for v, w_, sv in variants:
        for g, sub in [("all", w_)] + sorted(groups(w_, lambda w: w["pace"]).items()):
            cm = score(sub)["cm"]
            for i, ph in enumerate(lb.PHASES):
                cm_rows.append(dict(variant=v, group=g, A_phase=ph, **{f"human_{p}": int(cm[i, j]) for j, p in enumerate(lb.PHASES)}))
    write_csv(OUT / "confusion.csv", cm_rows)
    write_csv(OUT / "disagreements.csv", dis)

    class_counts = {}
    for r in dis:
        class_counts.setdefault(r["type"], {}).setdefault(r["class"] or "unclassified", 0)
        class_counts[r["type"]][r["class"] or "unclassified"] += 1
    summ = dict(
        description="Human second annotator vs annotator A (merged ground truth), scored 8 s windows only. "
                    "Events: greedy one-to-one nearest matching; recall_refA = share of A marks the human also "
                    "placed, precision_refA = share of human marks A also placed. human-A stats over pairs matched "
                    "within 150 ms. Phases: per-sample labels at 100 Hz; confusion rows = A, cols = human.",
        windows=[dict(id=x["w"]["id"], rec=x["w"]["rec"], pace=x["w"]["pace"], person=person_of(x["w"]["rec"]),
                      start=x["w"]["start"], end=x["w"]["end"], done=x["done"]) for x in wd],
        phases=lb.PHASES,
        disagreements=dict(n=len(dis), class_names=CLASS_NAMES, counts_by_type=class_counts,
                           by_kind={k: sum(r["kind"] == k for r in dis) for k in dict.fromkeys(r["kind"] for r in dis)},
                           n_unclassified=len(unclassified)),
        **{v: summary_block(sv, w_) for v, w_, sv in variants})
    if cls:
        summ["excl_classA_HS"]["note"] = ("'If the human had followed the HS rule': the HS pairs classed (a) are "
                                          f"left out of event scoring ({len(drop)} pairs) and the samples between "
                                          "the two marks are left out of phase scoring.")
    with open(OUT / "summary.json", "w") as f:
        json.dump(summ, f, indent=1)

    print(f"\ndisagreements (>50 ms, far or unmatched): {len(dis)}   by type: "
          + ", ".join(f"{k} {sum(r['type'] == k for r in dis)}" for k in TYPES))
    if cls:
        print("classes per event type (a human departs from guide, b A departs, c ambiguous, d missed/invented stride):")
        for k in TYPES:
            print(f"  {k}: {dict(sorted(class_counts.get(k, {}).items()))}")
        if unclassified:
            print(f"  WARNING: {len(unclassified)} disagreements have no class in {CLASSES_FILE.name}")
        s2 = variants[1][2]
        print(f"\nexcluding class (a) HS ({len(drop)} pairs) -- 'if the human had followed the HS rule':")
        print("event  human  A   matched<=50ms  <=100ms  <=150ms   human-A median  mean   SD    |diff| median  (ms)")
        for k in TYPES:
            c, d = s2["counts"][k], np.array(s2["diffs"][k]) * 1000
            st = (f"{np.median(d):+6.0f} {d.mean():+6.0f} {d.std():5.0f}   {np.median(np.abs(d)):5.0f}" if len(d) else "  -")
            print(f"{k:5}  {c['h']:5d} {c['a']:4d}   " + "  ".join(f"{c[f'm{int(t*1000)}']:3d} ({c[f'm{int(t*1000)}']/max(c['a'],1):4.0%})" for t in TOLS) + "   " + st)
        print(f"phase agreement per sample: {s2['phase_agree']:.1%}  Cohen's kappa {s2['kappa']:.3f}  (n = {len(s2['lh'])} samples)")
        print(f"3-phase agreement (STANCE+PRE_SWING merged): {agree3(s2['cm']):.1%}")
    print("\nkappa per pace:", {g: round(score(v)["kappa"], 3) for g, v in sorted(groups(wd, lambda w: w["pace"]).items())},
          " per person:", {g: round(score(v)["kappa"], 3) for g, v in sorted(groups(wd, lambda w: person_of(w["rec"])).items())})
    print("wrote", ", ".join(p.name for p in sorted(OUT.glob("*.csv")) if p != CLASSES_FILE), "summary.json in", OUT)


if __name__ == "__main__":
    main(sys.argv[1], "--all" in sys.argv)
