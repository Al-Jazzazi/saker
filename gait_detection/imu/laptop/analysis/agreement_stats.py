"""Fuller inter-annotator agreement statistics: human second annotator vs annotator A.

Builds on human_agreement.py (same windows, scoped marks, per-sample labels and the
"excl_classA_HS" variant) without changing it or its outputs. For both variants:
  1. per-sample phase agreement (4-phase and 3-phase = STANCE+PRE_SWING merged): percent
     agreement, Cohen's kappa, PABAK, Gwet's AC1, Krippendorff's alpha (nominal, 2 raters),
     plus per-phase one-vs-rest kappa and F1 (human against A);
  2. 95 % CIs for kappa / PABAK / AC1 / alpha from a cluster bootstrap over the windows
     (2000 draws, seed 0; samples inside a window are autocorrelated, so windows are resampled);
  3. event timing over pairs matched within +-150 ms: Bland-Altman bias and limits of agreement,
     share of pairs within +-10/20/50 ms, event-detection F1 at +-50 and +-150 ms;
  4. per-stride gait parameters where both annotators have a complete stride: ICC(2,1), ICC(3,1)
     (Shrout & Fleiss 1979), Bland-Altman, mean absolute difference;
  5. kappa and AC1 by pace and by person.
Outputs (results/human_agreement/): agreement_stats.json, phase_agreement_stats.csv,
  event_timing_stats.csv, gait_parameter_icc.csv, breakdown_stats.csv, AGREEMENT_STATS.md.
Usage: agreement_stats.py DB_DIR [--all]   (same arguments as human_agreement.py)
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import human_agreement as ha  # noqa: E402
import labels as lb  # noqa: E402
import saker_data as sd  # noqa: E402

OUT = ha.OUT
TYPES = ha.TYPES
N_BOOT, SEED = 2000, 0
EPS = 1e-6
MERGE3 = np.array([[1, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])   # 4 -> 3 phases (STANCE+PRE_SWING)
PHASES3 = ["STANCE+PRE_SWING", "SWING", "TERMINAL_SWING"]
MAX_STRIDE_S = 2.5
LANDIS_KOCH = [(0.0, "poor"), (0.20, "slight"), (0.40, "fair"), (0.60, "moderate"),
               (0.80, "substantial"), (1.0, "almost perfect")]
KOO_LI = [(0.5, "poor"), (0.75, "moderate"), (0.9, "good"), (1.0, "excellent")]


# ---------------------------------------------------------------- agreement coefficients
def coeffs(cm):
    """All chance-corrected coefficients from a k x k confusion matrix (rows A, cols human)."""
    cm = np.asarray(cm, float)
    k, n = cm.shape[0], cm.sum()
    p = cm / n
    po = float(np.trace(p))
    pa, ph = p.sum(1), p.sum(0)                       # marginals of A and of the human
    pe_k = float(pa @ ph)
    kappa = (po - pe_k) / (1 - pe_k)
    pabak = (k * po - 1) / (k - 1)
    pi = (pa + ph) / 2
    pe_g = float((pi * (1 - pi)).sum() / (k - 1))
    ac1 = (po - pe_g) / (1 - pe_g)
    # Krippendorff's alpha, nominal, 2 coders, no missing values: coincidence matrix cm + cm.T
    o = cm + cm.T
    nc, nn = o.sum(1), o.sum()
    d_o = (nn - np.trace(o))                          # observed disagreeing pairable values
    d_e = (nn ** 2 - (nc ** 2).sum()) / (nn - 1)      # expected, sum_{c!=k} n_c n_k / (n - 1)
    alpha = 1 - d_o / d_e
    return dict(percent_agree=po, kappa=float(kappa), pabak=float(pabak), ac1=float(ac1),
                alpha=float(alpha), n_samples=int(n))


def per_phase(cm, names):
    """One-vs-rest Cohen's kappa and F1 of the human against A for each phase."""
    cm = np.asarray(cm, float)
    out = []
    for i, ph in enumerate(names):
        tp = cm[i, i]
        fn = cm[i].sum() - tp          # A says ph, human says other
        fp = cm[:, i].sum() - tp       # human says ph, A says other
        tn = cm.sum() - tp - fn - fp
        b = np.array([[tp, fn], [fp, tn]])
        out.append(dict(phase=ph, kappa=coeffs(b)["kappa"], f1=float(2 * tp / (2 * tp + fp + fn)),
                        precision=float(tp / (tp + fp)), recall=float(tp / (tp + fn)),
                        prevalence_A=float(cm[i].sum() / cm.sum()), prevalence_human=float(cm[:, i].sum() / cm.sum())))
    return out


def win_cms(wd):
    return np.array([ha.confusion(x["lh"][x["keep"]], x["la"][x["keep"]]) for x in wd])


def boot_idx(n_win):
    rng = np.random.default_rng(SEED)
    return rng.integers(0, n_win, size=(N_BOOT, n_win))


def boot_ci(stat_fn, per_win, idx):
    """Percentile 95 % CI of stat_fn(sum of the resampled per-window items)."""
    vals = np.array([stat_fn(per_win[i].sum(0)) for i in idx])
    vals = vals[np.isfinite(vals)]
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))], int(len(vals))


def lk(v):
    """Landis & Koch (1977) band for kappa."""
    if v < 0:
        return "poor"
    for hi, name in LANDIS_KOCH[1:]:
        if v <= hi + 1e-12:
            return name
    return "almost perfect"


def kl(v):
    """Koo & Li (2016) band for ICC."""
    for hi, name in KOO_LI:
        if v < hi:
            return name
    return "excellent"


# ---------------------------------------------------------------- ICC (Shrout & Fleiss 1979)
def icc(x):
    """x: n targets x k raters. Returns ICC(2,1) and ICC(3,1) and the mean squares."""
    x = np.asarray(x, float)
    n, k = x.shape
    gm = x.mean()
    ss_r = k * ((x.mean(1) - gm) ** 2).sum()
    ss_c = n * ((x.mean(0) - gm) ** 2).sum()
    ss_e = ((x - gm) ** 2).sum() - ss_r - ss_c
    msr, msc, mse = ss_r / (n - 1), ss_c / (k - 1), ss_e / ((n - 1) * (k - 1))
    icc21 = (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)
    icc31 = (msr - mse) / (msr + (k - 1) * mse)
    return dict(icc21=float(icc21), icc31=float(icc31), msr=msr, msc=msc, mse=mse)


def check_icc():
    """Hand checks: Shrout & Fleiss (1979) Table 2 (6 targets, 4 judges) gives ICC(2,1) = .29 and
    ICC(3,1) = .71; identical raters give 1; a constant offset gives ICC(3,1) = 1, ICC(2,1) < 1."""
    sf = [[9, 2, 5, 8], [6, 1, 3, 2], [8, 4, 6, 8], [7, 1, 2, 6], [10, 5, 6, 9], [6, 2, 4, 7]]
    r = icc(sf)
    assert round(r["icc21"], 2) == 0.29 and round(r["icc31"], 2) == 0.71, r
    t = np.array([1.0, 2, 3, 4, 5])
    same, off = icc(np.c_[t, t]), icc(np.c_[t, t + 1])
    assert abs(same["icc21"] - 1) < 1e-12 and abs(same["icc31"] - 1) < 1e-12
    # offset 1 on targets 1..5: MSR = 5, MSC = 2.5, MSE = 0 -> ICC(2,1) = 5 / (5 + 2*2.5/5) = 0.8333
    assert abs(off["icc31"] - 1) < 1e-12 and abs(off["icc21"] - 5 / 6) < 1e-12, off
    return dict(shrout_fleiss_table2=dict(icc21=round(r["icc21"], 4), icc31=round(r["icc31"], 4), expected="0.29 / 0.71"),
                identical=dict(icc21=same["icc21"], icc31=same["icc31"]),
                offset_plus1=dict(icc21=round(off["icc21"], 4), icc31=off["icc31"], expected="0.8333 / 1"))


def check_coeffs():
    """Hand check of kappa / PABAK / AC1 / alpha on the 2x2 table [[40, 9], [6, 45]] (n = 100)."""
    c = coeffs([[40, 9], [6, 45]])
    po = 0.85
    pa, ph = np.array([.49, .51]), np.array([.46, .54])
    pe = pa @ ph
    pi = (pa + ph) / 2
    pe_g = (pi * (1 - pi)).sum()
    # alpha by hand: coincidences o = cm + cm.T, n = 200, n_c = (95, 105), D_o = 30, D_e = (200^2 - 95^2 - 105^2)/199
    a = 1 - 30 / ((200 ** 2 - 95 ** 2 - 105 ** 2) / 199)
    assert abs(c["kappa"] - (po - pe) / (1 - pe)) < 1e-12 and abs(c["pabak"] - (2 * po - 1)) < 1e-12
    assert abs(c["ac1"] - (po - pe_g) / (1 - pe_g)) < 1e-12 and abs(c["alpha"] - a) < 1e-12
    return {k: round(v, 4) for k, v in c.items() if k != "n_samples"}


# ---------------------------------------------------------------- strides / gait parameters
def excl_spans(db_dir):
    """The spans human_agreement.collect leaves out: human unclear + A unclear + A still."""
    out = {}
    for w in json.load(open(sd.ANNOT / "human_agreement" / "windows.json")):
        p = Path(db_dir) / f"{w['id']}.json"
        if not p.exists():
            continue
        doc = json.load(open(p))
        H = doc.get("data", doc)
        A = lb.load_marks(w["rec"])
        out[w["id"]] = list(H.get("unclear", [])) + A.get("unclear", []) + A.get("still", [])
    return out


def strides_of(ev):
    """Complete strides HS -> PO -> TO -> MS -> HS from one annotator's scoped marks."""
    marks = sorted((t, k) for k in TYPES for t in ev[k])
    hs = sorted(ev["HS"])
    out = []
    for h1, h2 in zip(hs, hs[1:]):
        if h2 - h1 > MAX_STRIDE_S:
            continue
        inner = [(t, k) for t, k in marks if h1 < t < h2]
        if [k for _, k in inner] != ["PO", "TO", "MS"]:
            continue
        out.append(dict(HS=h1, PO=inner[0][0], TO=inner[1][0], MS=inner[2][0], HS2=h2))
    return out


def params(s):
    stride = s["HS2"] - s["HS"]
    stance, swing = s["TO"] - s["HS"], s["HS2"] - s["TO"]
    return dict(stride_time=stride * 1000, stance_time=stance * 1000, swing_time=swing * 1000,
                stance_pct=100 * stance / stride,
                STANCE=(s["PO"] - s["HS"]) * 1000, PRE_SWING=(s["TO"] - s["PO"]) * 1000,
                SWING=(s["MS"] - s["TO"]) * 1000, TERMINAL_SWING=(s["HS2"] - s["MS"]) * 1000)


PARAMS = [("stride_time", "ms"), ("stance_time", "ms"), ("swing_time", "ms"), ("stance_pct", "% stride"),
          ("STANCE", "ms"), ("PRE_SWING", "ms"), ("SWING", "ms"), ("TERMINAL_SWING", "ms")]


def paired_strides(wd, excl):
    """Strides complete for both annotators whose start and end HS are matched one-to-one
    within +-150 ms, and that touch no excluded span. Returns rows with window id."""
    rows = []
    for wi, x in enumerate(wd):
        wid = x["w"]["id"]
        sh, sa = strides_of({k: x["ev"][k][0] for k in TYPES}), strides_of({k: x["ev"][k][1] for k in TYPES})
        th, ta = x["ev"]["HS"]
        m = dict((th[i], ta[j]) for i, j in ha.match(th, ta, max(ha.TOLS)))
        for h in sh:
            if m.get(h["HS"]) is None or m.get(h["HS2"]) is None:
                continue
            a = next((s for s in sa if s["HS"] == m[h["HS"]] and s["HS2"] == m[h["HS2"]]), None)
            if a is None:
                continue
            lo, hi = min(h["HS"], a["HS"]), max(h["HS2"], a["HS2"])
            if any(u < hi and v > lo for u, v in excl.get(wid, [])):
                continue
            rows.append(dict(win=wi, id=wid, t_hs=round(a["HS"], 2), human=params(h), A=params(a)))
    return rows


def bland_altman(d):
    d = np.asarray(d, float)
    bias, sd_ = float(d.mean()), float(d.std(ddof=1))
    return dict(bias=bias, sd=sd_, loa_low=bias - 1.96 * sd_, loa_high=bias + 1.96 * sd_)


def gait_stats(strides, n_win, idx):
    out = []
    for p, unit in PARAMS:
        h = np.array([r["human"][p] for r in strides])
        a = np.array([r["A"][p] for r in strides])
        win = np.array([r["win"] for r in strides])
        ic = icc(np.c_[h, a])
        ba = bland_altman(h - a)
        # cluster bootstrap over windows for the ICCs
        per = [np.where(win == i)[0] for i in range(n_win)]
        b21, b31 = [], []
        for draw in idx:
            sel = np.concatenate([per[i] for i in draw])
            if len(sel) < 3:
                continue
            r = icc(np.c_[h[sel], a[sel]])
            b21.append(r["icc21"]), b31.append(r["icc31"])
        b21, b31 = np.array(b21), np.array(b31)
        b21, b31 = b21[np.isfinite(b21)], b31[np.isfinite(b31)]
        out.append(dict(parameter=p, unit=unit, n_strides=int(len(h)), n_windows=int(len(set(win))),
                        mean_human=float(h.mean()), mean_A=float(a.mean()), sd_A=float(a.std(ddof=1)),
                        icc21=ic["icc21"], icc21_ci=[float(np.percentile(b21, 2.5)), float(np.percentile(b21, 97.5))],
                        icc21_band=kl(ic["icc21"]),
                        icc31=ic["icc31"], icc31_ci=[float(np.percentile(b31, 2.5)), float(np.percentile(b31, 97.5))],
                        icc31_band=kl(ic["icc31"]),
                        mad=float(np.abs(h - a).mean()), **ba))
    return out


# ---------------------------------------------------------------- events
def event_stats(s):
    rows = []
    tot = dict(h=0, a=0, m50=0, m150=0, d=[])
    for k in TYPES:
        c, d = s["counts"][k], np.array(s["diffs"][k]) * 1000
        r = dict(event=k, n_human=c["h"], n_A=c["a"], n_pairs150=int(len(d)))
        r.update(bland_altman(d))
        for ms in (10, 20, 50):
            r[f"within_{ms}ms"] = float((np.abs(d) <= ms + EPS * 1000).mean())
        for ms in (50, 150):
            r[f"f1_{ms}ms"] = float(2 * c[f"m{ms}"] / (c["h"] + c["a"]))
        rows.append(r)
        tot["h"] += c["h"]; tot["a"] += c["a"]; tot["m50"] += c["m50"]; tot["m150"] += c["m150"]; tot["d"] += list(d)
    d = np.array(tot["d"])
    r = dict(event="all", n_human=tot["h"], n_A=tot["a"], n_pairs150=int(len(d)), **bland_altman(d))
    for ms in (10, 20, 50):
        r[f"within_{ms}ms"] = float((np.abs(d) <= ms + EPS * 1000).mean())
    for ms in (50, 150):
        r[f"f1_{ms}ms"] = float(2 * tot[f"m{ms}"] / (tot["h"] + tot["a"]))
    rows.append(r)
    return rows


# ---------------------------------------------------------------- driver
def phase_block(wd, idx):
    cms = win_cms(wd)
    cm4 = cms.sum(0)
    cms3 = np.array([MERGE3 @ c @ MERGE3.T for c in cms])
    out = {}
    for name, per, names in (("4phase", cms, lb.PHASES), ("3phase", cms3, PHASES3)):
        c = coeffs(per.sum(0))
        for stat in ("kappa", "pabak", "ac1", "alpha"):
            ci, nb = boot_ci(lambda m, st=stat: coeffs(m)[st], per, idx)
            c[f"{stat}_ci"] = ci
            assert ci[0] - 1e-9 <= c[stat] <= ci[1] + 1e-9, (name, stat, c[stat], ci)
        c["kappa_band"] = lk(c["kappa"])
        c["n_boot_valid"] = nb
        c["per_phase"] = per_phase(per.sum(0), names)
        out[name] = c
    out["confusion_rows_A_cols_human"] = cm4.tolist()
    return out


def breakdown(wd, variant):
    rows = []
    for label, key in (("pace", lambda w: w["pace"]), ("person", lambda w: ha.person_of(w["rec"]))):
        for g, sub in sorted(ha.groups(wd, key).items()):
            cm = win_cms(sub).sum(0)
            c4, c3 = coeffs(cm), coeffs(MERGE3 @ cm @ MERGE3.T)
            rows.append(dict(variant=variant, by=label, group=g, windows=len(sub), n_samples=c4["n_samples"],
                             percent_agree_4=c4["percent_agree"], kappa_4=c4["kappa"], ac1_4=c4["ac1"],
                             percent_agree_3=c3["percent_agree"], kappa_3=c3["kappa"], ac1_3=c3["ac1"],
                             kappa_4_band=lk(c4["kappa"])))
    return rows


def r3(v):
    return round(v, 3) if isinstance(v, float) else v


def flat_csv_rows(rows):
    out = []
    for r in rows:
        q = {}
        for k, v in r.items():
            if isinstance(v, list) and len(v) == 2:
                q[f"{k}_low"], q[f"{k}_high"] = r3(v[0]), r3(v[1])
            else:
                q[k] = r3(v)
        out.append(q)
    return out


def main(db_dir, include_all=False):
    checks = dict(icc=check_icc(), coefficients_2x2=check_coeffs())
    wd = ha.collect(db_dir, include_all)
    dis = ha.disagreements(wd)
    cls = ha.load_classes()
    for r in dis:
        c = cls.get((r["id"], r["type"], r["t_h"], r["t_a"]), {})
        r["class"] = c.get("class", "")
    drop = [r for r in dis if r["type"] == "HS" and r["class"] == "a"]
    variants = [("raw", wd)] + ([("excl_classA_HS", ha.apply_drop(wd, drop))] if cls else [])
    excl = excl_spans(db_dir)
    idx = boot_idx(len(wd))
    ref = json.load(open(OUT / "summary.json"))

    res = dict(variants={})
    phase_rows, ev_rows, gait_rows, bd_rows = [], [], [], []
    for v, w_ in variants:
        s = ha.score(w_)
        ph = phase_block(w_, idx)
        # sanity: Cohen's kappa from the confusion matrix equals human_agreement.py's
        assert abs(ph["4phase"]["kappa"] - s["kappa"]) < 1e-12
        assert round(ph["4phase"]["kappa"], 4) == ref[v]["phase"]["kappa"], (v, ph["4phase"]["kappa"])
        assert abs(ph["3phase"]["percent_agree"] - ha.agree3(s["cm"])) < 1e-12
        ev = event_stats(s)
        st = paired_strides(w_, excl)
        gs = gait_stats(st, len(w_), idx)
        bd = breakdown(w_, v)
        res["variants"][v] = dict(windows=len(w_), phase=ph, events=ev, gait_parameters=gs,
                                  strides=[dict(id=r["id"], t_hs_A=r["t_hs"], human={k: round(x, 2) for k, x in r["human"].items()},
                                                A={k: round(x, 2) for k, x in r["A"].items()}) for r in st],
                                  breakdowns=bd)
        for nm in ("4phase", "3phase"):
            c = ph[nm]
            phase_rows.append(dict(variant=v, phases=nm, scope="overall", n_samples=c["n_samples"],
                                   percent_agree=c["percent_agree"], kappa=c["kappa"], kappa_ci=c["kappa_ci"],
                                   kappa_band=c["kappa_band"], pabak=c["pabak"], pabak_ci=c["pabak_ci"],
                                   ac1=c["ac1"], ac1_ci=c["ac1_ci"], alpha=c["alpha"], alpha_ci=c["alpha_ci"]))
            for p in c["per_phase"]:
                phase_rows.append(dict(variant=v, phases=nm, scope=p["phase"], kappa=p["kappa"], f1=p["f1"],
                                       precision=p["precision"], recall=p["recall"],
                                       prevalence_A=p["prevalence_A"], prevalence_human=p["prevalence_human"]))
        ev_rows += [dict(variant=v, **r) for r in ev]
        gait_rows += [dict(variant=v, **r) for r in gs]
        bd_rows += bd

    res.update(
        description="Human second annotator vs annotator A (AI agents + partial human review); 10 windows x 8 s, "
                    "100 Hz, one leg. Built on human_agreement.py (same scoped marks, labels and variants).",
        methods=dict(
            phases="Per-sample labels at 100 Hz over the scored samples of human_agreement.py. Confusion rows = A, "
                   "cols = human. 3-phase merges STANCE and PRE_SWING.",
            coefficients="Cohen's kappa (pe = sum of marginal products); PABAK = (k*po - 1)/(k - 1); Gwet's AC1 "
                         "(pe = sum pi_c(1 - pi_c)/(k - 1), pi_c = mean of the two marginals); Krippendorff's alpha, "
                         "nominal, 2 coders, from the coincidence matrix. Per-phase: one-vs-rest kappa and F1 "
                         "(human against A as reference).",
            bootstrap=f"Cluster bootstrap over windows: {N_BOOT} draws of {len(wd)} windows with replacement, "
                      f"numpy default_rng({SEED}), percentile 95 % CI. Only {len(wd)} clusters, so the CIs are "
                      "approximate and probably somewhat too narrow.",
            events="Pairs matched one-to-one within +-150 ms (human_agreement.match). Bland-Altman on human - A: "
                   "bias = mean, LoA = bias +- 1.96 SD (SD with ddof = 1). F1 = 2 * matched / (n_human + n_A).",
            gait="Stride = HS -> PO -> TO -> MS -> next HS, complete for both annotators (exactly one PO, TO, MS in "
                 f"order, stride <= {MAX_STRIDE_S} s), both HS matched one-to-one within +-150 ms, no excluded "
                 "span inside. Stance = HS -> TO, swing = TO -> next HS. ICC(2,1) two-way random absolute agreement "
                 "and ICC(3,1) two-way mixed consistency, single rater (Shrout & Fleiss 1979); CIs by the same "
                 "window cluster bootstrap. Bland-Altman on human - A.",
            bands=dict(landis_koch_kappa="<0 poor, 0-0.20 slight, 0.21-0.40 fair, 0.41-0.60 moderate, "
                                         "0.61-0.80 substantial, 0.81-1.00 almost perfect",
                       koo_li_2016_icc="<0.5 poor, 0.5-0.75 moderate, 0.75-0.9 good, >0.9 excellent")),
        sanity_checks=dict(**checks,
                           kappa_reproduced={v: round(res["variants"][v]["phase"]["4phase"]["kappa"], 4) for v, _ in variants},
                           kappa_reference_summary_json={v: ref[v]["phase"]["kappa"] for v, _ in variants},
                           bootstrap_ci_contains_point="asserted for kappa, PABAK, AC1, alpha (4- and 3-phase, both variants)"),
        n_excluded_classA_HS_pairs=len(drop))

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "agreement_stats.json", "w") as f:
        json.dump(res, f, indent=1)
    ha.write_csv(OUT / "phase_agreement_stats.csv", flat_csv_rows(phase_rows))
    ha.write_csv(OUT / "event_timing_stats.csv", flat_csv_rows(ev_rows))
    ha.write_csv(OUT / "gait_parameter_icc.csv", flat_csv_rows(gait_rows))
    ha.write_csv(OUT / "breakdown_stats.csv", flat_csv_rows(bd_rows))
    write_md(res, len(wd), len(drop))
    print_summary(res)


# ---------------------------------------------------------------- report
def f3(v):
    return f"{v:.3f}"


def ci(c):
    return f"{c[0]:.3f}–{c[1]:.3f}"


def write_md(res, n_win, n_drop):
    R, X = res["variants"]["raw"], res["variants"].get("excl_classA_HS")
    L = []
    L.append("# Inter-annotator agreement: fuller statistics\n")
    L.append(f"Human second annotator vs annotator A, same {n_win} windows (8 s each, 100 Hz) and scoring as "
             "`AGREEMENT.md`. **Raw** = all scored samples and marks; **excl. (a)** = the "
             f"{n_drop} HS pairs where the human broke the guide's HS rule are left out.\n")
    prev = [p["prevalence_A"] for p in R["phase"]["4phase"]["per_phase"]]
    L.append("**Statistics used.** *Cohen's κ* corrects percent agreement for agreement expected by chance. "
             "κ is depressed when class prevalences are unequal (the kappa paradox), so we also report *PABAK* "
             "(prevalence- and bias-adjusted κ) and *Gwet's AC1*, which are robust to it. *Krippendorff's α* "
             "(nominal) is the standard reliability measure across fields. Here the four phases cover "
             f"{min(prev):.0%}–{max(prev):.0%} of samples, so all four coefficients come out close together. "
             "For continuous gait parameters we use *ICC* (Shrout & Fleiss; ICC(2,1) = two-way random, absolute "
             "agreement, so a systematic offset between annotators lowers it; ICC(3,1) = consistency, which "
             "ignores such an offset) and *Bland–Altman* bias with 95 % limits of agreement (LoA = bias ± 1.96 SD). "
             f"The 95 % CIs come from a cluster bootstrap that resamples whole windows ({N_BOOT} draws, seed {SEED}), "
             f"because samples within a window are autocorrelated. With only {n_win} clusters the CIs are "
             "approximate and probably somewhat narrow. Bands: Landis & Koch for κ (<0 poor, 0–0.20 slight, "
             "0.21–0.40 fair, 0.41–0.60 moderate, 0.61–0.80 substantial, 0.81–1.00 almost perfect). Koo & Li 2016 "
             "for ICC (<0.5 poor, 0.5–0.75 moderate, 0.75–0.9 good, >0.9 excellent).\n")

    L.append("**Per-sample phase agreement** (95 % CI)\n")
    L.append("| variant | phases | agree | Cohen's κ | PABAK | Gwet's AC1 | Krippendorff's α |")
    L.append("|---|---|---|---|---|---|---|")
    for v, V in (("raw", R), ("excl. (a)", X)):
        if V is None:
            continue
        for nm, lab in (("4phase", "4"), ("3phase", "3")):
            c = V["phase"][nm]
            L.append(f"| {v} | {lab} | {c['percent_agree']:.1%} | {f3(c['kappa'])} ({ci(c['kappa_ci'])}) | "
                     f"{f3(c['pabak'])} ({ci(c['pabak_ci'])}) | {f3(c['ac1'])} ({ci(c['ac1_ci'])}) | "
                     f"{f3(c['alpha'])} ({ci(c['alpha_ci'])}) |")
    pp = R["phase"]["4phase"]["per_phase"]
    L.append("\nPer phase (raw, one-vs-rest, human against A): " + "; ".join(
        f"{p['phase']} κ {p['kappa']:.3f}, F1 {p['f1']:.3f}" for p in pp) + ".\n")

    L.append("**Event timing** (human − A, pairs within ±150 ms; raw)\n")
    L.append("| event | pairs | bias (ms) | 95 % LoA (ms) | ≤10 ms | ≤20 ms | ≤50 ms | F1 ±50 | F1 ±150 |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for r in R["events"]:
        L.append(f"| {r['event']} | {r['n_pairs150']} | {r['bias']:+.0f} | {r['loa_low']:+.0f} to {r['loa_high']:+.0f} | "
                 f"{r['within_10ms']:.0%} | {r['within_20ms']:.0%} | {r['within_50ms']:.0%} | {r['f1_50ms']:.3f} | {r['f1_150ms']:.3f} |")
    if X:
        hx = next(r for r in X["events"] if r["event"] == "HS")
        L.append(f"\nExcl. (a): HS bias {hx['bias']:+.0f} ms, LoA {hx['loa_low']:+.0f} to {hx['loa_high']:+.0f} ms, "
                 f"F1 ±50 {hx['f1_50ms']:.3f}, ±150 {hx['f1_150ms']:.3f}; other events unchanged.\n")

    g = R["gait_parameters"]
    L.append(f"**Gait parameters per stride** (raw, n = {g[0]['n_strides']} strides in {g[0]['n_windows']} windows; "
             "CIs by window bootstrap)\n")
    L.append("| parameter | mean A | ICC(2,1) (95 % CI) | ICC(3,1) | bias | 95 % LoA | mean abs diff |")
    L.append("|---|---|---|---|---|---|---|")
    for r in g:
        u = "%" if r["unit"] != "ms" else "ms"
        L.append(f"| {r['parameter'].replace('_', ' ')} ({u}) | {r['mean_A']:.0f} | {r['icc21']:.2f} ({r['icc21_ci'][0]:.2f}–{r['icc21_ci'][1]:.2f}) {r['icc21_band']} | "
                 f"{r['icc31']:.2f} | {r['bias']:+.1f} | {r['loa_low']:+.0f} to {r['loa_high']:+.0f} | {r['mad']:.1f} |")
    if X:
        gx = {r["parameter"]: r for r in X["gait_parameters"]}
        L.append(f"\nExcl. (a) (n = {gx['stride_time']['n_strides']} strides): ICC(2,1) stride time "
                 f"{gx['stride_time']['icc21']:.2f}, stance {gx['stance_time']['icc21']:.2f}, swing "
                 f"{gx['swing_time']['icc21']:.2f}, stance % {gx['stance_pct']['icc21']:.2f}, PRE_SWING "
                 f"{gx['PRE_SWING']['icc21']:.2f}.\n")

    L.append("**By pace and person** (raw, 4-phase): " + "; ".join(
        f"{b['group']} ({b['windows']} win) κ {b['kappa_4']:.3f}, AC1 {b['ac1_4']:.3f}" for b in R["breakdowns"]) + ".\n")

    L.append("**Interpretation.** " + interpretation(R, X) + "\n")
    L.append(f"**Limits.** {n_win} windows (80 s), 2 annotators, one human; annotator A is AI agents with partial "
             "human review, so this is agreement with the reference, not with an independent expert panel. "
             "Fast pace and Amjad have 2–3 windows each, so their breakdowns are indicative only. The bootstrap "
             f"has only {n_win} clusters. Event timing is measured on a 10 ms grid.\n")
    L.append("*Produced by `analysis/agreement_stats.py ../annotations/human_agreement/portal_db/human --all`; "
             "full numbers in `agreement_stats.json` and the four `*_stats.csv` / `gait_parameter_icc.csv` files.*")
    with open(OUT / "AGREEMENT_STATS.md", "w") as f:
        f.write("\n".join(L) + "\n")


def interpretation(R, X):
    c4, c3 = R["phase"]["4phase"], R["phase"]["3phase"]
    ev = {r["event"]: r for r in R["events"]}
    g = {r["parameter"]: r for r in R["gait_parameters"]}
    low = min(c4[f"{k}_ci"][0] for k in ("kappa", "pabak", "ac1", "alpha"))
    tight = [k for k in ("HS", "TO", "MS") if max(abs(ev[k]["loa_low"]), abs(ev[k]["loa_high"])) < 150]
    widest = max(max(abs(ev[k]["loa_low"]), abs(ev[k]["loa_high"])) for k in tight)
    s = (f"Per-sample phase agreement is {lk(c4['kappa'])} on every coefficient (4-phase κ {c4['kappa']:.3f}, "
         f"AC1 {c4['ac1']:.3f}, α {c4['alpha']:.3f}; 3-phase κ {c3['kappa']:.3f}), with all lower 95 % bounds at or "
         f"above {np.floor(low * 100) / 100:.2f}, so the choice of coefficient does not change the conclusion. ")
    s += (f"For {', '.join(tight[:-1])} and {tight[-1]} the limits of agreement stay within ±{widest:.0f} ms, well "
          "inside the benchmark's ±150 ms matching window, so annotator disagreement alone should rarely push a "
          f"correct detection outside it; PO is the exception (bias {ev['PO']['bias']:+.0f} ms, the human marking "
          f"earlier; LoA {ev['PO']['loa_low']:+.0f} to {ev['PO']['loa_high']:+.0f} ms, most of the way to the edge). ")
    s += (f"That PO offset is why the PO-bounded phase durations agree least (STANCE ICC(2,1) "
          f"{g['STANCE']['icc21']:.2f}, PRE_SWING {g['PRE_SWING']['icc21']:.2f}, each below its ICC(3,1)). ")
    trio = ("stride_time", "stance_time", "swing_time")
    s += (f"Stride, stance and swing time reach ICC(2,1) {g['stride_time']['icc21']:.2f}, "
          f"{g['stance_time']['icc21']:.2f} and {g['swing_time']['icc21']:.2f} (lowest band: "
          f"{kl(min(g[k]['icc21'] for k in trio))}), helped by the wide spread of paces; the per-stride LoA "
          f"(stride time {g['stride_time']['loa_low']:+.0f} to {g['stride_time']['loa_high']:+.0f} ms) are the better "
          "guide to how far one stride's value can differ between annotators.")
    return s


def print_summary(res):
    for v, V in res["variants"].items():
        print(f"== {v}")
        for nm in ("4phase", "3phase"):
            c = V["phase"][nm]
            print(f"  {nm}: agree {c['percent_agree']:.4f}  kappa {c['kappa']:.4f} {c['kappa_ci']}  pabak {c['pabak']:.4f} "
                  f"{c['pabak_ci']}  ac1 {c['ac1']:.4f} {c['ac1_ci']}  alpha {c['alpha']:.4f} {c['alpha_ci']}")
            for p in c["per_phase"]:
                print(f"     {p['phase']:18} kappa {p['kappa']:.3f}  F1 {p['f1']:.3f}  prevA {p['prevalence_A']:.3f}")
        for r in V["events"]:
            print(f"  {r['event']:4} n {r['n_pairs150']:3} bias {r['bias']:+6.1f} sd {r['sd']:5.1f} LoA {r['loa_low']:+6.1f}..{r['loa_high']:+6.1f} "
                  f"<=10 {r['within_10ms']:.2f} <=20 {r['within_20ms']:.2f} <=50 {r['within_50ms']:.2f} F1@50 {r['f1_50ms']:.3f} F1@150 {r['f1_150ms']:.3f}")
        for r in V["gait_parameters"]:
            print(f"  {r['parameter']:15} n {r['n_strides']:2} meanA {r['mean_A']:7.1f} sdA {r['sd_A']:6.1f} ICC21 {r['icc21']:.3f} "
                  f"[{r['icc21_ci'][0]:.3f},{r['icc21_ci'][1]:.3f}] ICC31 {r['icc31']:.3f} [{r['icc31_ci'][0]:.3f},{r['icc31_ci'][1]:.3f}] "
                  f"bias {r['bias']:+6.1f} LoA {r['loa_low']:+6.1f}..{r['loa_high']:+6.1f} MAD {r['mad']:.1f}")
        for b in V["breakdowns"]:
            print(f"  {b['by']:6} {b['group']:12} win {b['windows']} n {b['n_samples']} kappa4 {b['kappa_4']:.3f} ac1_4 {b['ac1_4']:.3f} "
                  f"kappa3 {b['kappa_3']:.3f} ac1_3 {b['ac1_3']:.3f}")
    print("sanity:", json.dumps(res["sanity_checks"]))
    print("wrote agreement_stats.json, phase_agreement_stats.csv, event_timing_stats.csv, gait_parameter_icc.csv, "
          "breakdown_stats.csv, AGREEMENT_STATS.md in", OUT)


if __name__ == "__main__":
    main(sys.argv[1], "--all" in sys.argv)
