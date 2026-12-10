"""Rebuild the SAKER gait dataset folder (dataset/) from the repo; README.md is written by hand.

Sources (all in gait_detection/imu/laptop/):
  data/*.csv                         raw recordings  -> raw/<ID>.csv (copied byte for byte)
  annotations/merged/<ID>_marks.json events, still and unclear spans the benchmark used
  annotations/raw|reviewed/*.json    irregular spans (not kept in the merged files)
  annotations/human_agreement/       blind human cross-annotation
  analysis/stranger_validation.py    SR1 stretches excluded from scoring
Labels are built with the pipeline's own code (saker_data.py, labels.py), so the
per-sample phases are exactly the ones the benchmark scored against.

Usage: python dataset/export_dataset.py      (needs numpy; prints the counts at the end)
"""
import ast
import csv
import hashlib
import json
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
REPO = OUT.parent
ANALYSIS = REPO / "gait_detection" / "imu" / "laptop" / "analysis"
sys.path.insert(0, str(ANALYSIS))
import labels as lb  # noqa: E402
import saker_data as sd  # noqa: E402

TYPES = lb.TYPES
PARTICIPANT = {"Y": "Participant 1", "A": "Participant 2", "S": "Participant 3"}
LEG = {"YR": "right", "YL": "left", "AL": "left", "SR": "right"}
FOOTWEAR = {"Y": "sneakers", "A": "slippers", "S": "not recorded"}
# First-pass annotator per chunk (gait_detection/imu/laptop/analysis/HANDOFF.md); SR1's chunks were
# marked later by Claude Opus and all reviewed.
SONNET = {"AL2_c00", "AL2_c01", "AL2_c03", "AL2_c04", "AL2_c05", "AL2_c06", "AL2_c07",
          "YL1_c01", "YL1_c02", "YL3_c06", "YL3_c07", "YR2_c05", "YR2_c06", "YR2_c07"}
# Counts quoted in the capstone report, checked at the end.
REPORT = {"benchmark_events": 7188, "SR1": {"HS": 231, "PO": 218, "TO": 225, "MS": 222},
          "test_samples": 212435, "test_sure_HS": 1394}


def write_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def irregular_spans(rec):
    """Irregular spans of the chunks the merge used, clipped to each chunk, as labels.merge does."""
    spans = []
    for c, p in lb.chunk_files("final"):
        if c["rec"] == rec:
            spans += lb._clip_spans(json.load(open(p)).get("irregular", []), c["start"], c["end"])
    return lb._union(spans)


def sr1_excluded():
    src = (ANALYSIS / "stranger_validation.py").read_text()
    return ast.literal_eval(re.search(r"^EXCLUDE = (\{.*\})$", src, re.M).group(1))


def f2(x):
    return f"{x:.2f}"


def main():
    excluded = sr1_excluded()
    reviewed = {p.stem for p in (sd.ANNOT / "reviewed").glob("*.json")}
    chunks = json.load(open(sd.ANNOT / "chunks.json"))
    rec_rows, seg_rows, counts, test = [], [], {}, {}

    for rec, name in sd.ALL.items():
        src = sd.DATA / (name + ".csv")
        (OUT / "raw").mkdir(exist_ok=True)
        shutil.copyfile(src, OUT / "raw" / f"{rec}.csv")
        assert sha(src) == sha(OUT / "raw" / f"{rec}.csv")

        d = sd.load(rec)
        tg, received, _, task_g = sd.grid(d, keys=())
        marks = lb.load_marks(rec)
        lab = lb.phase_labels(marks, tg)

        ev = sorted(marks["events"], key=lambda e: e["t"])
        write_csv(OUT / "labels" / f"{rec}_events.csv",
                  ["time_s", "grid_index", "event", "unsure", "source", "chunk"],
                  [[e["t"], int(round(e["t"] * sd.FS)), e["type"], int(e.get("conf") == "unsure"),
                    "reviewed" if e["chunk"] in reviewed else "first_pass", e["chunk"]] for e in ev])

        spans = [(a, b, "still") for a, b in marks["still"]]
        spans += [(a, b, "irregular") for a, b in irregular_spans(rec)]
        spans += [(a, b, "unclear") for a, b in marks["unclear"]]
        spans += [(a, b, "gap") for a, b in sd.gaps(d)]
        spans += [(a, b, "excluded") for a, b in excluded.get(rec, [])]
        write_csv(OUT / "labels" / f"{rec}_spans.csv", ["start_s", "end_s", "kind"],
                  [[round(a, 3), round(b, 3), k] for a, b, k in sorted(spans)])

        write_csv(OUT / "labels" / f"{rec}_phases.csv", ["grid_index", "time_s", "received", "task", "phase"],
                  [[i, f2(tg[i]), int(received[i]), task_g[i], int(lab[i])] for i in range(len(tg))])

        segs = sd.task_segments(d)
        for task, a, b in segs:
            seg_rows.append([rec, task, f2(a), f2(b)])
        c = Counter(e["type"] for e in ev)
        u = Counter(e["type"] for e in ev if e.get("conf") == "unsure")
        counts[rec] = (c, u, len(marks["still"]), len(irregular_spans(rec)), len(marks["unclear"]))
        test[rec] = (int(((tg >= d["setup_end"]) & received & (lab >= 0)).sum()),
                     sum(e["type"] == "HS" and e.get("conf") != "unsure" and e["t"] >= d["setup_end"] for e in ev))
        rec_rows.append([
            rec, PARTICIPANT[rec[0]], LEG[rec[:2]], FOOTWEAR[rec[0]], name[:8] if name[0] == "2" else "",
            int("partial" in name), f2(d["t"][-1]), len(d["t"]), len(tg), f"{100 * (1 - received.mean()):.1f}",
            " > ".join(s[0] for s in segs), f2(d["walk0"]), f2(d["cal_end"]), f2(d["setup_end"]),
            d["shank_axis"], *(f"{x:.4f}" for x in d["thigh_dir"]), *d["fsm_thresholds"],
            *(c[k] for k in TYPES), *(u[k] for k in TYPES)])

    write_csv(OUT / "recordings.csv",
              ["recording", "participant", "leg", "footwear", "date", "partial", "duration_s", "received_samples",
               "grid_samples", "missing_pct", "tasks", "walk_normal_start_s", "cal_end_s", "test_start_s",
               "shank_axis", "thigh_dir_x", "thigh_dir_y", "thigh_dir_z", "fsm_swingEnter", "fsm_pushOffEnter",
               "fsm_heelStrike", "n_HS", "n_PO", "n_TO", "n_MS", "unsure_HS", "unsure_PO", "unsure_TO", "unsure_MS"],
              rec_rows)
    write_csv(OUT / "tasks" / "task_segments.csv", ["recording", "task", "start_s", "end_s"], seg_rows)
    write_csv(OUT / "labels" / "chunks.csv", ["chunk", "recording", "start_s", "end_s", "first_pass", "reviewed"],
              [[c["id"], c["rec"], c["start"], c["end"],
                "sonnet" if c["id"] in SONNET else "opus",
                int(c["id"] in reviewed)] for c in chunks])

    # Human cross-annotation (blind, 8 s windows; marks include ~1 s of context either side).
    ha = sd.ANNOT / "human_agreement"
    win_rows, mark_rows, unclear_rows = [], [], []
    for w in json.load(open(ha / "windows.json")):
        p = ha / "portal_db" / "human" / f"{w['id']}.json"
        doc = json.load(open(p)) if p.exists() else {}
        win_rows.append([w["id"], w["rec"], w["pace"], w["start"], w["end"], int(bool(doc.get("done")))])
        mark_rows += [[w["id"], e["t"], e["type"], int(bool(e.get("unsure")))]
                      for e in sorted(doc.get("events", []), key=lambda e: e["t"])]
        unclear_rows += [[w["id"], a, b] for a, b in doc.get("unclear", [])]
    write_csv(OUT / "human_agreement" / "windows.csv",
              ["window", "recording", "pace", "start_s", "end_s", "completed"], win_rows)
    write_csv(OUT / "human_agreement" / "human_marks.csv", ["window", "time_s", "event", "unsure"], mark_rows)
    write_csv(OUT / "human_agreement" / "human_unclear.csv", ["window", "start_s", "end_s"], unclear_rows)

    # Annotation guide and its worked examples, with participant names replaced.
    names = sorted({sd.PERSON[r] for r in sd.RECORDINGS})
    guide = (sd.ANNOT / "ANNOTATION_GUIDE.md").read_text()
    for r in sd.RECORDINGS:
        guide = guide.replace(sd.PERSON[r].capitalize(), PARTICIPANT[r[0]])
    (OUT / "ANNOTATION_GUIDE.md").write_text(guide)
    (OUT / "examples").mkdir(exist_ok=True)
    for p in (sd.ANNOT / "examples").iterdir():
        shutil.copyfile(p, OUT / "examples" / p.name)

    # ---- checks and counts ----
    for p in OUT.rglob("*"):
        if p.is_file() and p.suffix in (".csv", ".md", ".json", ".py"):
            text = (p.name + p.read_text(errors="ignore")).lower()
            assert not any(n in text for n in names), f"participant name in {p}"
    print(f"{'rec':4} {'HS':>5} {'PO':>5} {'TO':>5} {'MS':>5} {'total':>6}  unsure HS/PO/TO/MS     still irreg unclear")
    tot, tot_u = Counter(), Counter()
    for rec, (c, u, ns, ni, nu) in counts.items():
        print(f"{rec:4} " + " ".join(f"{c[k]:5d}" for k in TYPES) + f" {sum(c.values()):6d}  "
              + " ".join(f"{u[k] / c[k]:4.0%}" for k in TYPES) + f"  {ns:7d} {ni:5d} {nu:7d}")
        if rec in sd.RECORDINGS:
            tot, tot_u = tot + c, tot_u + u
    print(f"7 benchmark recordings: {sum(tot.values())} events {dict(tot)}; unsure "
          + ", ".join(f"{k} {tot_u[k] / tot[k]:.0%}" for k in TYPES))
    pre = sum(1 for c, p in lb.chunk_files("final") if c["rec"] in sd.RECORDINGS
              for e in json.load(open(p))["events"] if e.get("type") in TYPES and c["start"] <= e["t"] < c["end"])
    print(f"  before joining marks duplicated across chunk edges: {pre}; report {REPORT['benchmark_events']}")
    sr1 = counts["SR1"][0]
    print(f"SR1: {sum(sr1.values())} marks {dict(sr1)}; report {sum(REPORT['SR1'].values())} {REPORT['SR1']}")
    ts = sum(test[r][0] for r in sd.RECORDINGS)
    hs = sum(test[r][1] for r in sd.RECORDINGS)
    print(f"test set (after walk_normal start + 30 s): {ts} labelled received samples, {hs} sure HS; "
          f"report {REPORT['test_samples']}, {REPORT['test_sure_HS']}")
    done = [r for r in win_rows if r[5]]
    n_in = sum(1 for m in mark_rows for w in done if m[0] == w[0] and w[3] <= m[1] < w[4])
    print(f"human cross-annotation: {len(done)} completed windows from {len({w[1] for w in done})} recordings, "
          f"{n_in} marks inside the windows ({len(mark_rows)} with context)")
    size = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file())
    print(f"dataset/ size: {size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
