"""Pick a blind sub-sample of walking windows for a second (human) annotator.

12 windows of 8 s (plus 1 s context each side) from the scored test region,
4 per pace (walk_normal / walk_slow / walk_fast), every recording at least once,
at most 12 % Wi-Fi gaps, at most 0.5 s of annotator A's 'unclear' spans, no 'still',
no two windows overlapping.
Writes annotations/human_agreement/windows.json (window list) and
annotations/human_agreement/portal_data.json (signals for the portal; no marks).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import methods as M  # noqa: E402
import saker_data as sd  # noqa: E402

OUT = sd.LAPTOP / "annotations" / "human_agreement"
CORE, PAD = 8.0, 1.0
PACES = ("walk_normal", "walk_slow", "walk_fast")


def candidates(rec):
    R = M.Rec(rec)
    marks = json.load(open(sd.LAPTOP / "annotations" / "merged" / f"{rec}_marks.json"))
    unclear, still = marks.get("unclear", []), marks.get("still", [])
    out = []
    for pace in PACES:
        idx = np.flatnonzero(R.task == pace)
        if not len(idx):
            continue
        t0, t1 = max(R.tg[idx[0]] + 2, R.setup_end + PAD), R.tg[idx[-1]] - 2 - CORE
        for a in np.arange(t0, t1, 2.0):
            b = a + CORE
            m = (R.tg >= a) & (R.tg < b)
            overlap = sum(max(0, min(e, b) - max(s, a)) for s, e in unclear)
            if (~R.received[m]).mean() > 0.12 or overlap > 0.5 or any(s < b and e > a for s, e in still):
                continue
            out.append((rec, pace, round(float(a), 2)))
    return R, out


def main():
    rng = np.random.default_rng(7)
    Rs, pool = {}, {}
    for rec in sd.RECORDINGS:
        Rs[rec], c = candidates(rec)
        for x in c:
            pool.setdefault(x[1], []).append(x)
    recs = list(sd.RECORDINGS)
    rng.shuffle(recs)
    chosen = []

    def free(c):
        return all(c[0] != x[0] or abs(c[2] - x[2]) >= CORE + 2 * PAD for x in chosen)

    def take(pace, rec=None):
        opts = [c for c in pool.get(pace, []) if (rec is None or c[0] == rec) and free(c)]
        if rec is None:   # prefer recordings used least so far
            n = {r: sum(x[0] == r for x in chosen) for r in recs}
            opts = [c for c in opts if n[c[0]] == min(n[o[0]] for o in opts)] if opts else opts
        if opts:
            chosen.append(opts[rng.integers(len(opts))])
            return True
        return False

    for i, rec in enumerate(recs):   # every recording once, paces cycling
        for k in range(3):
            pace = PACES[(i + k) % 3]
            if sum(c[1] == pace for c in chosen) < 4 and take(pace, rec):
                break
    for pace in PACES:
        while sum(c[1] == pace for c in chosen) < 4 and take(pace):
            pass
    rng.shuffle(chosen)
    wins, data = [], []
    for i, (rec, pace, a) in enumerate(chosen):
        R = Rs[rec]
        m = (R.tg >= a - PAD) & (R.tg < a + CORE + PAD)
        rcv = R.received[m]
        def arr(x):
            return [round(float(v), 1) if ok else None for v, ok in zip(x[m], rcv)]
        wid = f"w{i + 1:02d}"
        wins.append(dict(id=wid, rec=rec, pace=pace, start=a, end=round(a + CORE, 2)))
        data.append(dict(id=wid, t0=round(float(R.tg[m][0]), 2), start=a, end=round(a + CORE, 2),
                         shank=arr(R.sig["shank_sag"]), thigh=arr(R.sig["thigh_sag"]),
                         acc=[round(float(v), 3) if ok else None for v, ok in zip(R.sig["shank_acc_dyn"][m], rcv)]))
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(wins, open(OUT / "windows.json", "w"), indent=1)
    json.dump(data, open(OUT / "portal_data.json", "w"), separators=(",", ":"))
    for w in wins:
        print(w)


if __name__ == "__main__":
    main()
