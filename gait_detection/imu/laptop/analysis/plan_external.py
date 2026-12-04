"""Annotation chunks + plot windows for the held-out external recording(s) only.
Appends to annotations/chunks.json (replacing earlier chunks of the same recordings).
Usage: plan_external.py IMG_DIR [REC ...]   (default: every recording in saker_data.EXTERNAL)"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan_chunks as pc  # noqa: E402
import saker_data as sd  # noqa: E402

if __name__ == "__main__":
    img = Path(sys.argv[1])
    img.mkdir(parents=True, exist_ok=True)
    recs = sys.argv[2:] or list(sd.EXTERNAL)
    saved, sd.RECORDINGS = sd.RECORDINGS, {r: sd.ALL[r] for r in recs}
    new = pc.plan(img)
    sd.RECORDINGS = saved
    p = sd.ANNOT / "chunks.json"
    old = [c for c in json.load(open(p)) if c["rec"] not in recs]
    json.dump(old + new, open(p, "w"), indent=1)
    jobs = [(c["rec"], w["start"], w["end"], w["png"]) for c in new for w in c["windows"] + c["fine"]]
    with ProcessPoolExecutor(8) as ex:
        list(ex.map(pc._render, jobs, chunksize=4))
    for c in new:
        print(c["id"], c["start"], c["end"], len(c["windows"]), len(c["fine"]), c["tasks"])
