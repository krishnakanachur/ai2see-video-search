"""Diagnostic: how far does each PART of a query match better in another video than in the winning one?

Uses the same clause splitter as the NOT_FOUND rule (reject.py). Prints part_gap per query; changes nothing.
Usage: python parts.py --index index_multicrop --queries queries_all.json [--ids Q01,Q03] [--out file.json]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from main import embed_text, frame_scores, load_index, load_model, pick_device
from reject import clauses


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--index", required=True)
    p.add_argument("--queries", required=True)
    p.add_argument("--ids", help="comma separated ids to print (default: all)")
    p.add_argument("--out")
    a = p.parse_args()
    idx, meta, E, k = load_index(a.index)
    vids = np.array([f["video_id"] for f in meta["frames"]])
    device = pick_device()
    model, _, tok = load_model(meta["model"], meta["pretrained"], device)

    def scores(text):
        t = embed_text(model, tok, device, [text])[0]
        return frame_scores(E, k, t, "max")[0]

    want = set(a.ids.split(",")) if a.ids else None
    rows = []
    for q in json.loads(Path(a.queries).read_text()):
        if want and q["id"] not in want:
            continue
        win = vids[int(scores(q["text"]).argmax())]
        gaps = []
        for c in clauses(q["text"]):
            s = scores("a photo of " + c)
            gaps.append((round(float(s.max() - s[vids == win].max()), 4), c))
        g, worst = max(gaps) if gaps else (None, "")
        rows.append({"id": q["id"], "video": str(win), "part_gap": g, "worst_part": worst,
                     "parts": [c for _, c in gaps], "gaps": [x for x, _ in gaps]})
    print(f'{"id":4} {"video":5} {"part_gap":>9}  worst part   (all clauses: gap)')
    for r in rows:
        allp = "; ".join(f"{c}:{g:.3f}" for c, g in zip(r["parts"], r["gaps"]))
        pg = "-" if r["part_gap"] is None else f'{r["part_gap"]:.4f}'
        print(f'{r["id"]:4} {r["video"]:5} {pg:>9}  {r["worst_part"]}   [{allp}]')
    if a.out:
        Path(a.out).write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()