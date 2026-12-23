"""Per-query evidence features, for choosing a NOT_FOUND rule. Reads an index; changes nothing.

For each query, over all frames (best crop per frame):
  best     highest frame score
  contrast best minus the mean frame score (how far the winner stands above a typical frame)
  z        contrast divided by the std of frame scores
Usage: python diag.py --index index_multicrop --queries queries_all.json [--out results/diag.json]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from main import embed_text, frame_scores, load_index, load_model, pick_device


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--index", required=True)
    p.add_argument("--queries", required=True)
    p.add_argument("--out")
    a = p.parse_args()
    idx, meta, E, k = load_index(a.index)
    device = pick_device()
    model, _, tok = load_model(meta["model"], meta["pretrained"], device)
    rows = []
    for q in json.loads(Path(a.queries).read_text()):
        t = embed_text(model, tok, device, [q["text"]])[0]
        fs, _ = frame_scores(E, k, t, "max")
        j = int(fs.argmax())
        best, mu, sd = float(fs[j]), float(fs.mean()), float(fs.std())
        fr = meta["frames"][j]
        rows.append({"id": q["id"], "where": f'{fr["video_id"]}@{fr["time_s"]}',
                     "best": round(best, 4), "contrast": round(best - mu, 4),
                     "z": round((best - mu) / sd, 2)})
    print(f'{"id":4} {"where":9} {"best":>7} {"contrast":>9} {"z":>6}')
    for r in rows:
        print(f'{r["id"]:4} {r["where"]:9} {r["best"]:7.4f} {r["contrast"]:9.4f} {r["z"]:6.2f}')
    if a.out:
        Path(a.out).write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()