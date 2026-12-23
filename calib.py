"""Candidate evidence features for a NOT_FOUND rule. Reads an index; changes nothing.

For every query (best crop per frame):
  best       highest frame score
  contrast   best minus the mean frame score
  swap_gain  colour check: if the query names exactly one colour, re-score it with every other colour
             in its place; swap_gain = (best score of the best variant) - (best score of the original).
             Large positive = a different colour fits the footage better than the colour that was asked for.
             Queries with no colour word, or several different colours, are skipped (shown as '-').
Usage: python calib.py --index index_multicrop --queries queries_all.json --out results/s3_calib.json
"""
import argparse
import json
import re
from pathlib import Path

from main import embed_text, frame_scores, load_index, load_model, pick_device

COLOURS = ["red", "orange", "yellow", "green", "blue", "pink", "purple", "brown",
           "black", "white", "gray", "silver"]
PATTERN = re.compile(r"\b(" + "|".join(COLOURS + ["grey"]) + r")\b", re.I)


def colour_variants(text):
    found = {m.lower() for m in PATTERN.findall(text)}
    if len(found) != 1:
        return None, []
    c = found.pop()
    return c, [(c2, re.sub(r"\b" + c + r"\b", c2, text, flags=re.I)) for c2 in COLOURS if c2 != c]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--index", required=True)
    p.add_argument("--queries", required=True)
    p.add_argument("--out")
    a = p.parse_args()
    idx, meta, E, k = load_index(a.index)
    device = pick_device()
    model, _, tok = load_model(meta["model"], meta["pretrained"], device)

    def scores(text):
        t = embed_text(model, tok, device, [text])[0]
        return frame_scores(E, k, t, "max")[0]

    rows = []
    for q in json.loads(Path(a.queries).read_text()):
        fs = scores(q["text"])
        best = float(fs.max())
        row = {"id": q["id"], "best": round(best, 4), "contrast": round(best - float(fs.mean()), 4),
               "swap_gain": None, "swap_colour": None}
        colour, variants = colour_variants(q["text"])
        if variants:
            vb = [(float(scores(v).max()), c2) for c2, v in variants]
            g, c2 = max(vb)
            row["swap_gain"], row["swap_colour"] = round(g - best, 4), f"{colour}->{c2}"
        rows.append(row)
    print(f'{"id":4} {"best":>7} {"contrast":>9} {"swap_gain":>10}  swap')
    for r in rows:
        sg = "-" if r["swap_gain"] is None else f'{r["swap_gain"]:+.4f}'
        print(f'{r["id"]:4} {r["best"]:7.4f} {r["contrast"]:9.4f} {sg:>10}  {r["swap_colour"] or ""}')
    if a.out:
        Path(a.out).write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()