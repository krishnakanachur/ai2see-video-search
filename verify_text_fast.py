"""Offline check, not part of the graded run: does embed_text_fast give the same vectors as the library encoder on the
REAL weights, for every text that `search` encodes for these queries? Also: does every query pick the same best frame?
Usage: python verify_text_fast.py --index index_multicrop --queries queries_all.json"""
import argparse
import json
from pathlib import Path

import numpy as np

from main import embed_text, embed_text_fast, frame_scores, load_index, load_model, pick_device
from reject import clauses
from temporal import parse_temporal


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--index", required=True)
    p.add_argument("--queries", required=True)
    a = p.parse_args()
    _, meta, E, k = load_index(a.index)
    device = pick_device()
    model, _, tok = load_model(meta["model"], meta["pretrained"], device)
    texts = []
    for q in json.loads(Path(a.queries).read_text()):
        texts.append(q["text"])
        tq = parse_temporal(q["text"])
        texts += [tq.target, tq.anchor] if tq else []
        texts += ["a photo of " + c for c in clauses(q["text"])]
    ref, fast = embed_text(model, tok, device, texts), embed_text_fast(model, tok, device, texts)
    cos = (ref * fast).sum(1)
    same = sum(int(frame_scores(E, k, r)[0].argmax() == frame_scores(E, k, f)[0].argmax()) for r, f in zip(ref, fast))
    print(f"{len(texts)} texts | max abs difference {np.abs(ref - fast).max():.2e} | min cosine {cos.min():.8f} | "
          f"same best frame for {same}/{len(texts)} texts")


if __name__ == "__main__":
    main()
