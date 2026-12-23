import time

_T0 = time.perf_counter()  # process start: cold start is measured from here (before torch is imported)

import argparse
import json
import resource
import sys
from pathlib import Path

import cv2
import numpy as np
import open_clip
import torch
from PIL import Image

from crops import crop_boxes, letterbox_square
from reject import REJECT_GAP, clauses, part_gap
from temporal import best_ordered, parse_temporal
from timing import latency_summary

DEFAULT_MODEL, DEFAULT_PRETRAINED = "ViT-B-16-quickgelu", "openai"
# Checkpoint 2 pipeline. "baseline" = Checkpoint 1 behaviour (one centre-cropped vector per frame).
# If the evaluation shows multicrop does not help, change this back to "baseline".
DEFAULT_MODE, DEFAULT_GRID, DEFAULT_OVERLAP = "multicrop", "3x2", 0.25
VIDEO_EXT = {".mp4", ".mov", ".mkv", ".avi"}
FONT = cv2.FONT_HERSHEY_SIMPLEX


def pick_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def peak_rss_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(r / (1024 * 1024 if sys.platform == "darwin" else 1024), 1)


def load_model(name, pretrained, device):
    model, _, preprocess = open_clip.create_model_and_transforms(
        name, pretrained=pretrained, device=device)
    model.eval()
    return model, preprocess, open_clip.get_tokenizer(name)


def find_videos(folder):
    # video id = file name without extension (files are named by video ID)
    return {p.stem: p for p in sorted(Path(folder).iterdir())
            if p.suffix.lower() in VIDEO_EXT}


def parse_grid(s):
    cols, rows = s.lower().split("x")
    return int(cols), int(rows)


def sample_frames(path, every_s):
    """Yield (time in seconds from the start of the clip, RGB frame) about every `every_s` s."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, round(fps * every_s))
    i = 0
    while True:
        if not cap.grab():
            break
        if i % step == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            yield i / fps, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # CLIP wants RGB
        i += 1
    cap.release()


def make_crops(rgb, mode, cols, rows, overlap):
    """Crops that are embedded for one frame. Crop 0 is always the whole frame."""
    if mode == "baseline":
        return [rgb]  # Checkpoint 1: CLIP's own preprocessing centre-crops this to a square
    h, w = rgb.shape[:2]
    return [letterbox_square(rgb[y0:y1, x0:x1])  # pad to square: nothing is cropped away
            for (x0, y0, x1, y1) in crop_boxes(w, h, cols, rows, overlap)]


@torch.no_grad()
def embed_tensors(model, device, tensors, bs=32):
    out = []
    for k in range(0, len(tensors), bs):
        x = torch.stack(tensors[k:k + bs]).to(device)
        e = model.encode_image(x)
        e = e / e.norm(dim=-1, keepdim=True)  # normalise: dot product = cosine similarity
        out.append(e.float().cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def embed_text(model, tok, device, texts):
    e = model.encode_text(tok(texts).to(device))
    e = e / e.norm(dim=-1, keepdim=True)
    return e.float().cpu().numpy()


@torch.no_grad()
def embed_text_fast(model, tok, device, texts):
    """Same vectors as embed_text, less work (Checkpoint 4). The tokenizer pads every text to 77 tokens. CLIP's text
    tower is causal (a token only sees the tokens before it) and the sentence vector is read at the end-of-text token,
    so the padding after it never changes the result. Here the padding is cut off at the longest real text."""
    tokens = tok(texts).to(device)
    needed = ("token_embedding", "positional_embedding", "transformer", "attn_mask", "ln_final", "text_projection")
    if not all(hasattr(model, n) for n in needed) or getattr(model, "text_pool_type", "argmax") != "argmax":
        return embed_text(model, tok, device, texts)  # another architecture: use the library's own encoder
    eot = tokens.argmax(dim=-1)  # the end-of-text token has the largest id, so argmax finds it
    n = int(eot.max()) + 1
    tokens = tokens[:, :n]
    cast = model.transformer.get_cast_dtype()
    x = model.token_embedding(tokens).to(cast) + model.positional_embedding[:n].to(cast)
    x = model.transformer(x, attn_mask=model.attn_mask[:n, :n])
    x = model.ln_final(x)
    x = x[torch.arange(x.shape[0], device=x.device), eot]
    proj = model.text_projection
    x = proj(x) if isinstance(proj, torch.nn.Linear) else x @ proj
    x = x / x.norm(dim=-1, keepdim=True)
    return x.float().cpu().numpy()


def encode_texts(model, tok, device, groups, impl):
    """groups: lists of texts. impl "baseline": one encoder call per group, padded to 77 tokens (Checkpoint 3
    behaviour). impl "fast": every text of the query in ONE call, padding cut off. Returns one array per group."""
    if impl == "baseline":
        return [embed_text(model, tok, device, g) if g else np.zeros((0, 1), "float32") for g in groups]
    flat = [t for g in groups for t in g]
    e = embed_text_fast(model, tok, device, flat) if flat else np.zeros((0, 1), "float32")
    out, i = [], 0
    for g in groups:
        out.append(e[i:i + len(g)])
        i += len(g)
    return out


def index_video(model, preprocess, device, path, every_s, mode, cols, rows, overlap):
    feats, times, pending = [], [], []

    def flush():
        if pending:
            feats.append(embed_tensors(model, device, pending))
            pending.clear()

    for t, rgb in sample_frames(path, every_s):
        for c in make_crops(rgb, mode, cols, rows, overlap):
            pending.append(preprocess(Image.fromarray(c)))
        times.append(t)
        if len(pending) >= 64:  # only flush between frames, so rows stay frame-major
            flush()
    flush()
    return (np.concatenate(feats) if feats else np.zeros((0, 1), "float32")), times


def cmd_index(a):
    t0 = time.perf_counter()
    device = pick_device()
    model, preprocess, _ = load_model(a.model, a.pretrained, device)
    cols, rows = parse_grid(a.grid)
    vids = find_videos(a.videos)
    if not vids:
        sys.exit(f"No videos found in {a.videos}")
    feats, frames_meta = [], []
    for vid, path in vids.items():
        emb, times = index_video(model, preprocess, device, path, a.every, a.mode, cols, rows, a.overlap)
        if not times:
            print(f"warning: no frames read from {path}")
            continue
        feats.append(emb)
        frames_meta += [{"video_id": vid, "time_s": round(t, 3)} for t in times]
        print(f"{vid}: {len(times)} frames, {len(emb)} vectors")
    E = np.concatenate(feats).astype("float32")
    k = len(E) // len(frames_meta)  # crops per frame; rows are frame-major
    assert k * len(frames_meta) == len(E)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "embeddings.npy", E)
    (out / "meta.json").write_text(json.dumps({
        "model": a.model, "pretrained": a.pretrained, "every_s": a.every,
        "mode": a.mode, "grid": a.grid, "overlap": a.overlap,
        "crops_per_frame": k, "frames": frames_meta}))
    stats = {
        "model": a.model, "weights": a.pretrained, "device": device, "mode": a.mode,
        "torch": torch.__version__, "frames_processed": len(frames_meta),
        "crops_per_frame": k, "vectors": int(len(E)),
        "index_size_bytes": sum(f.stat().st_size for f in out.glob("*") if f.is_file()),
        "indexing_seconds": round(time.perf_counter() - t0, 2), "peak_rss_mb": peak_rss_mb()}
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


def load_index(path):
    idx = Path(path)
    meta = json.loads((idx / "meta.json").read_text())
    E = np.load(idx / "embeddings.npy")
    return idx, meta, E, int(meta.get("crops_per_frame", 1))  # old indexes have 1 vector per frame


def frame_scores(E, k, t, agg="max"):
    """Score every frame: best crop of that frame (agg=max) or the whole-frame crop only (agg=full)."""
    sims = (E @ t).reshape(-1, k)  # one row per frame, one column per crop
    if agg == "full":
        return sims[:, 0], np.zeros(len(sims), dtype=int)
    return sims.max(1), sims.argmax(1)


def ranked(fs, fc, frames, topk, min_gap):
    """Top-k frames; frames within `min_gap` s of a better one in the same video are skipped."""
    picked = []
    for j in np.argsort(-fs):
        fr = frames[j]
        if any(p["video_id"] == fr["video_id"] and abs(p["time_s"] - fr["time_s"]) < min_gap
               for p in picked):
            continue
        picked.append({"rank": len(picked) + 1, "video_id": fr["video_id"], "time_s": fr["time_s"],
                       "score": round(float(fs[j]), 4), "crop": int(fc[j])})
        if len(picked) == topk:
            break
    return picked


def cmd_search(a):
    t = time.perf_counter()
    idx, meta, E, k = load_index(a.index)
    index_load_s = time.perf_counter() - t
    frames = meta["frames"]
    vids = np.array([f["video_id"] for f in frames])
    times = np.array([f["time_s"] for f in frames])
    device = pick_device()
    t = time.perf_counter()
    model, _, tok = load_model(meta["model"], meta["pretrained"], device)
    model_load_s = time.perf_counter() - t
    queries = json.loads(Path(a.queries).read_text())
    embed_text(model, tok, device, ["warm up"])  # first call is slower (library start-up work)

    def run(q):
        """One query, timed end to end: text encoding, frame scoring, order logic, NOT_FOUND check."""
        t0 = time.perf_counter()
        text = q["text"]
        tq = parse_temporal(text) if a.temporal == "on" else None
        parts = clauses(text) if a.reject == "on" else []
        extra = ([tq.target, tq.anchor] if tq else []) + ["a photo of " + c for c in parts]
        e_main, e_extra = encode_texts(model, tok, device, [[text], extra], a.impl)
        t1 = time.perf_counter()
        fs, _ = frame_scores(E, k, e_main[0], a.agg)
        j, ev = int(fs.argmax()), {"id": q["id"]}  # single strongest frame
        if tq:
            tgt = frame_scores(E, k, e_extra[0], a.agg)[0]
            anc = frame_scores(E, k, e_extra[1], a.agg)[0]
            hit = best_ordered(tgt, anc, tq.relation, vids, times)
            ev["temporal"] = {"target": tq.target, "anchor": tq.anchor, "relation": tq.relation,
                              "whole_query_best": {"video_id": frames[j]["video_id"], "time_s": frames[j]["time_s"]}}
            if hit:
                j, ja, fused = hit
                ev["temporal"].update(anchor_time_s=frames[ja]["time_s"], fused_score=round(fused, 4))
        rejected = False
        if parts:  # every part of the query must be best matched inside the video that won
            cs = e_extra[2 if tq else 0:]
            gap, _ = part_gap([frame_scores(E, k, c, a.agg)[0] for c in cs], vids, vids[j])
            rejected = gap > a.reject_gap
            ev["clause_gap"] = round(float(gap), 4)
        ms, ms_text = (time.perf_counter() - t0) * 1000, (t1 - t0) * 1000
        fr = frames[j]
        if rejected:
            ans = {"id": q["id"], "status": "NOT_FOUND"}
        else:
            ans = {"id": q["id"], "status": "FOUND", "video_id": fr["video_id"],
                   "time_s": fr["time_s"], "score": round(float(fs[j]), 4)}
        ev["answer"] = ans
        return ans, ev, ms, ms_text

    # --passes N (N > 1): one untimed warm-up pass over the whole list, then N timed passes.
    # Default (--passes 1): a single pass, which is what the graded run does.
    total = 1 if a.passes <= 1 else a.passes + 1
    warm_ms, warm_text, per_pass, warmup_ms = [], [], [], []
    cold_start_s = first_query_ms = None
    for p in range(total):
        pass_ms, answers, evidence = [], [], []
        for q in queries:
            ans, ev, ms, ms_text = run(q)
            if cold_start_s is None:
                cold_start_s, first_query_ms = time.perf_counter() - _T0, ms
            answers.append(ans)
            evidence.append(ev)
            pass_ms.append(ms)
            if total == 1 or p > 0:
                warm_text.append(ms_text)
        if total > 1 and p == 0:
            warmup_ms = pass_ms
        else:
            warm_ms += pass_ms
            per_pass.append(round(float(np.mean(pass_ms)), 2))
    Path(a.out).write_text(json.dumps(answers, indent=2))
    if a.evidence:
        Path(a.evidence).write_text(json.dumps(evidence, indent=2))
    summ = latency_summary(warm_ms)
    not_found = sum(x["status"] == "NOT_FOUND" for x in answers)
    stats = {
        "impl": a.impl, "temporal": a.temporal, "reject": a.reject, "device": device, "torch": torch.__version__,
        "queries": len(queries), "timed_passes": len(per_pass), "timed_queries": summ["n"], "not_found": not_found,
        "index_frames": len(frames), "index_vectors": int(len(E)),
        "index_size_bytes": sum(f.stat().st_size for f in idx.glob("*") if f.is_file() and f.name != "search_stats.json"),
        "cold_start_s": round(cold_start_s, 2), "index_load_s": round(index_load_s, 3),
        "model_load_s": round(model_load_s, 2), "first_query_ms": round(first_query_ms, 1),
        "warmup_pass_ms_mean": round(float(np.mean(warmup_ms)), 2) if warmup_ms else None,
        "warm_ms": summ, "per_pass_mean_ms": per_pass,
        "mean_ms_text_encoding": round(float(np.mean(warm_text)), 2),
        "mean_ms_scoring_and_rules": round(summ["mean"] - float(np.mean(warm_text)), 2),
        "warm_latency_ms_mean": summ["mean"], "warm_latency_ms_max": summ["max"],
        "peak_rss_mb": peak_rss_mb(),
        "caching": "none: no answer or text-embedding cache, every query is re-encoded in every pass; the index and "
                   "model stay in memory for the whole run; the OS file cache holds the weights and index after the "
                   "first run, so cold start here is a fresh process, not a reboot"}
    try:
        Path(a.stats or idx / "search_stats.json").write_text(json.dumps(stats, indent=2))
    except OSError:
        pass
    print(f"wrote {a.out}; {not_found} NOT_FOUND; warm latency mean {summ['mean']:.1f} / median {summ['median']:.1f} / "
          f"p95 {summ['p95']:.1f} ms/query over {summ['n']} queries (impl {a.impl}, cold start {cold_start_s:.1f} s)")


def cmd_check(a):
    """Not part of the graded interface: is each answer inside my labelled window? Truth: {"Q22":[{"video_id":..}]}."""
    truth = json.loads(Path(a.truth).read_text())
    answers = {x["id"]: x for x in json.loads(Path(a.answers).read_text())}
    hits, rows = 0, []
    for qid, windows in truth.items():
        ans = answers.get(qid)
        if ans is None or ans.get("status") != "FOUND":
            rows.append((qid, "NOT_FOUND" if ans else "missing", ""))
            continue
        ok = any(ans["video_id"] == w["video_id"] and w["start"] - a.slack <= ans["time_s"] <= w["end"] + a.slack
                 for w in windows)
        hits += ok
        rows.append((qid, "hit" if ok else "MISS", f'{ans["video_id"]} @ {ans["time_s"]}s'))
    for r in rows:
        print(f"{r[0]:5} {r[1]:9} {r[2]}")
    print(f"{hits}/{len(rows)} inside the labelled window (slack {a.slack}s)")


def cmd_rank(a):
    """Not part of the graded interface: top-k evidence frames per query, for before/after comparison."""
    idx, meta, E, k = load_index(a.index)
    device = pick_device()
    model, _, tok = load_model(meta["model"], meta["pretrained"], device)
    queries = json.loads(Path(a.queries).read_text())
    out = []
    for q in queries:
        t = embed_text(model, tok, device, [q["text"]])[0]
        fs, fc = frame_scores(E, k, t, a.agg)
        out.append({"id": q["id"], "text": q["text"],
                    "ranked": ranked(fs, fc, meta["frames"], a.topk, a.min_gap)})
    Path(a.out).write_text(json.dumps(out, indent=2))
    print(f"wrote {a.out}")


def read_frame(vids, video_id, t, size):
    cap = cv2.VideoCapture(str(vids[video_id]))
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, f = cap.read()
    cap.release()
    return cv2.resize(f, size) if ok else np.zeros((size[1], size[0], 3), np.uint8)


def with_bar(img, line1, line2=""):
    bar = np.zeros((44, img.shape[1], 3), np.uint8)
    cv2.putText(bar, line1, (6, 18), FONT, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(bar, line2[:75], (6, 36), FONT, 0.4, (200, 200, 200), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def cmd_sheet(a):
    answers = json.loads(Path(a.answers).read_text())
    texts = {q["id"]: q["text"] for q in json.loads(Path(a.queries).read_text())}
    vids = find_videos(a.videos)
    tiles = []
    for ans in answers:
        if ans.get("video_id") not in vids:
            continue
        f = read_frame(vids, ans["video_id"], ans["time_s"], (480, 270))
        tiles.append(with_bar(
            f, f'{ans["id"]}  {ans["video_id"]} @ {ans["time_s"]:.1f}s  score {ans["score"]:.3f}',
            texts.get(ans["id"], "")))
    cols = 2
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[r:r + cols]) for r in range(0, len(tiles), cols)]
    cv2.imwrite(a.out, np.vstack(rows))
    print("wrote", a.out)


def cmd_compare(a):
    """One picture per query: top-k frames before (top row) and after (bottom row)."""
    before = {r["id"]: r for r in json.loads(Path(a.before).read_text())}
    after = {r["id"]: r for r in json.loads(Path(a.after).read_text())}
    vids = find_videos(a.videos)
    outdir = Path(a.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    size = (320, 180)

    def row(label, item):
        tiles = [with_bar(read_frame(vids, r["video_id"], r["time_s"], size),
                          f'{label} #{r["rank"]}  {r["video_id"]} @ {r["time_s"]:.1f}s',
                          f'score {r["score"]:.3f}')
                 for r in item["ranked"][:a.topk]]
        while len(tiles) < a.topk:
            tiles.append(np.zeros_like(tiles[0]))
        return np.hstack(tiles)

    for qid in before:
        if qid not in after:
            continue
        title = np.zeros((30, size[0] * a.topk, 3), np.uint8)
        cv2.putText(title, f'{qid}: {before[qid]["text"]}'[:105], (6, 20), FONT, 0.5,
                    (0, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(str(outdir / f"{qid}.jpg"),
                    np.vstack([title, row("BEFORE", before[qid]), row("AFTER", after[qid])]))
    print("wrote comparison pictures to", outdir)


def cmd_eval(a):
    """Compare a ranked-evidence file with MY labels: {"Q06":[{"video_id":"V3","start":10,"end":14}]}."""
    truth = json.loads(Path(a.truth).read_text())
    results, table = [], []
    for item in json.loads(Path(a.ranks).read_text()):
        w = truth.get(item["id"])
        if not w:
            continue
        pos = next((r["rank"] for r in item["ranked"] if any(
            r["video_id"] == x["video_id"] and x["start"] - a.slack <= r["time_s"] <= x["end"] + a.slack
            for x in w)), None)
        results.append(pos)
        table.append((item["id"], pos))
    n = max(1, len(results))
    summary = {"labelled_queries": len(results),
               "hit@1": round(sum(p == 1 for p in results) / n, 3),
               "hit@3": round(sum(p is not None and p <= 3 for p in results) / n, 3),
               "mrr": round(sum(1 / p for p in results if p) / n, 3), "per_query_rank": dict(table)}
    print(json.dumps(summary, indent=2))
    if a.out:
        Path(a.out).write_text(json.dumps(summary, indent=2))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    i = sub.add_parser("index")
    i.add_argument("--videos", required=True)
    i.add_argument("--out", required=True)
    i.add_argument("--every", type=float, default=0.5, help="seconds between sampled frames")
    i.add_argument("--model", default=DEFAULT_MODEL)
    i.add_argument("--pretrained", default=DEFAULT_PRETRAINED)
    i.add_argument("--mode", choices=["baseline", "multicrop"], default=DEFAULT_MODE)
    i.add_argument("--grid", default=DEFAULT_GRID, help="tile grid as COLSxROWS")
    i.add_argument("--overlap", type=float, default=DEFAULT_OVERLAP)
    i.set_defaults(fn=cmd_index)

    s = sub.add_parser("search")
    s.add_argument("--index", required=True)
    s.add_argument("--queries", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--agg", choices=["max", "full"], default="max")
    s.add_argument("--reject", choices=["on", "off"], default="on", help="NOT_FOUND rule (Checkpoint 3)")
    s.add_argument("--reject_gap", type=float, default=REJECT_GAP)
    s.add_argument("--temporal", choices=["on", "off"], default="on", help="before/after queries (Checkpoint 4)")
    s.add_argument("--impl", choices=["fast", "baseline"], default="fast",
                   help="text encoding: fast (Checkpoint 4) or baseline (Checkpoint 3 path, kept for the comparison)")
    s.add_argument("--passes", type=int, default=1, help="N>1: one untimed warm-up pass, then N timed passes")
    s.add_argument("--stats", help="where to write the timing json (default: <index>/search_stats.json)")
    s.add_argument("--evidence", help="optional: per-query evidence (order logic, clause gap) as json")
    s.set_defaults(fn=cmd_search)

    r = sub.add_parser("rank")
    r.add_argument("--index", required=True)
    r.add_argument("--queries", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--topk", type=int, default=5)
    r.add_argument("--min_gap", type=float, default=2.0, help="seconds between listed frames")
    r.add_argument("--agg", choices=["max", "full"], default="max")
    r.set_defaults(fn=cmd_rank)

    c = sub.add_parser("sheet")
    c.add_argument("--videos", required=True)
    c.add_argument("--answers", required=True)
    c.add_argument("--queries", required=True)
    c.add_argument("--out", default="contact_sheet.jpg")
    c.set_defaults(fn=cmd_sheet)

    m = sub.add_parser("compare")
    m.add_argument("--videos", required=True)
    m.add_argument("--before", required=True)
    m.add_argument("--after", required=True)
    m.add_argument("--outdir", required=True)
    m.add_argument("--topk", type=int, default=3)
    m.set_defaults(fn=cmd_compare)

    k = sub.add_parser("check")
    k.add_argument("--answers", required=True)
    k.add_argument("--truth", required=True)
    k.add_argument("--slack", type=float, default=0.5)
    k.set_defaults(fn=cmd_check)

    e = sub.add_parser("eval")
    e.add_argument("--truth", required=True)
    e.add_argument("--ranks", required=True)
    e.add_argument("--slack", type=float, default=0.5)
    e.add_argument("--out")
    e.set_defaults(fn=cmd_eval)

    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()