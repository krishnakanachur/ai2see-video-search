import argparse
import json
import resource
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import open_clip
import torch
from PIL import Image

from crops import crop_boxes, letterbox_square
from reject import REJECT_GAP, clauses, part_gap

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
    idx, meta, E, k = load_index(a.index)
    vids = np.array([f["video_id"] for f in meta["frames"]])
    device = pick_device()
    model, _, tok = load_model(meta["model"], meta["pretrained"], device)
    queries = json.loads(Path(a.queries).read_text())
    embed_text(model, tok, device, ["warm up"])  # warm-up so latency is "warm"
    answers, lat = [], []
    for q in queries:
        t0 = time.perf_counter()
        t = embed_text(model, tok, device, [q["text"]])[0]
        fs, _ = frame_scores(E, k, t, a.agg)
        j = int(fs.argmax())  # single strongest frame
        rejected = False
        if a.reject == "on":
            parts = clauses(q["text"])
            if parts:  # every part of the query must be best matched inside the video that won
                cs = embed_text(model, tok, device, ["a photo of " + c for c in parts])
                gap, _ = part_gap([frame_scores(E, k, c, a.agg)[0] for c in cs], vids, vids[j])
                rejected = gap > a.reject_gap
        lat.append((time.perf_counter() - t0) * 1000)
        fr = meta["frames"][j]
        if rejected:
            answers.append({"id": q["id"], "status": "NOT_FOUND"})
        else:
            answers.append({"id": q["id"], "status": "FOUND", "video_id": fr["video_id"],
                            "time_s": fr["time_s"], "score": round(float(fs[j]), 4)})
    Path(a.out).write_text(json.dumps(answers, indent=2))
    try:
        (idx / "search_stats.json").write_text(json.dumps({
            "queries": len(queries), "device": device, "reject": a.reject,
            "not_found": sum(x["status"] == "NOT_FOUND" for x in answers),
            "warm_latency_ms_mean": round(float(np.mean(lat)), 2),
            "warm_latency_ms_max": round(float(np.max(lat)), 2),
            "peak_rss_mb": peak_rss_mb()}, indent=2))
    except OSError:
        pass
    print(f"wrote {a.out}; {sum(x['status'] == 'NOT_FOUND' for x in answers)} NOT_FOUND; "
          f"mean warm latency {np.mean(lat):.1f} ms/query")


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