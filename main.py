import argparse, json, sys, time
from pathlib import Path

import cv2
import numpy as np
import open_clip
import torch
from PIL import Image

DEFAULT_MODEL, DEFAULT_PRETRAINED = "ViT-B-16-quickgelu", "openai"
VIDEO_EXT = {".mp4", ".mov", ".mkv", ".avi"}
FONT = cv2.FONT_HERSHEY_SIMPLEX


def pick_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_model(name, pretrained, device):
    model, _, preprocess = open_clip.create_model_and_transforms(
        name, pretrained=pretrained, device=device)
    model.eval()
    return model, preprocess, open_clip.get_tokenizer(name)


def find_videos(folder):
    vids = {p.stem: p for p in sorted(Path(folder).iterdir())
            if p.suffix.lower() in VIDEO_EXT}
    return vids  # video id = file name without extension


def sample_frames(path, every_s):
    """Yield (time_in_seconds, RGB frame) about every `every_s` seconds."""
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


@torch.no_grad()
def embed_tensors(model, device, tensors, bs=32):
    out = []
    for k in range(0, len(tensors), bs):
        x = torch.stack(tensors[k:k + bs]).to(device)
        e = model.encode_image(x)
        e = e / e.norm(dim=-1, keepdim=True)  # normalise: dot product = cosine
        out.append(e.float().cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def embed_text(model, tok, device, texts):
    e = model.encode_text(tok(texts).to(device))
    e = e / e.norm(dim=-1, keepdim=True)
    return e.float().cpu().numpy()


def cmd_index(a):
    t0 = time.perf_counter()
    device = pick_device()
    model, preprocess, _ = load_model(a.model, a.pretrained, device)
    vids = find_videos(a.videos)
    if not vids:
        sys.exit(f"No videos found in {a.videos}")
    feats, frames_meta = [], []
    for vid, path in vids.items():
        tensors, times = [], []
        for t, rgb in sample_frames(path, a.every):
            tensors.append(preprocess(Image.fromarray(rgb)))
            times.append(t)
        if not tensors:
            print(f"warning: no frames read from {path}")
            continue
        feats.append(embed_tensors(model, device, tensors))
        frames_meta += [{"video_id": vid, "time_s": round(t, 3)} for t in times]
        print(f"{vid}: {len(times)} frames")
    E = np.concatenate(feats).astype("float32")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "embeddings.npy", E)
    (out / "meta.json").write_text(json.dumps({
        "model": a.model, "pretrained": a.pretrained,
        "every_s": a.every, "frames": frames_meta}))
    stats = {
        "model": a.model, "weights": a.pretrained, "device": device,
        "torch": torch.__version__, "frames_processed": len(frames_meta),
        "index_size_bytes": sum(f.stat().st_size for f in out.glob("*") if f.is_file()),
        "indexing_seconds": round(time.perf_counter() - t0, 2)}
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


def cmd_search(a):
    idx = Path(a.index)
    meta = json.loads((idx / "meta.json").read_text())
    E = np.load(idx / "embeddings.npy")
    device = pick_device()
    model, _, tok = load_model(meta["model"], meta["pretrained"], device)
    queries = json.loads(Path(a.queries).read_text())
    embed_text(model, tok, device, ["warm up"])  # warm-up so latency is "warm"
    answers, lat = [], []
    for q in queries:
        t0 = time.perf_counter()
        t = embed_text(model, tok, device, [q["text"]])[0]
        sims = E @ t                      # cosine similarity with every frame
        j = int(sims.argmax())            # single strongest frame
        lat.append((time.perf_counter() - t0) * 1000)
        fr = meta["frames"][j]
        answers.append({"id": q["id"], "status": "FOUND",
                        "video_id": fr["video_id"],
                        "time_s": fr["time_s"], "score": round(float(sims[j]), 4)})
    Path(a.out).write_text(json.dumps(answers, indent=2))
    try:
        (idx / "search_stats.json").write_text(json.dumps({
            "queries": len(queries), "device": device,
            "warm_latency_ms_mean": round(float(np.mean(lat)), 2),
            "warm_latency_ms_max": round(float(np.max(lat)), 2)}, indent=2))
    except OSError:
        pass
    print(f"wrote {a.out}; mean warm latency {np.mean(lat):.1f} ms/query")


def cmd_sheet(a):
    answers = json.loads(Path(a.answers).read_text())
    texts = {q["id"]: q["text"] for q in json.loads(Path(a.queries).read_text())}
    vids = find_videos(a.videos)
    tiles = []
    for ans in answers:
        if ans.get("video_id") not in vids:
            continue
        cap = cv2.VideoCapture(str(vids[ans["video_id"]]))
        cap.set(cv2.CAP_PROP_POS_MSEC, ans["time_s"] * 1000)
        ok, f = cap.read()
        cap.release()
        f = cv2.resize(f, (480, 270)) if ok else np.zeros((270, 480, 3), np.uint8)
        bar = np.zeros((44, 480, 3), np.uint8)
        cv2.putText(bar, f'{ans["id"]}  {ans["video_id"]} @ {ans["time_s"]:.1f}s  score {ans["score"]:.3f}',
                    (6, 18), FONT, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(bar, texts.get(ans["id"], "")[:75], (6, 36), FONT, 0.4,
                    (200, 200, 200), 1, cv2.LINE_AA)
        tiles.append(np.vstack([bar, f]))
    cols = 2
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[r:r + cols]) for r in range(0, len(tiles), cols)]
    cv2.imwrite(a.out, np.vstack(rows))
    print("wrote", a.out)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("index")
    i.add_argument("--videos", required=True)
    i.add_argument("--out", required=True)
    i.add_argument("--every", type=float, default=0.5, help="seconds between sampled frames")
    i.add_argument("--model", default=DEFAULT_MODEL)
    i.add_argument("--pretrained", default=DEFAULT_PRETRAINED)
    i.set_defaults(fn=cmd_index)
    s = sub.add_parser("search")
    s.add_argument("--index", required=True)
    s.add_argument("--queries", required=True)
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_search)
    c = sub.add_parser("sheet")
    c.add_argument("--videos", required=True)
    c.add_argument("--answers", required=True)
    c.add_argument("--queries", required=True)
    c.add_argument("--out", default="contact_sheet.jpg")
    c.set_defaults(fn=cmd_sheet)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()