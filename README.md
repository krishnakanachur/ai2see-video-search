# AI2SEE Checkpoint 1: find the moment

Type a sentence, get back the video and the second where it shows up best.
Built for two short silent clips (V1, V2) using a CLIP baseline.

## Run it
    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    # put V1.mp4 and V2.mp4 in ./videos (kept out of the repo)
    python main.py index --videos videos --out index
    python main.py search --index index --queries queries.json --out answers.json
    python main.py sheet --videos videos --answers answers.json --queries queries.json --out contact_sheet.jpg

The `sheet` command is my extra, for the contact sheet. `answers.json` and
`contact_sheet.jpg` in this repo are from my own run.

## How it works
- Model: OpenAI CLIP ViT-B/16 through open_clip (`ViT-B-16-quickgelu`, weights `openai`).
  I chose it because it needs no training, is small enough for a laptop CPU, and
  has smaller image patches than ViT-B/32, which helps with fine detail.
- Sampling: one frame every 0.5 s (about 120 frames per one-minute clip).
  The things being asked about (a bus, a cyclist, a pedestrian) stay in view for
  more than a second, so 0.5 s should not skip them, and the timestamp is off by
  at most about 0.25 s. Timestamps are frame number / fps, so they are relative
  to the start of the supplied MP4.
- Index: every sampled frame becomes a normalised CLIP vector, saved in
  `index/embeddings.npy`. `index/meta.json` stores the video ID and time of each
  row. `search` only loads these files, so it never reads the videos again.
- Search: encode the query text, compare with every frame (dot product of
  normalised vectors = cosine similarity), return the single best frame.
- Score: cosine similarity between the query and the frame, from -1 to 1.
  CLIP scores are small (mine are about 0.2-0.3), so only compare them against
  each other, not against a fixed idea of what is a good match.

## Numbers (from index/stats.json and index/search_stats.json)
| Item | Value |
|---|---|
| Model / weights | ViT-B-16-quickgelu / openai |
| Device | cpu (MacBook Air) |
| Frames processed | [240] |
| Index size | [~500 KB] |
| Indexing time | [X s] |
| Warm query latency | [X ms per query, mean] |

## Contact sheet
`contact_sheet.jpg` shows the best frame for each query, with the query ID,
video, timestamp and score. By eye, Q01 to Q04 show what was asked for.

## One weak result: Q05
Query: "a pedestrian walking left across the foreground after the bus and bicycle are gone."
CLIP returned V2 at 34.0 s, the same frame as Q03, where the cyclist is still
clearly visible. The score was the lowest of the five (0.208).

My explanation: CLIP compares one frame with one sentence. It cannot understand
"after" or "are gone", and since the sentence mentions a bus and a bicycle, it
ranks the frame that contains the bicycle highest.

How I tested it: I searched again with only "A pedestrian walking left across
the foreground." Result: [video, time, score]. [If it moved to a later moment
without the bicycle, the explanation is supported. If it stayed on the same
frame, the explanation is not enough and the problem is the pedestrian being
small or hard to see.]

## Limits
- Whole-frame matching only, so small objects can be missed.
- No notion of time or order between frames.
- It always returns an answer, even if nothing matches.

## Credits
CLIP (Radford et al., 2021) and the open_clip library; OpenCV; NumPy; PyTorch.
Video clips from MEVA (Kitware / IARPA, CC BY 4.0), see CREDIT.txt. The code
was written with Claude as a coding assistant, and I checked it by running it
and comparing results with the footage.