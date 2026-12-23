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

## Checkpoint 2: small objects and interactions

### What changed in the setup
V3 and V4 were added, plus queries Q06 to Q13. All 13 queries are in `queries_all.json` and are searched across all four videos together.
The Checkpoint 1 code is tagged `stage1-baseline`, and `--mode baseline` reproduces it exactly
(I checked: the saved baseline answers and the new baseline-mode answers are identical, `diff` prints nothing).
I ran the frozen baseline on the new queries before changing any code; results are in `results/baseline_*`.

### The miss
Q08 ("silver drink dispensers on a table near the gym bleachers") was wrong in the baseline.
Its top 5 were all V4 hallway frames (scores 0.2505 to 0.2621). The first V3 gym frame was at rank 20
(V3 @ 46.5 s, score 0.2403), even though the dispensers sit on the white table in V3 for the whole clip.
I found them myself in the original footage: two tall black-and-silver containers with stacks of cups,
on a folding table at the left-middle of the V3 frame, about a tenth of the frame height or less.

### My explanation before the experiment
I thought the dispensers were simply too small. CLIP shrinks the central square of the frame to 224 px,
which would leave them about 20 px tall, so the frame vector would mostly say "table with food and drinks",
which the V4 hallway matches better.

### My prediction before the experiment
Multi-crop (a padded whole frame plus a 3x2 grid of overlapping tiles; a frame's score is its best crop)
magnifies small objects by about 1.35x. I predicted the best V3 frame would gain about 0.01 to 0.02 and move
from rank 20 to rank 10 or better, with top 3 uncertain because V4 frames also gain from the tiles.

### The change
Each sampled frame now produces 7 vectors: the whole frame padded to a square (nothing is cropped away),
plus six overlapping tiles, each padded to a square. The frame score is its best crop.
The two graded commands and their output format are unchanged. Extra commands for evidence only:
`rank` (top-k frames per query), `compare` (before/after pictures) and `eval` (hit@k and MRR against my own labels).

### Results
| | Baseline | Multi-crop |
|---|---|---|
| Q08: rank of first V3 frame | 20 | 1 |
| Q08: best V3 score | 0.2403 | 0.2851 |
| hit@1 (13 labelled queries) | 0.923 | 1.000 |
| hit@3 | 0.923 | 1.000 |
| MRR (a miss outside the top 5 counts as 0) | 0.923 | 1.000 |

Before/after pictures: `results/compare/Q08.jpg` (top row baseline, bottom row multi-crop).
The winning crop for Q08 was crop 4, the bottom-left tile, which contains the table.
My prediction had the right direction but was too small: the rank went from 20 to 1, not to 10.

### What the ablation showed (after the experiment)
Using only the padded whole frame (`--agg full`, no tiles) already fixes Q08 (rank 1, score 0.2557).
So my explanation was wrong: the size of the dispensers was not what mattered. The likely cause is that
the red bleachers named in the query run along the left edge of the frame, and the Checkpoint 1
centre crop (the middle 56% of the width) cut most of them off. That fits the result, but I did not
isolate it any further.
The padded whole frame alone is not enough. I checked 6 of its 13 answers by eye: Q05, Q07, Q08 and Q09
are right, but Q06, Q11 and Q13 are wrong (Q11 even moves to the wrong video). Those are detail queries
(a camouflage backpack, green shoes and a high bun, someone getting up from a chair).
The padded whole frame squeezes 1920 px into 224 px (scale 0.117, against 0.207 for the Checkpoint 1
centre crop and about 0.28 for a tile), so lost detail is a likely reason. I did not test that directly,
and Q07 (the small hydrant) stayed right, so it does not hold for every small object.

| | Checkpoint 1 centre crop | Padded whole frame only | Padded + tiles (default) |
|---|---|---|---|
| Q08 | wrong (rank 20) | right | right |
| Q06, Q11, Q13 | right | wrong | right |
| Vectors per frame | 1 | 1 | 7 |

Summary: padding fixes lost context, tiles fix lost detail, and the default keeps both.

### Regressions on earlier queries
None found. For the other 12 queries the top-1 frame was correct both before and after, checked by eye
against the original footage. All twelve answers moved to a different second, but stayed in the same video
and stayed correct.

### Cost
| | Baseline | Multi-crop |
|---|---|---|
| Vectors | 480 | 3,360 |
| Index size | 1,000,525 bytes | 6,898,766 bytes (6.9x) |
| Indexing time (CPU) | 38.49 s | 200.33 s (5.2x) |
| Peak memory | 1,326.6 MB | 1,180.5 MB (no measurable increase) |
| Warm search latency | 25.0 ms/query | 21.9 ms/query (search is one matrix multiply; the difference is noise) |

### Test
`tests/test_crops.py` covers the failure I investigated, content lost by the centre crop. It checks that an object
near the left edge is outside the Checkpoint 1 centre crop but inside some tile, that the tiles cover every
pixel, that a tile magnifies more than 2x compared with the whole-frame crop, and that padding keeps the full width.
Run it with `python -m pytest -q tests` (4 tests pass). It tests the crop geometry, not CLIP's scores.

### Limits and honesty notes
- Raw scores are not comparable between the two pipelines. A max over 7 crops raises almost every score
  (for example Q06's unchanged frame went from 0.2582 to 0.3056), so I compare ranks, not scores.
- Only Q08 is an informative label. For the other 12 queries I checked by eye that the returned frame was
  correct in both pipelines, so their labels (a 2 s window around each frame) only show "no regression", not accuracy.
- The top 3 Q08 frames are near-identical gym frames (0.285, 0.285, 0.284), so the exact second is not meaningful.
- I checked 6 of the 13 answers of the padded-frame-only arm, not all of them.
- A finer grid (4x3) for tiny objects was not tried.
- `--agg full` on the multi-crop index is only a quick ablation. I did not build a separate one-vector-per-frame
  padded index.