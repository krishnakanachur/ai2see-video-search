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

## Numbers (frozen Checkpoint 1 baseline, `results/baseline_stats.json` and `results/baseline_search_stats.json`)
The two-video numbers from the first submission were not saved, so these come from re-running the frozen baseline on all four videos.
| Item | Value |
|---|---|
| Model / weights | ViT-B-16-quickgelu / openai |
| Device | cpu (MacBook Air) |
| Frames processed | 480 (4 videos x 120) |
| Index size | 1,000,451 bytes |
| Indexing time | 39.0 s |
| Warm query latency | 22.53 ms per query, mean over 13 queries |

## Contact sheet
`contact_sheet.jpg` shows the best frame for each query, with the query ID,
video, timestamp and score. By eye, Q01 to Q04 show what was asked for.

## Q05: the order query
Query: "a pedestrian walking left across the foreground after the bus and bicycle are gone."
Correction: the first version of this README said Q05 returned V2 at 34.0 s with a score of 0.208 (the bicycle frame). That was the result of my very first run, before I switched to the `ViT-B-16-quickgelu` model (see AGENT_LOG.md). I never updated the text, so it did not match the submitted `answers.json`, which has Q05 at V2 56.0 s, score 0.2369, a pedestrian walking, inside my labelled window.
Why it is still a weak spot: CLIP compares one frame with one sentence. It cannot read "after" or "are gone". When I removed the "after ... are gone" part, the answer moved only one second, so the order wording had almost no effect on the result. Checkpoint 4 adds an order-aware step for this kind of query.

## Limits
- Whole-frame matching only, so small objects can be missed.
- No notion of time or order between frames (Checkpoint 1 only; see Checkpoint 4).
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

  ## Checkpoint 3: when should search return nothing?

### What changed
`main.py search` now returns `{"id": "...", "status": "NOT_FOUND"}` when a query has no matching evidence. Genuine matches keep the original FOUND format. The rule is in `reject.py` and is on by default (`--reject off` disables it, `--reject_gap` changes the threshold). The previous system's answers are saved unchanged in `results/s3_before_answers.json`.

### Why a score threshold does not work
CLIP always returns a nearest frame. I checked three plain signals on the labelled queries: best score, best score minus the average frame score, and a z-score. All three overlap completely between genuine and absent queries (`results/s3_diag.json`). For example, the wrong answer to absent Q15 scored 0.278, higher than genuine Q05 at 0.2369. The z-score even points the wrong way, because it measures how well the whole scene fits, and an absent query that names a real scene fits well.

### The rejection rule (clause consistency)
A plausible-but-wrong query usually has each part present somewhere, but never together. For example "cyclist" exists in V2 and "gym floor" exists in V3. The rule:
1. Cut the query into clauses (object and place phrases) with `clauses()` in `reject.py`.
2. Score each clause on its own against every frame, using the same index.
3. For each clause, gap = (best score of that clause in any video) minus (best score of that clause inside the video the whole query picked).
4. Reject if the largest gap is above `REJECT_GAP = 0.044`.

Only relative scores within the same query are compared, so the meaning of the raw CLIP scale never matters.

### How it was selected (and what failed first)
Labels (`results/s3_labels.json`) were made by looking at the frames: Q01-Q13 present, Q15 and Q17 present, Q14, Q16, Q18, Q19, Q20 absent. Q15 is present (a small white sign on a black stand at the bottom-left of V1), but the old system answered with a V4 frame. That is a retrieval failure, not a rejection case, and it is not counted as a genuine match lost.

The calibration split was fixed before looking at any scores. I changed the split rule once, before seeing scores, because the first odd/even split put only one absent query in calibration.
- Calibration: present Q01, Q03, Q05, Q07, Q09, Q11, Q13 and absent Q14, Q18, Q20.
- Held-out: present Q02, Q04, Q06, Q08, Q10, Q12, Q15, Q17 and absent Q16, Q19.

Attempt 1, colour-swap check: failed on calibration. Absent Q18 scored +0.0242 and genuine Q07 +0.0238, a gap of 0.0004, which is noise. Not shipped.

Attempt 2, clause gap with threshold 0.037 chosen on calibration only: failed on held-out data. It rejected two genuine queries (Q04 at 0.0476, Q08 at 0.0376) and caught neither held-out absent query (Q16 0.0301, Q19 0.0170). Part of the cause was my clause splitter producing junk clauses ("a pink", "the", "light blue"). I fixed the splitter in a general way (drop clauses made only of articles, colour or size words) and added a test. I did not retune on the held-out result for that purpose. Instead I declared a refit rule first: maximise (absent caught minus 2 x genuine lost) over the 19 labelled queries. The result was any threshold between 0.0376 and 0.0510, and I took the midpoint, 0.044. This refit uses all 19 queries, so it is not an unbiased estimate.

### Fresh validation (not used for tuning)
The threshold and the labels were committed before the fresh queries were scored (commit 3b9067e). The 8 fresh queries (`queries_fresh.json`, labels in `results/s3_fresh_labels.json`) were drafted by Claude from frames I showed it, and checked against the footage: 4 genuine and 4 absent (object from one video placed in another).

Result with the frozen rule (`results/s3_parts_fresh.json`):
- Genuine: F1 0.0438, F3 0, F5 0, F7 0.0366. 0 of 4 rejected.
- Absent: F2 0.1105 (caught), F8 0.0447 (caught), F4 0 (missed), F6 0.0288 (missed). 2 of 4 caught.

The ship rule, declared in advance, was at most 1 genuine lost and at least 1 absent caught. It passed, so the rule stays on.

### Before vs after, all 20 queries
- Before (old system): all 20 returned FOUND. 14 of 15 present queries were right (Q15 wrong). 5 of 5 absent queries were false matches (Q14, Q16, Q18, Q19, Q20).
- After (rule on, threshold 0.044): Q14 and Q20 are NOT_FOUND. The other 18 answers are unchanged.
- False matches rejected: 2 of 5 (Q14, Q20).
- Genuine matches lost: 0 of 14.
- Still false matches: Q16 (yellow school bus), Q18 (yellow helmet), Q19 (sunglasses exchange).

### Limits, stated plainly
- It catches 4 of the 9 absent queries I have, counting fresh ones. It misses Q16, Q18, Q19, F4 and F6.
- Why: when each part of the query exists in the winning video (a hallway, a table, a bike somewhere else in the same scene type), no clause disagrees, so there is nothing to reject on. The rule does not check whether a small detail like colour or an accessory really appears.
- The fresh set is small (8). Two of them (F1 at 0.0438 and F8 at 0.0447) sit within 0.001 of the threshold, so a different threshold would flip them. Do not read this as an accuracy number.
- Q15 is a retrieval failure that this checkpoint does not fix.
- I did not reject everything. The rule leaves all 14 correct answers in place.

### Cost
With the rule on, mean warm latency is 70.3 ms/query. With `--reject off` it is 23.5 ms/query, and the answers are byte-identical to the Stage 2 results (`results/s3_after_reject_off.json` vs `results/s3_before_answers.json`). The extra ~47 ms is the clause scoring: each clause is embedded and scored against all frames. The index is unchanged, so index size and indexing time are the same as Stage 2.

### Reproduce
    python main.py search --index index_multicrop --queries queries_all.json --out results/s3_after_answers.json
Expected: `2 NOT_FOUND` (Q14, Q20). Add `--reject off` for the previous behaviour.

## Checkpoint 4: order-aware search and one measured speed-up

Full numbers, trade-offs and two failure analyses are in `REPORT.md`. All 24 public queries are in `queries_all.json` and `answers.json`.

### What changed
- `temporal.py`: a query like "After X, show Y" or "Show Y, before X" is split into the event whose time is wanted (target) and an anchor event. For each video, a frame's fused score is its target score plus the best anchor score strictly earlier ("after") or strictly later ("before"). The answer is the target frame, so the returned time is the requested event. There are no thresholds. Only "before" and "after" are handled; "then", "while", "until" fall back to the old whole-query search. `--temporal off` turns it off.
- The bottleneck I picked is repeated search, and within it the text encoding (68.3 of 69.0 ms per query in the baseline). The old path ran the text encoder twice per query, each padded to 77 tokens. `embed_text_fast` puts all of a query's texts in one call and cuts the padding at the longest real text. CLIP's text tower is causal and reads the end-of-text token, so this gives the same vectors (max difference 2.4e-7, same best frame for 104 of 104 texts, `verify_text_fast.py`). `--impl baseline` keeps the old path for the comparison.
- The two graded commands and their defaults are unchanged. New options (all with defaults): `--temporal`, `--impl`, `--passes`, `--stats`, `--evidence`. New command `check` compares answers with labelled windows.

### Results
| | Baseline impl | Final impl |
|---|---|---|
| Warm median / p95 (72 timed queries) | 66.1 / 98.3 ms | 27.7 / 41.9 ms |
| Answers | byte-identical (`cmp`) | |
| Q21-Q24 inside labelled window | 2/4 with order logic, 1/4 with `--temporal off` | |

Q21 and Q23 are right. Q22 is 2 s early (the bus is just entering the frame). Q24 is wrong. Q01-Q20 are unchanged, except Q05 (51.5 s to 57.5 s, both inside its labelled windows). The Q23 label was wrong at first (I put it at 56-58.5 s) and was corrected after looking at finer frames, which also supports the answer: I treat that as weaker evidence than a label made beforehand.

### Reproduce
    python -m pytest -q tests
    python main.py index --videos videos --out index_multicrop
    python main.py search --index index_multicrop --queries queries_all.json --out answers.json
    python main.py search --index index_multicrop --queries queries_all.json --out results/s4_answers_baseline.json --impl baseline --passes 3 --stats results/s4_stats_baseline.json
    python main.py search --index index_multicrop --queries queries_all.json --out results/s4_answers_final.json --impl fast --passes 3 --stats results/s4_stats_final.json
    cmp results/s4_answers_baseline.json results/s4_answers_final.json
(The README graded commands use `--out index`; the extra runs above use `index_multicrop`, built by the second line.)
