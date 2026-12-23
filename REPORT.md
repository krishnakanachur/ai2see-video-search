# Checkpoint 4 report

Device: MacBook Air, CPU only (so no GPU synchronisation was needed). Model: CLIP ViT-B-16-quickgelu (openai weights), torch 2.16.0. Index: every 0.5 s, padded whole frame plus 3x2 tiles (7 vectors per frame). All four public videos are indexed together.

## 1. Order-aware search
Queries with "before" or "after" are split into a target (the event whose time is wanted) and an anchor. For each video, a frame's fused score is its target score plus the best anchor score strictly earlier ("after") or strictly later ("before"). The best frame over all videos is returned, and its time is the target's time. No thresholds. Only before/after are handled. Queries with "then", "while" or "until" fall back to ordinary whole-query search.

| Query | Order on | Order off | Labelled window |
|---|---|---|---|
| Q21 dark pedestrian left of red SUV | V2 49.0 s, hit | same | V2 48-58 s |
| Q22 bus before the cyclist | V2 14.0 s, miss | same | V2 16-21 s |
| Q23 upright with the bag, after bending | V4 44.5 s, hit | V4 27.0 s, miss | V4 36-53 s |
| Q24 dark person walks left, after light blue arrives | V3 34.5 s, miss | same | V3 46-55 s |

Order on: 2 of 4. Order off: 1 of 4. That is four queries, so it is a sign, not proof. Q01-Q20 are unchanged except Q05 (51.5 s to 57.5 s, both inside its two labelled windows). Label note: my first window for Q23 (56-58.5 s) was wrong. Finer frames show the bend at 34-35 s and the person upright with the bag from 36 s. I corrected it after seeing the output, so treat that hit as softer evidence than the others.

## 2. One bottleneck, one improvement
Bottleneck: repeated search, specifically text encoding. In the baseline, text encoding was 68.3 ms of the 69.0 ms mean per query. Scoring and rules were 0.7 ms.
Change: the old path ran the text encoder twice per query, each padded to 77 tokens. The new path encodes all of a query's texts (query, target, anchor, clauses) in one call and cuts the padding at the longest real text. CLIP's text tower is causal and pools the end-of-text token, so the vectors do not change.
Trade-off in evidence quality: none found. `verify_text_fast.py` on 104 texts: max difference 2.4e-7, same best frame for 104/104. The baseline and final answer files are byte-identical (`cmp`).

Both runs used the same device, the same 24 queries, the same index and the same 7-crop policy. The NOT_FOUND rule (its clause encoding included) and the order logic were on in both and are inside the timings.

## 3. Measurements
| | Baseline | Final |
|---|---|---|
| Indexed frames (vectors) | 480 (3,360) | same index |
| Time to build the index | 200.33 s (clean-clone rebuilds took 197.38 s and 248.97 s, so expect about 200-250 s) | same index |
| Index on disk | 6,898,766 bytes | same index |
| Cold start (process start to first answer) | 5.44 s | 5.12 s |
| Model load inside cold start | 3.47 s | 2.96 s |
| Warm median per query | 66.1 ms | 27.7 ms |
| Warm p95 per query | 98.3 ms | 41.9 ms |
| Warm mean per query | 69.0 ms | 28.4 ms |
| Peak memory | 1496 MB | 1253 MB |

Warm = one untimed warm-up pass, then 3 timed passes of all 24 queries (72 timed queries), each query timed on its own. The speed-up is about 2.4x. Pass means were 65.6-75.1 ms (baseline) and 25.9-30.6 ms (final), so run-to-run noise is a few ms; this is one machine and one session. The cold-start difference is within noise. Caching: none. No answer or text-embedding cache, every query is re-encoded in every pass. The OS file cache holds the weights and index after the first run, so cold start here is a fresh process, not a reboot. Raw numbers: `results/s4_stats_baseline.json`, `results/s4_stats_final.json`, `results/s4_index_stats.json`.

## 4. Failure analyses
**A. Q22, analysed 2026-12-24 01:30 IST.** Returned V2 at 14.0 s; the bus is in front of the orange lift at 16-20 s. At 14.0 s only the front of the bus is entering at the left edge. The order part worked: the cyclist anchor was found at 32.5 s, after the answer, and the cyclist really appears at about 28 s. The error is the target frame. A half-visible bus scores as high as a fully visible one, and I return the single best frame, not the middle of the event. A possible fix is to return the centre of the top-scoring run of frames. I did not try it, because tuning on these four public queries would not tell me whether it helps on new videos.

**B. Q24, analysed 2026-12-24 01:35 IST.** Returned V3 at 34.5 s; the dark-clothed person walks left toward the drinks table at about 46-54 s. The anchor ("someone in light blue has arrived at the drinks table") was found at 32.0 s. At that time the person in light blue is still walking across the floor; they reach the table at about 38-42 s. CLIP scores whether a light-blue person is in the frame, not whether they have arrived. So the anchor fires early and the "after" condition is easy to meet. At 34.5 s two dark-clothed people are standing at the right edge, not walking left. A single frame cannot encode "has arrived". Fixing it needs more than one frame at a time, which this method does not do.

## 5. Other known limits
Q15 is still a retrieval failure (V4 at 30.0 s; the sign is in V1). Q16, Q18 and Q19 are still false matches that the NOT_FOUND rule cannot catch. Only before/after order is handled.
