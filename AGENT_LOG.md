# Agent log

I used Claude as my coding assistant for this checkpoint. What I did was run it on the real clips, look
at the results, and decide what to keep.

Instruction I gave: build `index` and `search` commands for a CLIP baseline,
sampling every 0.5 s, saving the index to disk, and make a contact sheet.

Check I ran: I ran all three commands and looked at every frame on the
contact sheet next to its question. On the first run Q05 ("pedestrian walking
left ... after the bus and bicycle are gone") returned the frame with the
bicycle still in view, and it had the lowest score (0.208). The run also printed
a QuickGELU warning.

Decision I made: I switched to the `ViT-B-16-quickgelu` model, which matches
the OpenAI weights, and re-ran everything. Q01, Q02 and Q05 changed, and Q05 now
shows a walking pedestrian (V2 at 56.0 s). I kept the new model. I then re-ran Q05
without its "after ... are gone" part and the answer moved only one second, so I
concluded CLIP is not using the order wording and I will handle order separately
in a later checkpoint.

## Checkpoint 2

**Instruction:** I picked Q08 as my miss after seeing the wrong hallway frame on the baseline contact sheet.
I then found the real dispensers in V3 myself and asked Claude to write a multi-crop change
(padded whole frame plus tiles), plus commands to compare the same ranked frames before and after.
Claude wrote the code and the first draft of the explanation.

**Check:** I froze the baseline and ran it on the new queries first, then confirmed that the refactored code in
baseline mode gave identical answers. I located the dispensers in the original footage, ran `rank` before and after
(rank 20 to rank 1), and checked all 13 top frames against the videos by eye. I also ran an ablation
(`--agg full`) and checked 6 of its answers. It showed my first explanation (small objects) was wrong:
padding alone fixed Q08, and the likely cause is the bleachers being cropped out at the left edge.

**Decision:** Keep multi-crop as the default. Padding alone fixes Q08 but breaks Q06, Q11 and Q13, so the tiles
are needed. It costs about 7x index size and 5x indexing time, with no extra memory I could measure.
I rewrote the cause in the README and kept my original prediction visible, marked as wrong.
## Checkpoint 3 (NOT_FOUND)

**Who did what (honest version)**
- Claude wrote the first drafts of `reject.py`, `parts.py`, `diag.py`, `calib.py`, the `main.py` patch and `tests/test_reject.py`, and drafted the 8 fresh queries.
- Srikrishna ran every script, pasted the outputs, labelled Q14-Q20 by looking at the frames, chose the options below, and made the commits.

**Instruction -> check -> decision**
1. Asked Claude what to do for "return nothing". I checked the plan against the brief (NOT_FOUND format, keep FOUND format, no rejecting everything, separate held-out check).
2. Ran the three score-based signals. They overlapped, so a plain threshold was rejected.
3. Labelled queries from the frames. Q15 looked unclear at first. I looked again and found the sign in V1, so I labelled it present. That showed the old answer was wrong.
4. Ran colour-swap check: it failed on calibration (0.0242 vs 0.0238). Dropped.
5. Ran clause-gap check: threshold from calibration failed on held-out (2 genuine lost, 0 absent caught). Claude had made splitter bugs that caused junk clauses. I decided to fix the splitter and validate on fresh queries instead of submitting with the rule off.
6. Claude refit the threshold with a rule declared before the numbers. I froze 0.044 and committed it (3b9067e) before running the fresh queries.
7. Claude sampled all four videos every 2 s for the 4 absent fresh queries and found none of them present.
8. Ran the fresh set once: 0/4 genuine lost, 2/4 absent caught. Passed the rule I had set, so the default is on. Did not retune afterwards.

**Mistakes by the AI that I caught or had to fix**
- The first clause splitter produced fake clauses and gave a misleading held-out result.
- Early in this stage a score threshold was considered. The diagnostics showed it could not work.

**Things I can explain myself**
- Why CLIP scores cannot separate present from absent queries.
- What a clause gap is and why only same-query comparisons are used.
- Why the held-out test failed first and why a fresh set was used for the final check.
- Why it catches only some absent queries.

## Checkpoint 4 (order-aware search and one speed-up)

**Who did what (honest version)**
- Claude wrote `temporal.py`, `timing.py`, `verify_text_fast.py`, the new `search` options in `main.py` and the 11 new tests, and drafted the label windows for Q21-Q24 from frame sampling.
- Srikrishna ran the tests, the baseline and final runs on the Mac, the `cmp`, the `check` runs, and pasted every output. Claude then read his outputs and looked at the real frames to analyse the misses.

**Suggestion accepted (with evidence):** merge the two text-encoder calls per query into one and cut the padding to the longest real text.
Evidence: `verify_text_fast.py` on 104 texts gave a max difference of 2.4e-7 and the same best frame for 104/104. The two answer files are byte-identical (`cmp`). Median latency went from 66.1 ms to 27.7 ms (p95 98.3 to 41.9 ms).

**Suggestion changed:** Claude first said the rejection rule encoded each clause one at a time and proposed batching them. Reading the code showed clauses were already encoded in one call. The real cost was two calls, each padded to 77 tokens (text encoding was 68.3 of 69.0 ms per query). The design was changed to "merge the calls and trim the padding".

**Suggestion rejected:** speeding things up by indexing fewer crops per frame. Reasons: it would change the evidence the answers rest on, repeated search time does not depend on it, and the Checkpoint 2 ablation (no tiles) broke Q06, Q11 and Q13. I did not test fewer tiles directly.

**Label correction:** Claude's first window for Q23 (V4 56-58.5 s) was wrong. Finer frames show the person bends over the black bag at 34-35 s and is upright with the bag on their back at the table from 36 s to about 53 s, which is what the system found (anchor 34.0 s, answer 44.5 s). The corrected window was made after seeing the output, so it is weaker evidence than a label made before.

**Things I can explain myself**
- Why merging calls and trimming padding does not change CLIP's text vectors.
- How the fused before/after score works and why Q24 fails (the anchor fires at 32 s, before the person has arrived at the table).
- Why only 2 of 4 new queries are right and why that is too few to claim the method works in general.
