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