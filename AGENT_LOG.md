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