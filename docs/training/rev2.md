# Rev 2 local trials

Written before fitting V61. The question is whether the same recipe can reliably beat the first Echo recipe at two sizes. A positive result justifies a larger experiment. It cannot establish a rating or predict performance after a billion positions.

## What qualifies

Freeze one recipe before opening either confirmation book. Compare it with ordinary two-pass Echo on the same examples from scratch at each size. Match common initial tensors, data order, batch size, update count and schedule. The baseline uses the original archive labels. Count all additional supervision, data generation, training time and inference latency separately. Also compare with a teacher-only run during selection to distinguish a better target from a better architecture.

* **Blunder** has at most 471,028 inference parameters. **Book** has fewer than 1M. Both must pass. Holy Hell near 10M only needs a feasibility test.
* Train three fresh pairs at each size. Target 10M ordinary positions per player. Use the same held-out 256 openings within a size, both colors, with distinct books for the two sizes. Half the starts use a frozen opening policy and half use random legal moves. Play greedily with one network call per decision and no successor evaluation. Both sides use queen promotions. Draw claims are automatic.
* Require at least 55% of match points, a two-sided 95% lower bound above 50%, and scores above 50% in at least two of three seed pairs **at each size**. Average both colors and all seeds per opening before 20,000 bootstrap resamples. Count unresolved games as losses for the lower bound. Report each seed separately. The interval is conditional on the fitted players.
* After freezing the recipe, measure complete solutions on the sealed 8,192 V45 puzzles, allowing alternative final mates. Play 1,024 winning and 1,024 drawn four-piece starts to completion against tablebase replies, excluding both V60 panels. Compare mean paired differences over the three seeds. Maximum tolerated losses are one percentage point on puzzles and two each on wins converted and draws saved. Report paired intervals. Flag unresolved uncertainty if the interval crosses a margin.
* Report transfer games against the corresponding release, released Pawn and L1-long separately. L1-long also supplies some training targets. The public puzzle set and older matches are familiar diagnostics.

## How to choose

Use an independent development book and the V59 ordinary panel. Protect final starting placements, puzzle paths and endgame positions from training under file reflection and color reversal. Retain complete match histories and hashes. Unknown shared game ancestry and later transpositions remain possible.

1. **V61.** Compare archive Echo with Echo trained on 80% L1-long and 20% archive policy probabilities. Keep the archive value. With the same blend compare centered Echo 2, a third shared pass and a learned feedback path. The last sends first-pass move evidence back to the source and target squares before pass two. Use a short pilot and then 1M boards. Additional hypotheses must be recorded before their comparison.
2. **Consequences.** Force two plausible moves on the same board during data generation. Record value after a reply, after eight plies and at termination. Compare preferences across independent continuations and opponents. Test a matched control with swapped targets. Keep these continuations out of inference.
3. **Selection.** Advance promising recipes to 5M boards. Prefer paired play, then ordinary loss and throughput for close results. Track performance at equal visits and elapsed time. Keep a simple teacher-only candidate eligible. Freeze the chosen recipe, exact budget and seeds in a separate record before confirmation.

Keep all artifacts local to the SSD. Use one GPU trainer at a time, resumable checkpoints and a shared stop file. Preserve release weights. If no result clears the criteria, report which checks failed and keep the confirmation data separate from subsequent development.
