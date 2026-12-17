# Can CompactReply anticipate Echo’s response?

**Proposed experiment.** Ask the student what a frozen peer would see when it is our turn again. Can that improve ordinary play without adding search or inference weights?

## Build paired examples

Retain 3,072 training and 1,024 evaluation positions from fresh peer games, equally split by mover. Split by opening family before sampling. Keep both colors and all continuations of a family together.

For each position sample two distinct legal moves from frozen CompactReply. Play each on a copy, then play frozen Echo’s greedy legal reply. Replace a pair if either line ends early or the final boards coincide. Cache Echo’s 96 features averaged over all 64 squares at the root and at both resulting boards. That costs three feature extractions and two reply decisions per retained root. Use [the mover’s coordinates](../../src/gep/board.py) throughout. Two half-moves restore the same perspective. Check that color-swapped, rank-mirrored examples encode identically. Hide the reply, player identity and absolute color from the student.

## Train three copies

Reuse the 32 move features just before [CompactReply’s final linear layer](../../src/gep/models/latent.py). Add a temporary 32→96 linear predictor. Update only the predictor and the existing query, judge and final scorer. Use identical initial weights and batches for 96 updates of 64 roots per copy.

Minimize legal-move cross-entropy against frozen Echo’s root policy plus 0.1 times mean squared prediction error. Compare **future features**, **current features** and **no prediction loss**. Standardize each target channel using training statistics only. Frozen targets prevent both networks drifting toward a constant. Discard the predictor after training.

## Keep the original unless the evidence holds

On unseen roots, match predictions to the two futures by minimum total squared error. Count ties as half. Constant predictions score 50%. Require above-chance matching and a positive [paired game](../../benchmarks/selfplay/half_arena.py) score gain over both controls and the original against fixed Pawn. Use 128 new openings in both colors. Require the lower 95% bootstrap bound on each gain to exceed zero, resampling whole openings. Reject a drop above 0.5 percentage points in ordinary development agreement versus untouched CompactReply. Engine scores enter evaluation only. Leave blind boards sealed.

## CPU feasibility check

The [collector](../../benchmarks/data/peer_future_probe.py) ran twice with both 500k checkpoints and seed 716029. Four random legal half-moves led into sampled peer play. All 64 roots (32 per color) yielded two finite future targets. All 192 positions passed color symmetry checks for the board, auxiliary flags and legal move set. The runs reproduced all families and metrics in 1.98 and 1.93 seconds on CPU, excluding weight loading.

The median distance between paired feature vectors was 1.198, with a minimum of 0.197. Storing each vector in FP16 introduced a median error of 0.00097. Matching those cached vectors to their original labels recovered all 64 pairs. Giving both candidates the same midpoint scored 50%. **This checks whether the labels survive storage. Predicting them from the root remains untested.**

Reserve bucket 0 for this pilot. Compute the opening bucket as the collector’s family hash after four half-moves modulo 16. Use buckets 1–11 for training and 12–15 for evaluation. Exclude all 192 pilot family hashes listed in the output and remove cross-split transpositions before fitting.

```sh
python -m benchmarks.data.peer_future_probe --student "$COMPACT_REPLY" --peer "$ECHO" --out "$PILOT_JSON"
```

[Back to training](../README.md#training)
