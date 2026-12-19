# Measuring playing strength on this Mac

[4,032 games and fitted ratings](../results/rev2-strength.md)

The timed test asks how each player scores against Stockfish 19 at three `UCI_Elo` settings. The [existing matches](../results/rev2-confirmation.md) use fixed node limits and make no rating assumption. Both tests keep the neural move choice to one network call.

## What the number means

A score of 50% in a head-to-head match implies a zero Elo gap for those opponents. For a score fraction `s`, the implied difference is `400 log10(s / (1 − s))`. This gives a relative comparison on the match openings. It cannot establish a human rating.

The [Stockfish documentation](https://github.com/official-stockfish/Stockfish/wiki/UCI-Protocol-and-Stockfish-Commands#uci_elo) describes a calibration using 120 seconds plus a one-second increment, anchored to an engine rating list. We use 50 milliseconds per move to compare the players under the same practical limits. The [Pawn match report](https://github.com/d3xvn/pawn/blob/main/results/matches.md) used the same three settings and move time. Its authors found many draws by repetition from losing positions. Their openings and repetition filter also differ from ours. Include Pawn directly to measure the discrepancy on this machine.

## Fixed design

* Use the three independently graded 10M candidates for each of Book and Blunder. Test the three V1 releases, Pawn and L1-long on the same starts. Each player or three-seed group gets 576 games. Each individual 10M seed gets 192.
* Sample 32 starts from each [supplemental suite](../datasets/opening-suites.md). Choose distinct four-ply families across all 96, taking the balanced suite first because it has the fewest families. Sample one line within each family. Assign each opening to one of the three seed slots in rotation. Each player faces each engine setting with both colors on its assigned openings.
* The neural player selects the highest-scoring legal move with queen promotions. Both sides claim available draws. After 400 plies beyond the opening, keep an unresolved result as a range from zero to one. Report repetitions separately.
* Give Stockfish 19 one thread, a 16 MiB hash and no tablebases. Request `UCI_LimitStrength` and settings of 1,600, 1,900 and 2,200. Reset the engine's game state at every move. Shuffle the blocks, settings and players with fixed seeds. Save the engine's actual node counts. Timed engine moves and its strength reduction can vary between runs.
* Fit the rating for which the mean expected score against all three settings equals the actual mean score. Use `1 / (1 + 10^((opponent − rating) / 400))` for each setting, counting draws as half. Report both endpoints if a game hit the cap.
* Bootstrap 20,000 samples of whole openings within each suite. Retain both colors, all levels and all players together. For differences from Pawn, subtract within the same sample. The intervals condition on the trained checkpoints. They omit uncertainty about converting this engine scale to another pool.

## Reproduce the experiment

Use the [confirmation environment](rev2-confirmation.md) and both completed primary reports. All output goes to `$W/v63/strength` on the SSD.

```sh
strength_test() {
    "$P" -B -m benchmarks.evaluation.rev2_strength "$@" \
      --work "$W" --contract "$F/contract.json" --contract-sha256 "$PIN"
}
strength_test plan
```

The [runner](../../benchmarks/evaluation/rev2_strength.py) checks the plan, the exact players, Stockfish binary, versions and opening histories on every invocation. The original plan digest appears below.

```sh
RATING_PLAN=c501de42d611516d938ab8fa02637739f70d2a46bd217ee2f0ddaa80fd44bd12
strength_test play --manifest-sha256 "$RATING_PLAN"
strength_test grade --manifest-sha256 "$RATING_PLAN"
```

A `STOP` file in the output directory requests a halt. Resuming with the same arguments verifies and reuses completed blocks. Grading reads the saved games, replays the moves and recomputes the result and termination before estimating ratings. This test runs locally and leaves model weights unchanged.

## Check draws by repetition

The [draw review](../../benchmarks/reporting/rev2_repetitions.py) is a secondary analysis specified while the timed games were running. Every recorded draw still counts half. The arena claims the first available repetition, including one that the player to move can claim by announcing a legal move.

1. Remove the move history from the last board while keeping the clocks, side to move, castling rights and en passant state. Ask full-strength Stockfish 19 how it evaluates that position. Count scores at or below 0.20 as behind and at or above 0.80 as ahead from the neural player's perspective.
2. Find the last decision by the weakened engine after the opening. Restore the actual game history up to that decision. Count how often full-strength Stockfish prefers a different legal move with an expected score of at least 0.80 for the engine. Also record how often both flags occur in the same game.

Use one thread, a 1 MiB hash, 16,384 nodes per decision, no tablebases and a fresh search for each query. Expected score uses the engine's win probability plus half the draw probability. Neither flag proves a forced win. A draw can be a good defensive resource even when the same board without the repetition history looks lost.

```sh
GRADE=$(shasum -a 256 "$W/v63/strength/report.json" | cut -d ' ' -f 1)
"$P" -B -m benchmarks.reporting.rev2_repetitions --work "$W" \
  --manifest-sha256 "$RATING_PLAN" --report-sha256 "$GRADE"
```
