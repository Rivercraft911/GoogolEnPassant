# Inference cost at 10M positions

Training throughput and weight count do not give the time required to play
a move. The [earlier pass timings](../results/rev2-passes.md#what-does-each-pass-cost-at-play-time)
covered one board at a time. This comparison adds the actual 10M players
at two and three passes, more attention heads and simultaneous games.

Use seed 6411 at 10M for every player. Keep the original training recipe
and weights for the smaller [Blunder](v64-size.md), standard Book, the
[full three-pass Book](v64-depth.md) and [twelve-head Book](v64-attention.md).
Each uses one greedy network call. Compare three batch sizes on the same
384 development boards, with 128 each from openings, positions with more
than twelve pieces and those with at most twelve. Batch one measures an
individual decision. Batches of 32 and 96 measure parallel decisions.

Use one CPU process with nice value 13, no background scheduling class
and no simultaneous training or games. Warm all four players at each batch
size. Measure eight rounds, rotating the order within every group of four
rounds so each player goes first, second, third and fourth equally often.
Time board encoding, inference, synchronization and legal move selection.
Exclude loading, adjudication, legality audits and writing the results.
Reject inconsistent moves across repetitions at the same batch size and
count any differences across batch sizes.

Report median and 95th percentile batch time, decisions per second over all
timed calls and median paired round time relative to standard Book. A
throughput comparison on ready boards excludes game-management costs.
Keep raw times on the SSD.

The [timing code](../../benchmarks/reporting/v64_inference.py) verifies
each training schedule against its saved state. Use the
[local shell](v64-local.md#local-reproduction) with all four players
present. The second command checks the recorded timings and repeats
each distinct decision at its original batch size.

```sh
nice -n 13 "$P" -Bu -m benchmarks.reporting.v64_inference --work "$W" --execute
V64_INFERENCE_WORK="$W" nice -n 13 "$P" -B -m unittest tests.reporting.test_v64_inference
```
