# What is ready for one 180M Book run?

*Inventory at the end of V64. For the selected run see [V65](../training/v65.md).*

**All the source files were on the SSD. One third of the positions had teacher labels.**
The 60M Book study finished as planned. A new 180M run can reuse those
labels. A fresh seed would require all 180M training visits. A local
extension of the same seed could reuse 45M visits as well. There has
been no new rental.

[Read-only audit](../../benchmarks/reporting/v64_ready.py) · [Inventory and estimates](../../benchmarks/results/v64-ready.json) ·
[Local results](v64.md) · [Earlier cloud measurements](rev2-cuda.md)

## Inputs checked after the 60M study

| Item | What we checked |
| --- | --- |
| [Selection](../datasets/rev2-supply.md#selection-for-a-180m-run) | The mask and segment order cover 360 blocks of 500,000 rows. All 245 source archives needed for the remaining 240 blocks passed their file size and hash checks. These files total 67.50 GB and are already local. |
| Teacher | The pinned L1-long weights are present. The original label audit checked legal support for every row and compared 256 examples per block. Its 30,720 sampled moves matched with no top-choice changes. We checked that audit and the corresponding 120 compressed files against the finished model's records. |
| Student | We checked the 60M weights, training request, model record and completion against the [published result](v64-laws.md). They remain the reference for this inventory. |
| [Independent tests](../datasets/v64-holdout.md) | The prior verification receipt is unchanged. It covers 288 opening families, 8,192 puzzle lines and 2,048 endings screened against the full selection and the earlier 10M training set. We kept the tests sealed. |

## Time on the M4 Pro

| Work | Basis | Estimate |
| --- | --- | ---: |
| Prepare the other 120M labels | Twice the measured time for 60M, including teacher inference and compression | 7 h 10 min |
| Train ordinary Book from scratch on 180M | 2,788 positions/s over the last 10M of the 60M control | 17 h 56 min |
| Sequential preparation and training | One local GPU, no overlap | 25 h 6 min |

The existing cache takes 11.27 GB. The other 120M would add about
22.54 GB under the same compression, bringing the total to about
33.82 GB. The archive, intermediate files, checkpoints and logs use
additional space. The 6 h 13 min estimate for L1-long inference is
already in the preparation time. These are estimates of work at the
observed rates. They exclude verification, startup, evaluation,
interruptions, file transfer and any slowdown from power limits.

## Can we reuse any of the training?

For a local extension of ordinary Book with seed 6411, the last
eligible state is **45M positions**, just before the 60M run reduced
its learning rates. A [CPU check](../../tests/reporting/test_v64_ready.py)
restored the saved weights, optimizer states, both counters and random
key at step 87,930 without taking any updates. The learning rates
match the longer schedule throughout those steps. Both optimizers
then follow the 180M schedule through its planned final step.

At the same update rate, 135M further visits take about **13 h 27 min**,
saving 4 h 29 min. The 7 h 10 min of label preparation stays the same.
This option would require the identical model, data order, teacher,
optimizer and seed. It would extend our development run and would
share its training history. Use a fresh seed for independent evidence.
The finished 60M player has already decayed, and continuing from it
would change the schedule. This CPU check covers local state and rates
only. We have yet to test the long run or a transfer to CUDA.

## Decision before training

The final doubling gave ordinary Book [52.97% against 30M](v64-suites.md#the-final-doubling)
on the 320 openings. Its score against L1-long reached 38.98% there.
[Three extrapolations](v64-refit.md#forecasts-through-60m) from the
original 96 starts put 180M Book at 39.9–47.9% against L1-long.
The range reflects assumptions about the curve. A 180M run would
test that forecast and provide a stronger starting point for later
learning if the gains hold.

1. Choose the player and training recipe. [Repeating 10M positions](v64-replay.md)
   was competitive in games but left uncertainty on winning endings.
   The [matched Blunder comparison](../training/v64-size.md) tests how
   much model size matters at the same data budget.
   The [55% criterion](v64.md#when-to-change-the-training-recipe)
   concerns replacing a recipe. Decide separately how much more data to buy.
2. Set a primary match and checkpoint schedule. The proposed full run
   has 351,720 optimizer steps, including the short final batch of each
   block. A checkpoint on a long schedule and a fully finished short
   schedule have different learning rates.
3. The [local driver](../../benchmarks/training/v64_scale.py) currently
   runs 10M, 30M and 60M. The label tool supports 360 blocks. For a local
   180M run we still need to extend and rehearse the student schedule.
   For a rented GPU we need to adapt the short-run worker to this cache,
   agree on a spending limit and [verify two blocks](../training/rev2-scaling.md#proposed-decision-order)
   with upload, throughput and checkpoint recovery before a full run.

## Recheck locally

Use the [local environment](../training/v64-local.md#local-reproduction).
The inventory checks the same 60M prefix if later files are added. The
optional full test reads about 79 GB and compares against the recorded
inventory. The last test also checks the optional optimizer restore on
CPU. Neither command generates positions, labels or games.

```sh
"$P" -B -m benchmarks.reporting.v64_ready --work "$W"
V64_READY_WORK="$W" "$P" -B -m unittest tests.reporting.test_v64_ready
```
