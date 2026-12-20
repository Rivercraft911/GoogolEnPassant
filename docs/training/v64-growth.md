# Can Book spend less on early positions?

**Question.** Can we train the same 982,214 weights more cheaply by doing one traversal of the four shared blocks early, then two traversals late? All finished models still play with two traversals in a single forward call.

The earlier [short EchoWorkspace trial](backbone-speed.md#change-the-training-schedule) lost archive agreement at equal positions but did better with more boards at a similar estimated training cost. Its full baseline used only 98,304 positions. [Changing depth on trained players](../results/rev2-passes.md) hurt, so the second pass needs dedicated training. Research on [progressive subnetworks](https://arxiv.org/abs/2402.05913) and [gradual stacking](https://arxiv.org/abs/2409.19044) motivates a longer test. Both study language models. Chess has a fixed input, few parameters and explicit board features. Transferring their results to Book is an open question.

## Lock before training

Use the 10M Book at seed 6411 as the original control, the same selected row order, batch size, targets, Muon and AdamW parameters, warmup and final-quarter decay. Use only original FP32 teacher probabilities and the original student kernels. Copy the full state after 6M one-pass boards. Recompile at two passes for the final phase with all weights, both optimizer states and counters intact. The early phase is common to two schedules.

| Fit | One-pass positions | Two-pass positions | Total labels | Block traversals per board, averaged |
| --- | ---: | ---: | ---: | ---: |
| Main control | 0 | 10M | 10M | 2.00 |
| Matched data | 6M | 4M | 10M | 1.40 |
| Extra data | 6M | 5.5M | 11.5M | 1.48 |

The extra-data fit uses 1.5M more fresh boards from the existing 30M cache. At a one-pass rate 1.6× the ordinary two-pass rate, its student cost is equivalent to 9.25M two-pass visits. With labeling at about twice the ordinary student rate, the combined compute is approximately equal to the main control. Report actual time for both phases plus the cost of generating the distinct labels. Charge the common phase fully to each hypothetical standalone run and only once to total experimental work. Include observed rate drift and compare the number of block applications separately. Extra labels cost time even though we can reuse the actual cache for this experiment.

## Interpretation

* Primary scientific comparison at fixed data is the change in V59 policy KL. Include complete public puzzle lines, won and drawn endings, play against the original 10M control and the same two fixed rivals. The 11.5M comparison addresses approximate cost parity. A cost difference greater than 5% in either direction prevents an equal-cost claim.
* A faster implementation can still lose playing strength. Report both direct scores, interval estimates and resource use even if the policy loss disagrees. The [main promotion criteria](v64-local.md) apply to any claim of improving the player. Do not infer noninferiority from a nonsignificant match. No new holdout starts or protected puzzle positions enter this screen.
* Neither growth branch participates in the original scaling curve. Its early gradients and visited state differ. Run after the main experiments when laptop power and time permit. No paid tests or changes to the main run.

## Run on the local cache

The [runner](../../benchmarks/training/v64_growth.py) validates the main 10M and 30M receipts and the larger data manifest. It does not generate additional labels. A new model instance is traced at the transition. Each stage has its own restart cursor and uses the main permutation and batch size. The CPU test interrupts both phases, resumes and checks that the two schedules have identical weights and optimizer states before the first cooldown and diverge after.

```sh
export PYTHONPATH="$PWD/../work/v63/deps:$PWD/src:$PWD"
W="$PWD/../work"
export TMPDIR="$W/tmp" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
caffeinate -i nice -n 9 "$W/.venv/bin/python" -Bu -m benchmarks.training.v64_growth \
    --work "$W" --seed 6411 --execute
```

The command writes isolated outputs under `work/v64/growth/6411`. Only the `matched` and `extra` folders can contain a finished player. The `early` folder holds optimizer state at the depth transition. Make `work/v64/STOP` to stop all current study jobs, or `work/v64/growth/6411/STOP` to stop this comparison alone.

## Evaluate both branches

After the two growth fits and the 10M control finish, run this CPU command to reproduce the [comparison](../../benchmarks/reporting/v64_growth.py).

```sh
taskpolicy -b "$W/.venv/bin/python" -Bu -m benchmarks.reporting.v64_growth --work "$W" --seed 6411
```

The report goes to `work/v64/scale-eval/book-6411-growth.json`. It binds the model to the early checkpoint, full block order, original labels and both completion records. Each finished model faces the same 96 starting positions from 50 four-ply families with colors reversed. Reuse already verified control games and report changes against common opponents by opening family. Policy, puzzle and ending intervals use paired resampling by case. Those intervals are conditional on the seed. Timing excludes file operations, startup, validation and games. The report separates measured seconds by stage and counts shared weights once for the model size and once per application for the amount of work.
