# How many ideas can we test in an hour?

This is the original L1-only sprint. Use the [BT4 pilot and matched comparisons](rev2-hybrid.md) for the next development run.

**Start with a $2.46 timing check.** The [runner](../../benchmarks/training/rev2_modal.py) defaults to a local dry run. Allow $30 in total for the pilot and the optional Blunder comparison, keeping $4 for overhead. The goal is a shortlist for [confirmation at both sizes](rev2.md#what-qualifies). Keep those tests closed.

## Prepare before renting GPUs

Reuse the verified 500K shards and cached labels. The [two fresh development books](../../benchmarks/data/rev2_sprint.py) each contain 64 realistic, 32 balanced and 32 chaotic starts from unused branches in the graded opening pool. Exclude the original supplemental selections and their branches, then remove any start or ten-ply named branch seen in the first 5M boards, including under reflection and color reversal. Four-ply prefixes can recur. There are 62 such families in the first book and 61 in the second.

The [input packer](../../benchmarks/data/rev2_bundle.py) verifies the round trip of each compressed shard. The pilot needs eight files totaling 201 MB. The comparison needs 17 totaling 952 MB. Both include the 5M reference model, L1-long and ordinary development data. Only the pilot receives 32 familiar opening histories for replay. Only the comparison receives the new books. Stage the selected files in a temporary read-only volume. Each worker reuses local copies and trains one model per GPU. Start the Echo controls first. Grade completed models on separate CPU workers immediately.

Test six designs under both the 80/20 L1-long and archive blend and pure L1 policy supervision. Keep the archive value target. The menu includes two [existing designs](../../benchmarks/models/rev2.py) and [four additions](../../benchmarks/models/rev2_sprint.py). Every new path starts with zero contribution. The table gives inference parameter counts.

| Design | Blunder | Book | Question |
| --- | ---: | ---: | --- |
| `echo` | 469,142 | 982,214 | How strong is the matched two-pass control under each target? |
| `feedback` | 470,422 | 983,878 | Does returning move evidence to squares help under either target? |
| `reinject` | 469,238 | 982,358 | Does a gate back to the original square embeddings help pass two? |
| `depth_mix` | 469,170 | 982,242 | Can later blocks reuse weighted earlier features directly? |
| `endpoints` | 470,678 | 983,750 | Can attention among moves sharing a source or destination reveal an inferior choice? |
| `registers` | 469,718 | 983,078 | Do four memory vectors reading and writing the board each pass help? |

Stay within 471,028 inference weights and one forward call. Match common initial tensors, order, batch 512, 256 warmup steps and the release decay. Measure decision latency separately.

## Time the whole job

Race one A100 40 GB, one H100 and one B200 for up to ten minutes. Our [package](../../pyproject.toml) installs MLX only on Apple silicon. Install [MLX with CUDA](https://pypi.org/project/mlx/0.32.5/) explicitly on Linux. For 64 tokens, [MLX 0.32.5](https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/backend/cuda/scaled_dot_product_attention.cpp#L721-L727) falls back from its fused attention backward path. Peak throughput is a poor guide here.

The [pilot](../../benchmarks/training/rev2_accel.py) checks 128 saved predictions at FP32 and BF16, both optimizer counters, a nonzero update and a reload including a 288-row tail. Rotate the standard eight-step synchronization interval, a 32-step interval and a contiguous pre-shuffled version in three rounds. Change the default only if the median improves by at least 5% and the method beats the original twice. Time all six designs, then a full 1M Echo fit including input checks, compilation, validation and export. Record container setup separately. The CPU worker must reproduce 64 saved games against L1 move for move.

The [planner](../../benchmarks/reporting/rev2_sprint.py) estimates fit times using the slowest design relative to Echo, measured setup, 10% headroom and five times the 1M estimate for 5M. It counts whole waves of jobs and the time to finish grading. It excludes failed probes, blocks the comparison if the CPU replay changes, and stops if the estimated full schedule exceeds 50 minutes. The following examples divide 15 and 20 minutes of training by their respective wave counts. Actual CUDA speeds remain unknown.

| Fleet after calibration | Seconds per 1M fit | Seconds per 5M fit | Pilot plus 50 minutes including graders |
| --- | ---: | ---: | ---: |
| 8 × A100 40 GB | 300 | 1,200 | $19.17 |
| 4 × H100 | 150 | 600 | $18.14 |
| 6 × H100 | 225 | 600 | $25.66 |
| 2 × B200 | 75 | 300 | $15.95 |
| 3 × B200 | 112.5 | 400 | $22.38 |

[Modal rates](https://modal.com/pricing) assume two physical cores and 16 GiB per GPU. Each grader requests two cores and 4 GiB. The pilot uses one grader and the comparison allows six. These are estimates. Setup, [preemptions](https://modal.com/docs/guide/preemption), transfers and storage can affect billing. Allow additional wall time for upload and image builds. The runner has separate shared deadlines and a five-second scale-down window. The budget check cannot enforce an account spending limit.

## Spend the next 50 minutes

1. Train 12 configurations on 1M boards with seeds 6301 and 6302. Play each challenger against Echo trained on the same target and seed. Also play the two Echo targets against each other. Play all 24 models against L1-long. Swap colors on every start. These 46 sets of 256 games would take about 32 minutes serially at the Mac medians of 35 seconds per student matchup and 48 against L1. Overlap grading with training.
2. Retrain Echo and the leading challenger under both targets with fresh seeds 6311 and 6312 on 5M boards. Start from scratch because the 1M schedule already decayed. Play the 14 matchups on the second book. Defer 5M if time runs short or no design qualifies.

The full comparison totals 64M training visits and 15,360 games, excluding calibration.

For comparison, the Mac recorded median optimizer times of 228 seconds across 18 fits at 1M and 1,417 seconds across three fits at 5M. At those rates the 32 fits would take about 4.7 hours in sequence, before grading. The game estimates use elapsed time between match manifest and summary writes for 22 student matchups and six L1 matchups at 1M. CPU speed and power limits can change these figures.

Rank designs by mean paired score against their matched Echo across targets and seeds. Require a positive margin and no average loss of points against L1 relative to Echo to advance. Give every unresolved game its least favorable outcome for each comparison. Report each target separately. [The first 5M results](../results/rev2-first-seed.md) show why the opponent matters. Check tactics, full endgames, latency and [Stockfish](rev2.md#additional-stockfish-comparison) locally before recommending a finalist. The original 10M trial remains separate.

## Test a larger teacher separately

Compare L1-long and [Leela BT4-it332](https://lczero.org/play/networks/bestnets/) without search on 2,048 fresh standard chess positions, one per game with history. Verify the move encoding and grade both choices with the same independent offline judge and budget. Count ties on agreements. Report all boards and disagreements separately. If BT4 improves move quality, swap only the teacher in a matched two-seed trial. Check whether students gain against both L1 and an unrelated opponent, and count the extra labeling time. This experiment sits outside the hour.

## Reproduce the local checks

Use the V61 SSD layout and a checkout with the worker files tracked in Git. The local environment has MLX 0.32.5, NumPy 2.2.5, chess 1.11.2 and the optional Modal 1.6.4 SDK installed under `work/v62/sdk`. From the repository root these commands only prepare local files and construct the app definitions.

```sh
export PYTHONPATH="$PWD/../work/v62/sdk:$PWD/src:$PWD"
export TMPDIR="$PWD/../work/tmp"
../work/.venv/bin/python -B -m benchmarks.data.rev2_sprint --work ../work
../work/.venv/bin/python -B -m benchmarks.training.rev2_modal --work ../work --stage pilot
../work/.venv/bin/python -B -m benchmarks.training.rev2_modal --work ../work --stage sprint
```

For a paid pilot, add `--execute --out ../work/v62/pilot` to the pilot command. Inspect its `result.json` before a separate decision. The sprint command accepts `--pilot ../work/v62/pilot` to check the actual proposal offline. Adding `--execute --out ../work/v62/trial` to that command starts the comparison. Use fresh output directories. Both stages check for `work/v62/control/STOP` or a `STOP` file in the run directory and request [cancellation](https://modal.com/docs/reference/modal.FunctionCall#cancel) of active calls. Keep the local client connected. Completed models and game logs return to the SSD. An interrupted worker can lose its in-progress fit.
