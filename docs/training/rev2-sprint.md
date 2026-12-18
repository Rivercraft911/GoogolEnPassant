# How many ideas can we test in an hour?

**Proposal only.** Budget $20 for a parallel Blunder comparison, starting with a $2.44 timing check. Finish with a shortlist for [local testing at both sizes](rev2.md#what-qualifies). Keep the confirmation sets closed.

## Prepare before renting GPUs

Reuse the verified 500K shards and cached labels. Prepare two disjoint development books of 128 openings each, screened against training and protected positions. Freeze the designs, seeds, opening histories, software and hashes before timing. Each worker trains one model at a time on one GPU. Start the Echo controls first. Grade completed models on separate CPU workers immediately.

Test six designs under both the 80/20 L1-long and archive blend and pure L1 policy supervision. Keep the archive value target. The menu includes two [existing designs](../../benchmarks/models/rev2.py) and [four additions](../../benchmarks/models/rev2_sprint.py). Every new path starts with zero contribution. The table gives inference parameter counts.

| Design | Blunder | Book | Question |
| --- | ---: | ---: | --- |
| `echo` | 469,142 | 982,214 | How strong is the matched two-pass control under each target? |
| `feedback` | 470,422 | 983,878 | Does returning move evidence to squares help under either target? |
| `reinject` | 469,238 | 982,358 | Does a gate back to the original square embeddings help pass two? |
| `depth_mix` | 469,170 | 982,242 | Can later blocks reuse weighted earlier features directly? |
| `endpoints` | 470,678 | 983,750 | Can attention among moves sharing a source or destination reveal an inferior choice? |
| `registers` | 469,718 | 983,078 | Do four memory vectors reading and writing the board each pass help? |

Stay within 471,028 inference weights and one forward call. Match common initial tensors, order, batch 512, 256 warmup steps and the release decay. Measure decision latency separately. Drop unfinished designs in advance.

## Time the whole job

Race one A100 40 GB, one H100 and one B200 for up to ten minutes. Our [package](../../pyproject.toml) installs MLX only on Apple silicon. Install [MLX with CUDA](https://pypi.org/project/mlx/0.32.5/) explicitly on Linux. For 64 tokens, [MLX 0.32.5](https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/backend/cuda/scaled_dot_product_attention.cpp#L721-L727) falls back from its fused attention backward path. Peak throughput is a poor guide here.

Check identical legal masks, close policy and value outputs, a nonzero update and checkpoint resume on the same fixture. Include the final 288-row batch per shard. Time a complete 1M fit including staging, compilation, updates, validation and checkpoint export. Estimate 5M by adding eight more shard times with headroom for slower designs. Measure CPU games too. Stop on a failed parity check. Choose the fleet that can finish the most graded comparisons within the remaining time and budget.

| Fleet after calibration | Maximum seconds per 1M fit | Maximum seconds per 5M fit | Cost with 35 active minutes | Cost with 50 active minutes |
| --- | ---: | ---: | ---: | ---: |
| 8 × A100 40 GB | 300 | 1,200 | $13.69 | $18.51 |
| 4 × H100 | 150 | 600 | $12.97 | $17.48 |
| 2 × B200 | 75 | 300 | $11.44 | $15.30 |

Both columns include the initial race. [Modal rates](https://modal.com/pricing) assume two physical cores and 16 GiB per GPU. Four separate graders at one core and 2 GiB each add about $0.25 per hour. [Higher actual usage](https://modal.com/docs/guide/resources#billing), startup, restarts, storage and transfers can add cost. Set a shared deadline, charge all attempts and leave headroom. Release GPUs during grading gaps.

## Spend the next 50 minutes

1. **Minutes 10–35.** Allow 15 minutes to train 12 configurations on 1M boards with two seeds each. Play each challenger against Echo trained on the same target and seed. Also play the two Echo targets against each other. Play all 24 models against L1-long. Swap colors on every start. These 46 sets of 256 games would take about 32 minutes serially at the Mac medians of 35 seconds per student matchup and 48 against L1. Overlap grading with training.
2. **Minutes 35–60.** Allow 20 minutes to retrain Echo and the leading challenger under both targets with two fresh seeds on 5M boards. Start from scratch because the 1M schedule already decayed. Repeat the 14 matchups on the second development book. If timing slips, cut designs before seeing scores or defer 5M. Keep the seed pairs.

The full plan totals 64M training visits and 15,360 games. The table divides each training window by the number of waves of fits. CUDA speeds remain unknown.

For comparison, the Mac recorded median optimizer times of 228 seconds across 18 fits at 1M and 1,417 seconds across three fits at 5M. At those rates the 32 fits would take about 4.7 hours in sequence, before grading. The game estimates use elapsed time between match manifest and summary writes for 22 student matchups and six L1 matchups at 1M. CPU speed and power limits can change these figures.

Rank designs by mean paired score against their matched Echo across targets and seeds. Require a positive margin and no average loss of points against L1 relative to Echo to advance. Report each target separately. [The first 5M results](../results/rev2-first-seed.md) show why the opponent matters. Check tactics, full endgames and latency before recommending a finalist. The original 10M trial remains separate.

## Test a larger teacher separately

Compare L1-long and [Leela BT4-it332](https://lczero.org/play/networks/bestnets/) without search on 2,048 fresh standard chess positions, one per game with history. Verify the move encoding and grade both choices with the same independent offline judge and budget. Count ties on agreements. Report all boards and disagreements separately. If BT4 improves move quality, swap only the teacher in a matched two-seed trial. Check whether students gain against both L1 and an unrelated opponent, and count the extra labeling time. This experiment sits outside the hour.
