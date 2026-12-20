# Can Book learn the moves where the blend improves on L1-long?

The [move comparison](../results/v64-quality.md) found an advantage for the exact 80/20 target over L1-long on V59. It also found that most gains from 2M to 10M came where the two already agreed. The [early Blunder tests](../results/rev2-sweep.md) disfavored simply reducing teacher weight everywhere. The [correction tests](../results/v64-corrections.md) selected a small set of positions for extra updates after training. Here the intervention is part of the original schedule and needs no new engine labels.

[Stanton et al.](https://arxiv.org/abs/2106.05945) found substantial discrepancies between teachers and students in distillation experiments. [Zhao et al.](https://arxiv.org/abs/2203.08679) separated supervision of one class from relationships among other classes. These observations motivate testing how much weight to give a preferred move. Our treatment changes the probability targets directly. We do not assume results from image classification transfer to chess.

## Lock before fitting either alternative

Use the original 10M Book at seed 6411 and its 7.5M pre-decay state. Copy the complete master weights, both optimizer states, counters and random stream. Continue for the same 4,885 updates on the same five half-million blocks with the same permutations, warmup history and final decay. All three runs use 982,214 weights, two shared traversals, BF16 and original Metal kernels. Each player picks a greedy legal move in a single forward call.

On every training board let `q` be the usual 80% L1-long and 20% archive policy. Let `m` be the first maximizer of `q` and `t` the first maximizer of L1-long in the stored move order. The modified distribution is `(1 − a) q + a one_hot(m)`. The top move stays the same. The relative probabilities of all other moves are unchanged. Keep the original archive value.

| Player | Choice of a for the last 2.5M positions |
| --- | --- |
| Completed control | Zero |
| Focus | One half if m differs from t, zero elsewhere |
| Uniform | One constant per half-million block, matching Focus in total probability moved |

For Uniform choose `a = 0.5 sum(d_i s_i) / sum(s_i)`, where `d_i` is one on disagreements and zero elsewhere and `s_i = 1 − q_i[m]`. Use zero if the denominator vanishes. Verify realized movement by summing half the absolute probability differences. Require the two totals to agree within one part per million or 0.01 total units, whichever tolerance is larger. Log preparation time separately. No extra training boards, labels, optimizer steps or inference weights are needed for either individual recipe. Testing both costs 5M visits beyond the original comparison.

## Measurements

The primary comparison is Focus versus the unchanged Book in the [development match](v64-evaluation.md). Also measure Uniform versus Book and Focus versus Uniform from the same 96 openings and both colors. Evaluate all players against Pawn and L1-long. Use the same 50 opening families for paired intervals. Report all results, complete puzzles, won and drawn endings, and KL under the original 80/20 mix. Keep the [promotion rules](v64-local.md#decision) and the independent material sealed.

On the same 8,192 V59 development boards use the [two-budget offline judge](v64-quality.md) and rescore only actions absent from the 10M comparison. Compare the 16,384-node grades over all boards, the 1,663 disagreements and the 6,529 agreements. Count selections of the teacher, blend and other moves. Attributing a benefit to concentration requires improved grades on disagreements versus Uniform as well as the unchanged control, without a drop across the whole panel. Higher agreement with the blend alone is insufficient. The same panel motivated this experiment. These secondary measures are exploratory and cannot confirm a strength gain.

## Reproduce

Use the [local shell setup](v64-local.md#local-reproduction) after completing the 10M fit and its games, panels and offline grades. The [trainer](../../benchmarks/training/v64_focus.py) reads original label blocks without changing them. The [report](../../benchmarks/reporting/v64_focus.py) verifies that all 15,390 original child evaluations correspond to the same positions and actions before adding distinct choices made by Focus and Uniform.

```sh
caffeinate -i nice -n 9 "$P" -Bu -m benchmarks.training.v64_focus --work "$W" --execute
nice -n 13 "$P" -Bu -m benchmarks.reporting.v64_focus --work "$W" --execute
```

Separate checkpoints and grades stay in `work/v64/focus/6411`. Use a `STOP` file there to interrupt this study. Rerun the commands after clearing the request to resume. The evaluator can reuse complete grades without `--execute`. The summary is `work/v64/scale-eval/book-6411-focus.json`.

Before training, we checked both transformations on the first 500,000 boards after the shared prefix. The blend picked a different favorite on 97,806 boards. Focus moved 31,773.1897 units of probability and Uniform moved 31,773.1890, with a uniform coefficient of 0.136269. Every first choice, legal mask and value target was preserved in this CPU check.
