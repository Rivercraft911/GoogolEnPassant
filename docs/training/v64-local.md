# Local decision before large pretraining

Locked before the first new optimizer run. The Mac handles one Metal job at a time. All positions, weights, logs and game histories stay on the external SSD. No paid infrastructure, 180M training or release decision is included in this experiment.

## Control

The primary estimate is the change in greedy Book's score against L1-long, pairing openings and colors across finished budgets. Draws count half. Also report the change against Pawn and head to head between successive finished players. Use the same 96 development starts and 50 four-ply families as the [prior fit](../results/rev2-laws.md). Compare the old projections with the observed scores and V59 policy KL against the 80/20 blend. These are exploratory comparisons. A shared trajectory represents one seed. We will not infer a grandmaster rating from an internal match.

| Finished rows | Train from | Preserve full optimizer state at | New visits | Cumulative visits |
| --- | --- | --- | --- | --- |
| 10M | Seed 6411 | 7.5M | 10M | 10M |
| 30M | 7.5M copy | 22.5M | 22.5M | 32.5M |
| 60M | 22.5M copy | 45M | 37.5M | 70M |

Use the audited selection `ee67b8376b95027c3fa1f6abdd7311309d9fce4efefe1fc458feac7d4ad519f1` from the [revised pool](../datasets/rev2-supply.md), in order. Each half-million rows use a separate permutation seeded by [6411, zero-based block index]. Each yields 976 updates of 512 and a final 288. Both Muon and AdamW use 256 warmup steps and decay for the last quarter. Keep the original two-pass Echo, 982,214 parameters, BF16, 80% L1-long policy, 20% archive policy, archive value. One network call at play time. Check source bytes, legal moves and sampled teacher labels before training each budget. Check the saved master weights, both optimizers, order, counters, learning rates and output agreement on restart. Every fit completes its own decay. Never continue from the fully decayed point.

## Decision

1. Check the label disagreements on the existing cache, using Stockfish only offline. Distinguish confirmed move quality from archive conflicts. Test selective corrections against identical unedited boards and ordinary replay if evidence warrants it.
2. Test whether the frozen player's own future errors distinguish moves of equal theoretical value in queen endings. Re-evaluate newly secured and newly lost wins with the updated player. Test transfer to games starting before promotion.
3. Evaluate fresh online play against matched fixed replay and shuffled results. Use separate training opponents and unseen rivals. Look for improvement in greedy tournament play. Evaluate the evidence for a new reply representation or persistent memory before changing the control architecture.
4. Inspect finished 10M, 30M, 60M control points. If imitation improves while game scores stall, prioritize an independent learning signal. If scores keep climbing and transfer, larger-scale supervised training stays in contention. Check the old projections on the original panel. Training data differ from historical endpoints, so interpret errors in this context.
5. Each change needs a fresh comparison versus the matched recipe before adoption. Require at least 55% match points with a paired 95% lower bound above 50%, an independent confirmation on new starts and seeds, no material tactical or ending regressions (paired lower bounds above −1 point for complete puzzles and −2 for both win conversion and draw defense), and evidence of transfer to L1-long and another opponent. Measure labeling, training and inference cost separately. If the evidence is insufficient, report what remains uncertain and retain the control. A gain over the control is distinct from a win over L1-long.

Keep independent suites sealed through exploratory selection. Per-branch protocols give the development rules and sample sizes. Reaching 60M does not automatically authorize the larger run.

## Local reproduction

From the checkout, use the SSD environment and set the budget explicitly. Each invocation of `fit` prepares any missing blocks, verifies the exact source rows and a sample of teacher predictions, checks the optimizer restart and trains one schedule. Use the same seed at all three budgets. A larger budget requires its immediate predecessor's completed model and pre-decay state. The runner accepts only the three budgets above. Without `--execute` it prints the request and exits.

```sh
export PYTHONPATH="$PWD/../work/v63/deps:$PWD/src:$PWD"
export TMPDIR="$PWD/../work/tmp"
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
P="$PWD/../work/.venv/bin/python"
W="$PWD/../work"
caffeinate -i nice -n 9 "$P" -Bu -m benchmarks.training.v64_scale probe --work "$W" --execute
for budget in 10 30 60
do
  caffeinate -i nice -n 9 "$P" -Bu -m benchmarks.training.v64_scale fit --work "$W" \
    --budget "$budget" --seed 6411 --execute || break
done
```

The short rehearsal uses eight disjoint slices of the first verified training block and a separate 256-position panel. It exercises full 512 and short 288 batches, the 75% split, both optimizers, the new cooldown and serialization. The loaded weights and optimizer must match the saved tensors exactly. Immediately before serialization and immediately after loading, require exact agreement for all logits and values on 256 boards. Require the complete CPU rerun to produce identical model and optimizer tensors in all eight blocks and identical losses and greedy choices. Compare all eight blocks on independently executed GPU trajectories and require each mean-loss channel to agree to 0.002 absolute plus 0.002 relative tolerance. Rehearsal weights are discarded. The two production learning-rate vectors must also agree through the split.

Create `work/v64/STOP` on the SSD to interrupt this runner. A restart verifies the prior specification, source order, complete state and random key. Only fully saved blocks in `progress.json` count toward recovery. `live.json` includes uncommitted steps. The completed model stores the entire learning trajectory and `completed.json` counts only newly computed visits. Exclude inherited updates when adding elapsed compute.


## Restart protocol amendment before the first full fit

The original GPU rehearsal also required all 256 choices to agree **after independent training**. It failed on six boards. The GPU produced different tensors as early as the first block, before saving or restoring anything. We therefore isolated the serialization boundary and added an independent uninterrupted repeat and the stricter CPU test above. On the second GPU rehearsal the saved and restored outputs agreed exactly. After training, six moves differed between restored and uninterrupted fits and five between two uninterrupted fits. Mean absolute per-case loss differences were 0.00973 and 0.01015 nats, respectively. These independent GPU differences are reported as diagnostics. Exact tensor restoration remains mandatory for every production restart. A shared path can reproduce its saved state without promising that two new runs will generate identical weights.
