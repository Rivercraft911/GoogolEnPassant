# Can a second look improve EchoWorkspace?

Two questions drive this experiment. Can a bigger teacher improve a tiny student with more examples? Can a student then make a better choice by comparing its two favorite moves?

## The students

[EchoWorkspace](../models/echo-workspace.md) has **470,494 parameters**. Both new variants add 512, for **471,006** each. Pawn has 942,057. We count every inference weight, including the frozen board encoder and value head. The student can still add 22 weights and remain strictly under half.

1. **Distill.** The released Pawn model scores only legal moves on training boards. The student learns a mixture of 75% teacher probabilities and 25% original targets. At inference the student plays alone.
2. **Pick two.** Freeze the distilled scorer and select its top two legal moves. Build a 256-component vector for each. The control uses the first board read and the two endpoints. [Duel](../../src/gep/models/duel.py) uses the difference between the candidates to query eight shared slots, then reads the board again. Both routes reuse existing weights and require no search.
3. **Adjust the gap.** Compute a gate from the candidates’ average, then score their difference. Add half that correction to one move and subtract half from the other. Reversing the candidates reverses the sign. All other scores stay fixed. A forced move bypasses the adjustment.

We train both 512-weight comparators on the same boards again, with the teacher mixture restricted to the pair. Weight the loss by the pair’s total probability, so that two poor candidates have little influence. Each comparator gets an extra training pass. The first-read control isolates the contribution of rereading.

## Fixed comparison

Seeds 701, 702 and 703 each initialize EchoWorkspace independently. Pretraining uses the same 500k shards, each with its own seeded order, 1,024 boards per update, 500 warmup steps and the original 10M-position schedule. Pause for comparisons at 500k and 1M.

For each completed shard we select 65,536 distinct training boards after skipping 16,384 in a permutation seeded with 171201 plus the shard index. This keeps the [earlier pilot](hard-puzzles.md) out of the new post-training selection. The two checkpoints share the first shard. We reshuffle the selected rows with seed 171212. Replay and teacher training update the same 34,664 scorer parameters for 512 or 1,024 batches of 128, using the pilot optimizer. The pair modules use Adam decaying from 0.003 to 0.0003, with gradient norm clipped at 1.

The public puzzles helped motivate the design. All fits use ordinary training boards or the separate self-play pilot. The blind set remains unopened. The teacher trained on 180M positions, so its students belong in a separate comparison from models trained with equal data.

## Results

**Hard puzzles solved out of 3,778**

| Seed · boards | Original | Replay | Distilled | First read | Latent read |
| --- | ---: | ---: | ---: | ---: | ---: |
| 701 · 500k | 594 | 641 | 652 | 638 | 651 |
| 702 · 500k | 484 | 576 | 585 | 584 | 580 |
| 701 · 1M | 762 | 783 | 777 | 787 | 768 |

Both comparison models start from the distilled checkpoint. Here is the full breakdown at 1M for seed 701.

| Player | 1600+ | 2000+ | All lines | Ordinary agreement | Cross-entropy ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 762 | 220 | 4,547 | 42.09% | 1.9563 |
| Replay | 783 | 230 | 4,580 | 42.94% | 1.9258 |
| Distilled | 777 | 225 | 4,596 | 43.31% | 1.9200 |
| First read | 787 | 228 | 4,616 | 43.32% | 1.9198 |
| Latent read | 768 | 224 | 4,544 | 43.18% | 1.9201 |

These are interim results. Multiple checkpoints of one model share training history. All comparisons use fixed final steps.

Hard counts cover all 3,778 public lines rated at least 1600. Released Pawn solves 1,812. The 2000+ subset has 1,855 lines. A line counts only if every required move is correct, with alternative final mates accepted. Ordinary agreement uses all 32,768 development boards, counting ties for the top evaluation. Cross-entropy measures how closely the distribution matches the original targets. Lower is better.

**Keep the original scorer while replication continues.** At 500k, the teacher added 11 and 9 hard lines over replay in seeds 701 and 702. At 1M it trailed by 6 on seed 701. These differences are each about one paired standard error or less. The teacher added 83, 101 and 121 correct ordinary moves, respectively, and lowered cross-entropy in all three comparisons. The first-read comparator led on hard puzzles at 1M by four over replay, a small margin.

At 1M the latent read changed 308 decisions across hard lines compared with the distilled student. It corrected 98 decisions and spoiled 107. It gained 32 complete lines and lost 41. This result tests a specific frozen representation and a small learned output layer. It leaves open whether the earlier layers could learn better features if trained jointly with a future-reply objective.

The initial 500k baseline matched every archived solve flag. Independent CPU inference matched the evaluation pipeline on all 864 choices checked across the three distilled variants, using 96 hard decisions per completed checkpoint where the latent and unadjusted moves differed.

See the [paired counts, checkpoint hashes and controls](../../benchmarks/results/v12-duel.json). Paired standard errors describe variation across individual items for fixed weights. They exclude training variability and may be optimistic when positions are related.

## What self-play can teach

We forced either the first or second choice at the student's first turn. Both branches used the same opponent, opening, student color and random draws for later moves. The 500k student faced itself, Echo and CompactReply. Each model had the same original seed and training shard. We sampled replies through ply 20 after the opening, then played greedily. Games that hit the 240-ply cap give no preference. Equal scores give no preference either.

- **Original games.** Across 16 openings and both colors, the first move scored better in 23 comparisons, the runner-up in 36, with 37 ties. All 192 games finished naturally. Different opponents favored opposite moves in 11 of the 17 positions where at least two opponents produced an informative result.
- **One small update.** The first eight openings supplied 29 informative pairs from just 17 distinct decision boards. The [preference learner](../../benchmarks/selfplay/selfplay_preference.py) changed 32 existing weights and limited the mean policy divergence to 0.0005. On the other eight openings, preference loss fell from 0.82557 to 0.81675. None of the 48 held-out moves changed. Simply softening the original logits achieved about 63% of this improvement in an exploratory control.
- **Repeat games.** Keep each opening, opponent, color and pair fixed. Changing only the continuation after the first decision produced a different ending score in 133 of 192 games. Across the 96 comparisons, 37 had a strict preference twice. Of these, 24 reversed and 13 agreed. Of the remaining 59, 48 tied in one run and 11 tied twice. All 384 trajectories passed replay checks. The new streams even flipped the aggregate outcome from 23–36 to 37–26 in favor of the first move. For now, retain the original weights and measure the stability of each preference across multiple continuations before using it for further learning.

These comparisons share openings, colors and rivals. They describe the reliability of the labels. They cannot establish a playing-strength gain.

## Run the comparison

Use matching checkpoints and training shards. For 500k, omit the second shard. Each output directory should be new. The standalone script recomputes board features. The scaled jobs reused identical frozen features on disk.

```sh
python -m benchmarks.training.duel_trial --base "$WORKSPACE" --teacher "$PAWN" \
  --shards "$PART00" "$PART01" --out "$RUN"
python -m benchmarks.evaluation.duel_eval --base "$WORKSPACE" --out "$RUN" \
  --dev "$DEV" --puzzles "$PUZZLES" --reference "$REFERENCE"
gep-play --arch duel --base "$RUN/latent/model.safetensors" --fen "$FEN"
gep-play --arch duel-flat --base "$RUN/flat/model.safetensors" --fen "$FEN"
```

Use `--smoke` on the training command for a 16-row CPU test per shard. Checkpoint and evaluation scripts require the same MLX environment as [the main experiment](../training/scaling.md).

For the separate outcome-only pilot use the original 500k checkpoints. Keep games, hidden vectors, preference updates and model weights outside the repository.

```sh
python -m benchmarks.selfplay.paired_selfplay --echo-workspace "$STUDENT" \
  --echo "$ECHO" --compact-reply "$COMPACT_REPLY" --out "$GAMES"
python -m benchmarks.selfplay.verify_paired_selfplay "$GAMES"
python -m benchmarks.selfplay.selfplay_preference --base "$STUDENT" --data "$GAMES" --out "$FIT"
python -m benchmarks.selfplay.paired_selfplay --echo-workspace "$STUDENT" \
  --echo "$ECHO" --compact-reply "$COMPACT_REPLY" --out "$REPEAT" --continuation-seed 12503
python -m benchmarks.selfplay.compare_continuations "$GAMES" "$REPEAT"
```

[Back to results](../README.md#results)
