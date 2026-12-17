# Can a player learn from the final result?

## Multi-opponent self-play at 2M

**Keep the original Echo.** Two independent trials started from the same 2M Echo. Each copy trained on 288 games against the frozen original Echo, CompactReply and Workspace. Each opponent contributed 32 games per round for three rounds. We reserved legal-loss Pawn for testing. Each trial evaluated both versions on the same 64 new openings, playing both colors.

| Outcome seed | Score before | Score after | Change in percentage points | Ordinary top moves after / 32,768 |
| --- | ---: | ---: | ---: | ---: |
| 91231 | 57.81% | 56.64% | −1.17 | 14,538 |
| 91232 | 55.47% | 57.03% | +1.56 | 14,562 |

Combined, the two challengers earned **half a point more across 256 games**, a change of +0.20 percentage points. The 95% interval was −1.95 to +2.34 points, resampling whole opening pairs within each trial. Both copies lost top moves compared with the original 14,572 and both had higher cross-entropy. We replayed all 576 training and 512 evaluation games. None hit the cap. One training start and zero test starts shared a board family with the first 2M training rows.

The players sampled their first ten decisions each, then played greedily. The sole reward was the final game result. Each update changed 32 weights in the final move scorer with a step norm capped at 0.045 and mean policy KL limited to 0.0005 nats on the sampled turns. The three opponents saw different starts. A next comparison could give them identical starts to separate opening effects from opponent differences.

See the [trial data](../../benchmarks/results/v9-3m.json) under `league_2m`. To run the [league](../../benchmarks/selfplay/echo_league.py) with fresh openings, use separate output directories on the data drive. For exact replay, supply the corresponding original 208-history file with `--openings`. The local pilot also excluded archived openings. A fresh run only excludes supplied histories and cannot guarantee separation from pretraining unless checked independently.

```sh
python -m benchmarks.selfplay.echo_league --echo "$ECHO" --compact-reply "$COMPACT_REPLY" --workspace "$WORKSPACE" --pawn "$PAWN" --seed 91231 --out "$TRIAL1"
python -m benchmarks.selfplay.echo_league --echo "$ECHO" --compact-reply "$COMPACT_REPLY" --workspace "$WORKSPACE" --pawn "$PAWN" --seed 91232 --prior-trial "$TRIAL1/openings.json" --out "$TRIAL2"
```

## Single-opponent transfer at two million positions

**One update lost ground, the other gained. We kept the original Echo.** We ran the same kind of small update twice from the same 2M Echo checkpoint. Each copy played 96 training games against frozen CompactReply. It learned from the final result alone. Each copy then faced a different opponent, the 2M legal Pawn control, on 48 reserved starts with both colors. We replayed the same test with unchanged Echo. Those random openings differ from the [main arena](at-2m.md).

| Update seed | Before | After | Change in points per 100 games |
| --- | ---: | ---: | ---: |
| 81151 | 53.13% | 52.08% | −1.04 |
| 81152 | 59.38% | 63.02% | +3.65 |
| Both | 56.25% | 57.55% | +1.30 |

The update changed just 32 final scoring weights. We sampled 1,912 Echo choices across 192 training games. The original scored 61 wins, 94 draws and 37 losses. The updated copies scored 63 wins, 95 draws and 34 losses. All 384 test games passed replay. The [paired interval](../../benchmarks/results/v8-2m.json) for the change spans −1.82 to +4.69 points. We resampled 48 opening pairs within each update seed 20,000 times. This measures opening variability for those two updates. Both share the same pretrained model.

For the next trial, mix frozen opponents, reserve a new opponent and compare with an unchanged copy. Check ordinary moves, endgames and calibration before accepting any game gain. Keep engine labels out of the reward. An inconclusive one-step experiment leaves much larger self-play experiments open.

## Result at 500,000 positions

In this earlier experiment, CompactReply learned from outcomes against frozen Echo.

The 96 training games produced 27 wins, 35 draws and 34 losses for CompactReply, with 950 sampled decisions. The 32-weight update had length 0.025 and mean training KL of 0.000718 nats.

| Greedy player against Echo | Wins | Draws | Losses | Score |
| --- | ---: | ---: | ---: | ---: |
| Original CompactReply | 16 | 31 | 17 | 49.22% |
| After one update | 17 | 28 | 19 | 48.44% |

The move sequence changed in 20 of 64 held-out games, and 11 results changed. Four opening pairs improved, five worsened and 23 kept the same score. All games finished within the cap. The score change was −0.78 percentage points. A 95% interval from resampling whole opening pairs 20,000 times ran from −5.47 to +3.91 points. This small test cannot distinguish a modest gain from a modest loss. **Keep the original player.**

These openings are independent of the update split. Related positions may still occur in pretraining. One pretraining seed, one opponent and mostly random openings leave general playing strength uncertain. A larger test should use fresh evaluation openings, different frozen opponents and a second training seed.

## Replication with seed 55092

We restarted from the same two 500k checkpoints with fresh games and no tuning. Across both sets of 80 openings, 15 first-move pairs repeated, including two shared by the evaluation sets. No three-ply prefixes or eight-ply starting boards repeated.

The new 96 training games yielded 957 sampled choices. The greedy score against Echo went from 47.66% (15 wins, 31 draws, 18 losses) to 48.44% (15 wins, 32 draws, 17 losses). The change was +0.78 percentage points, with a paired 95% interval from −3.91 to +6.25. The two runs changed the combined score by exactly zero. Neither update was promoted.

## How the 500k experiment works

1. Generate 80 fresh openings with eight uniformly sampled legal half-moves each. Each starts with a different first pair of moves. Reserve the last 32 openings before learning. Play both sides of every opening.
2. On the 48 training openings, each model samples its first ten moves from its own probabilities. After that, both choose their highest-scoring move. A win earns CompactReply +1, a draw 0 and a loss −1. Discard any game still unfinished at 240 model half-moves. The referee claims available draws, and model promotions use queens.
3. For each sampled CompactReply choice, subtract the probability-weighted average move features from the chosen move’s 32 features. Multiply by the final reward. Sum within each game and average across completed games. This is the REINFORCE gradient for the last linear scorer during the sampled phase, with the greedy continuation fixed to the original player.
4. Take one step in a separate in-memory copy. Cap its length at 0.1 and halve it until the original and new policies differ by at most 0.001 nats of average KL divergence on the sampled training turns. This limits movement on those turns. It gives no guarantee on unseen positions.
5. Play both versions greedily against the same frozen Echo on the reserved 32 openings, once per color. Compare scores, including half a point for each draw. The script saves a report and leaves both checkpoints untouched.

## Reproduce on an Apple silicon Mac

From the project root with the package installed and the two 500k weights available, run

```sh
python -m benchmarks.selfplay.outcome_pilot \
  --anchor weights/compact-reply.safetensors \
  --peer weights/echo.safetensors \
  --seed 55091 --out outcome.json
```

The [pilot](../../benchmarks/selfplay/outcome_pilot.py) runs on the CPU. Use a new report path on each run.

[Back to results](../README.md#results)
