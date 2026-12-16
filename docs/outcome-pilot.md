# Can a player learn from the final result?

We tried one small reinforcement learning update. The starting players had already seen 500,000 engine-evaluated boards each. This update used only outcomes from new games between CompactReply and a frozen Echo. It never consulted an engine, tactics file or opening book.

## Result at 500,000 positions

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

## How the signal works

1. Generate 80 fresh openings with eight uniformly sampled legal half-moves each. Each starts with a different first pair of moves. Reserve the last 32 openings before learning. Play both sides of every opening.
2. On the 48 training openings, each model samples its first ten moves from its own probabilities. After that, both choose their highest-scoring move. A win earns CompactReply +1, a draw 0 and a loss −1. Discard any game still unfinished at 240 model half-moves. The referee claims available draws, and model promotions use queens.
3. For each sampled CompactReply choice, subtract the probability-weighted average move features from the chosen move’s 32 features. Multiply by the final reward. Sum within each game and average across completed games. This is the REINFORCE gradient for the last linear scorer during the sampled phase, with the greedy continuation fixed to the original player.
4. Take one step in a separate in-memory copy. Cap its length at 0.1 and halve it until the original and new policies differ by at most 0.001 nats of average KL divergence on the sampled training turns. This limits movement on those turns. It gives no guarantee on unseen positions.
5. Play both versions greedily against the same frozen Echo on the reserved 32 openings, once per color. Compare scores, including half a point for each draw. The script saves a report and leaves both checkpoints untouched.

## Reproduce on an Apple silicon Mac

From the project root with the package installed and the two 500k weights available, run

```sh
python benchmarks/outcome_pilot.py \
  --anchor weights/compact-reply.safetensors \
  --peer weights/echo.safetensors \
  --seed 55091 --out outcome.json
```

The [pilot](../benchmarks/outcome_pilot.py) runs on the CPU. Use a new report path on each run.
