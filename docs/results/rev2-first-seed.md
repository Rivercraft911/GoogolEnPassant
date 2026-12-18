# V61 checkpoint · 17 December 2026

**The 5M Blunder learned faster per training position.** Using L1-long for 80% of the policy target earned 59.2% against a matched archive player and 63.3% against an older 10M player. It still scored only 27.9% against L1-long. The strongest evidence is for better training labels. We have yet to establish which mixture scales best.

[Measurements](../../benchmarks/results/v61-first-seed.json) · [1M tests](rev2-development.md) · [Outcome experiments](rev2-consequences.md) · [Trial design](../training/rev2.md)

## What changed today

Earlier [Echo 2 work](echo2-speed.md) already used the 80/20 blend. The new experiment isolates the effect of the teacher from the network, optimizer and schedule. At 1M, across two seeds, the blend scored 64.4% against archive training and full policy distillation scored 65.5%. Reassigning L1’s probabilities among unscored moves while keeping the same total mass and entropy scored only 36.0% against the intact blend. That points to useful information about *which* alternatives deserve attention.

The architecture comparisons gave little reason to spend extra inference time or parameters. We kept the two-pass Echo with 469,142 weights. All players make one forward call per decision and pick the top legal move. No opponent, search or tablebase is available to them.

At the pause, three of eight 5M fits were complete. All three used seed 6131, the same initial weights, 5M boards in the same order, 9,770 updates, batch 512 and 256 warmup steps. The value head always used the best archive evaluation. The target below refers to the policy alone.

| Policy target | vs matched archive | vs older 10M Blunder | vs L1-long | Public lines / 10,000 | Wins converted / 256 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Archive | — | Untested | 16.2% | 5,829 | 141 |
| 80% L1, 20% archive | 59.2% | 63.3% | **27.9%** | 6,649 | **182** |
| 100% L1 | **67.6%** | 60.0% | 23.2% | **6,704** | 162 |

The 10M opponent is a V27 checkpoint from seed 2701 with a different order. It is a useful comparison at twice the training positions. The released Blunder trained on 61M and solved 6,879 lines. None of the 5M results establish a win against that release.

## How much can we trust the scores?

We replayed all 2,048 games in eight matchups. Each matchup used 128 development openings with both colors. All games finished. Scores count draws as half a point. The 95% intervals resample whole openings 20,000 times. They describe uncertainty over starts with these players fixed. A second training seed can still change the ranking.

| Player vs opponent | Wins | Draws | Losses | Points | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Blend vs archive | 86 | 131 | 39 | 59.2% | 55.3–63.1% |
| Full vs archive | 120 | 106 | 30 | 67.6% | 63.1–71.9% |
| Full vs blend | 80 | 117 | 59 | 54.1% | 49.8–58.2% |
| Blend vs older 10M | 98 | 128 | 30 | 63.3% | 59.6–67.0% |
| Full vs older 10M | 102 | 103 | 51 | 60.0% | 55.7–64.3% |
| Archive vs L1 | 7 | 69 | 180 | 16.2% | 13.1–19.5% |
| Blend vs L1 | 21 | 101 | 134 | 27.9% | 24.0–31.8% |
| Full vs L1 | 16 | 87 | 153 | 23.2% | 19.5–27.1% |

Both students improved against L1 relative to archive training. The blend gained 11.7 percentage points on the same starts (95% interval +6.4 to +16.8). Its 4.7-point lead over full distillation against L1 is still uncertain (−1.2 to +10.5). The two students also differed by just 0.0004 nats of move loss on 8,192 ordinary boards. Strong performance against one opponent gives an incomplete picture.

### Did odd openings decide it?

The blend scored 59.8% against archive on starts after eight random plies and 58.6% on starts from the frozen opening policy. Full distillation scored 69.5% and 65.6% respectively.

As an extra check we excluded all 43 openings that exceeded 150 centipawns or had a forced mate at **either** offline analysis budget. On the remaining 85 pairs, the blend scored **59.1%** (54.1–64.1) and full distillation **65.3%** (60.0–70.6) against archive. The result survives this filter. These familiar games are separate from the new [realistic, balanced and chaotic suites](../datasets/opening-suites.md), which remain reserved for later tests.

### Longer tactical lines and endgames

On public puzzles, the blend solved 1,253 lines the archive player missed and missed 433 it solved. The net gain of 820 includes 296 more solutions requiring at least three decisions by the solver.

| Solver decisions | Cases | Archive | Blend | Full |
| --- | ---: | ---: | ---: | ---: |
| One | 1,936 | 88.9% | 95.6% | 96.1% |
| Two | 4,326 | 64.0% | 73.1% | 74.2% |
| Three or more | 3,738 | 35.9% | 43.8% | 43.7% |
| Four or more, a subset | 975 | 26.1% | 31.4% | 30.5% |

These lines test a series of decisions with the reference replies supplied. They cannot show how many moves ahead the network plans.

On the V60 development endgames, the blend converted 73 wins that archive missed and lost 32 conversions. That is a paired gain of 16.0 percentage points (+8.6 to +23.8). Conversion improved in both groups, from 71 to 95 of 128 in knight versus pawn and from 70 to 87 of 128 in bishop and pawn versus king. All three players held all 256 draws, so the panel cannot distinguish their defense.

**Finishing a promotion is the clearest weakness.** Of the blend’s 74 missed wins, 62 came in games where it promoted to a queen. Of 52 stalemates, 47 followed a promotion. Rewinding the final move showed that 51 of the 52 still had an available winning alternative, but only two offered immediate mate. The check used Syzygy win/draw/loss with immediate draw claims and the same queen-only promotion restriction. Syzygy assumes a fresh fifty-move clock. It was used only to review saved games.

A useful follow-up is to teach the difference between a quiet winning move and a stalemate after promotion, then measure full conversion on fresh positions. Use independent training games and keep every position in this diagnostic out of that training set.

## How do they play against Stockfish?

We later added [Stockfish 19 at two node budgets](../training/rev2.md#additional-stockfish-comparison). These are development games. Each cell covers both colors of the same 128 familiar starts. Only Stockfish searched. We replayed all 3,072 game records to verify the moves, seats and results. Six games reached the 320-ply limit after the opening. The ranges below count them first as losses and then as wins. [Game counts, intervals and settings](../../benchmarks/results/v61-stockfish.json)

| Player | Weights | Training positions | 64 nodes | 1,024 nodes |
| --- | ---: | ---: | ---: | ---: |
| Archive | 469,142 | 5M | 49.6% | 19.1% |
| 80% L1, 20% archive | 469,142 | 5M | 58.8% | 25.2–25.6% |
| 100% L1 policy | 469,142 | 5M | 60.0% | 23.8–24.6% |
| Released Blunder | 469,142 | 61M | 60.9% | 27.5–27.9% |
| Released Book | 982,214 | 30M | 64.3% | 32.4% |
| L1-long | 981,889 | Unknown here | 80.3% | 47.3–48.0% |

The blend gained 9.2 percentage points over archive training at 64 nodes (paired 95% interval +4.3 to +14.1). At 1,024 nodes the gain was 6.1–6.4 points (+0.8 to +11.5). We resampled whole openings 20,000 times with both colors and both players together, allowing the worst and best possible finishes in the capped games. The blend and pure L1 policy were indistinguishable within uncertainty at both budgets. This is still only one 5M seed. The releases have different training histories. Neither test measures unrestricted engine strength.

## Cost and what remains

The 5M labels cost about 15 minutes of teacher inference once. Recorded optimizer time was 23.6 minutes for archive, 19.1 for the blend and 27.5 for full distillation. Power limits and concurrent work changed during the fits. The blend resumed at 3M, and the timings count completed shards only. They cannot establish a speed difference between these identical networks.

At equal elapsed time with the entire teacher cost charged to one fit, interpolated ordinary loss slightly favored archive training. Sharing labels across six fits reversed that comparison. This is a reason to reuse labels and measure the actual cost of scaling.

Ten million training boards passed the input and overlap checks. A separate CPU implementation agreed with the cached top move on all 5,120 sampled boards. In that 10M set, the archive scored 2.01 of 29.76 legal moves on average. L1 assigned 47.0% of its probability to the rest. We also reserved 32,768 self-play positions from separate games for the disagreement study.

No recipe was locked. The teacher taper, the other training seed and all fresh 10M confirmation games remain open. Blunder and Book must each earn at least 55% with a lower 95% bound above 50%, win a majority of training-seed comparisons and stay within the [tactical and endgame limits](../training/rev2.md#what-qualifies). Keep the releases unchanged and cloud spending on hold.
