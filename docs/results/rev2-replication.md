# Testing the 5M shortlist at 10M

[Selection rule](../training/rev2-live.md#choosing-a-common-recipe-at-10m) · [5M screen](rev2-sweep.md) · [Replay](../training/rev2-play.md) · [Separate confirmation](../training/rev2-confirmation.md)

**Take ordinary Echo with the 80/20 blend to confirmation at both sizes.** It scored 61.20% against matched archive training at Blunder and 59.51% at Book. The extra 28 weights lost both Blunder comparisons against that blend and won both Book comparisons. The [shared analysis](../../benchmarks/results/v63-replication.json) put depth at 50.26% (48.29–51.98%) against blend. It missed both the direction and uncertainty requirements. Blunder also converted fewer winning endgames with depth.

The trial compares three recipes. **Archive** is the original two-pass Echo. **Blend** keeps Echo and uses 80% L1-long policy probabilities and 20% archive policy probabilities. **Depth** adds learned connections from earlier block inputs to the blend. All use the archive value target. Each selects the highest-scoring legal move in one forward pass. None examines successor boards at inference.

Each fit used 10M ordinary positions, batch 512, 256 warmup steps, BF16 and 19,540 Muon updates. Each matchup covers both colors on 96 reserved development starts with two new training seeds. The starts include 48 realistic, 16 balanced and 32 chaotic openings across 50 four-ply families. Intervals resample families and keep both seeds and colors together. They measure opening uncertainty for these fitted players. Model size and training backend change together across sizes.

## Book

**Depth scored 61.98% against archive training.** Against the same blend with ordinary Echo it scored 52.99%. Both seeds favored depth, but that second interval includes 50%. These are development results. The three-seed promotion test uses other players and openings.

[10M results and identities](../../benchmarks/results/v63-short-book-final.json) · [1M snapshot](../../benchmarks/results/v63-short-book-1m-final.json) · [5M snapshot](../../benchmarks/results/v63-short-book-5m-final.json) · [Paired depth vs archive checks](../../benchmarks/results/v63-short-book-depth_mix-vs-archive.json)

| First player vs second | Seed 6371 | Seed 6372 | Pooled | 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Blend vs archive | 60.42% | 58.59% | 59.51% | 55.80–62.64% |
| Depth vs archive | 62.76% | 61.20% | 61.98% | 58.54–65.56% |
| Depth vs blend | 54.95% | 51.04% | 52.99% | 49.66–56.16% |

Each player also faced three fixed opponents. The last column gives the paired change in match points relative to the blend with a 95% interval. The engine played with a very small search budget of 64 requested nodes per move. All 4,608 final games finished.

| Opponent | Archive | Blend | Depth | Depth minus blend, pp |
| --- | ---: | ---: | ---: | ---: |
| Released Pawn | 40.76% | 49.22% | 50.65% | +1.43 (−2.59 to +6.25) |
| L1-long | 21.61% | 29.82% | 35.03% | +5.21 (+0.49 to +9.31) |
| Stockfish 19 at 64 nodes | 55.21% | 67.58% | 66.93% | −0.65 (−5.18 to +3.24) |

The gain against L1-long mainly came from fewer losses. Depth won 39, drew 191 and lost 154. Blend won 36, drew 157 and lost 191. The score against Pawn remains consistent with either player being stronger. These measurements give no rating.

| Player | Weights | Archive loss ↓ | Puzzle lines | Wins converted | Draws saved |
| --- | ---: | ---: | ---: | ---: | ---: |
| Archive | 982,214 | 1.6316 | 66.54% | 64.84% | 100% |
| Blend | 982,214 | 1.5459 | 73.25% | 79.30% | 100% |
| Depth | 982,242 | 1.5350 | 73.62% | 77.54% | 100% |

The ordinary panel has 8,192 positions. The familiar panels cover 10,000 complete puzzle lines and 256 winning and 256 drawn four-piece starts. Relative to archive, depth gained 7.09 percentage points on lines and 12.70 on conversions. Relative to blend it gained 0.38 points on lines (−0.06 to +0.81) and gave up 1.76 on conversion (−5.86 to +2.34). The conversion loss came from one seed. The other tied. Finishing strength still warrants a separate check.

All six fits used one B200 at a time. Four controls took 2,032 seconds and two challengers took 1,181 seconds across the two fleet windows. Together those windows metered $6.93, excluding previous data creation and pilots. The first fit of each rental paid for cold startup. The second depth fit took 508 seconds against 472 seconds for the second blend fit.

### Did Book improve after 5M?

**Yes, and the archive player made up ground.** Depth scored 69.01% against archive at 5M and 61.98% at 10M. The paired change was −7.03 percentage points (95% interval −11.21 to −3.09). To see how much each player improved, we added a [separate test](../training/rev2-play.md#is-the-archive-player-catching-up) after seeing that change. Each 10M player faced its own 5M checkpoint. Both checkpoints also faced two fixed opponents.

| Player | 10M vs own 5M | Pawn, 5M → 10M | Change, pp | L1-long, 5M → 10M | Change, pp |
| --- | ---: | ---: | ---: | ---: | ---: |
| Archive | 64.19% (61.20–66.87) | 23.31 → 40.76% | +17.45 (13.26–22.56) | 13.80 → 21.61% | +7.81 (4.29–11.52) |
| Blend | 60.03% (56.72–64.35) | 42.97 → 49.22% | +6.25 (0.80–11.85) | 25.00 → 29.82% | +4.82 (0.29–9.05) |
| Depth | 59.64% (56.05–63.16) | 40.10 → 50.65% | +10.55 (5.40–15.52) | 26.30 → 35.03% | +8.72 (5.38–11.51) |

Both seeds improved in every direct comparison with their own earlier weights. The archive player had the largest gain against Pawn. Depth closed some of the gap to L1-long, leaving it 14.97 points short of an even match. These are snapshots of a single 10M schedule, including its late learning-rate decay. They give no estimate of how much another doubling would buy.

The [checkpoint report](../../benchmarks/results/v63-growth-book.json) adds 1,152 direct games and 2,304 games against the same opponents at 5M. Each comparison uses 384 games with 95% intervals grouped by opening family. Only the original 10M results enter the recipe decision.

## Blunder

All six fits ran locally on Metal. The ordinary blend earned 134 wins, 202 draws and 48 losses against archive training. The two seeds had different records but earned the same score. Depth's score against blend fell from 53.65% at 1M to 48.96% at 5M and 47.53% at 10M.

[10M results and identities](../../benchmarks/results/v63-short-blunder-final.json) · [1M snapshot](../../benchmarks/results/v63-short-blunder-1m-final.json) · [5M snapshot](../../benchmarks/results/v63-short-blunder-5m-final.json) · [Paired depth vs archive checks](../../benchmarks/results/v63-short-blunder-depth_mix-vs-archive.json)

| First player vs second | Seed 6361 | Seed 6362 | Pooled | 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Blend vs archive | 61.20% | 61.20% | 61.20% | 57.68–64.97% |
| Depth vs archive | 61.72% | 60.16% | 60.94% | 58.84–62.94% |
| Depth vs blend | 46.61% | 48.44% | 47.53% | 44.64–50.49% |

| Opponent | Archive | Blend | Depth | Depth minus blend, pp |
| --- | ---: | ---: | ---: | ---: |
| Released Pawn | 29.30% | 40.76% | 43.62% | +2.86 (−3.35 to +9.55) |
| L1-long | 16.67% | 24.87% | 26.43% | +1.56 (−3.22 to +6.39) |
| Stockfish 19 at 64 nodes | 51.43% | 58.59% | 57.94% | −0.65 (−4.65 to +3.20) |

All 4,608 games finished. Both sizes showed some improvement against L1-long with depth. Pooling the same opening families across sizes gave +3.39 points (−0.27 to +6.97). This transfer result leaves room for a future Book-specific test. It did not resolve the split in the direct comparison.

| Player | Weights | Archive loss ↓ | Puzzle lines | Wins converted | Draws saved |
| --- | ---: | ---: | ---: | ---: | ---: |
| Archive | 469,142 | 1.6830 | 62.41% | 60.35% | 100% |
| Blend | 469,142 | 1.6037 | 69.55% | 76.17% | 100% |
| Depth | 469,170 | 1.6006 | 69.68% | 68.16% | 100% |

Depth gained 0.14 points on complete puzzle lines (−0.33 to +0.61) and lost 8.01 points on conversions (−12.70 to −3.32) relative to blend. The conversion loss appeared at both seeds. Against archive, the blend improved by 7.14 points on puzzles and 15.82 on conversion. These familiar tests give a reason to prefer blend before the three new seed pairs and independent cases.

### Did Blunder improve after 5M?

| Recipe | 10M against its own 5M | Pawn at 5M → 10M | Change, pp | L1-long at 5M → 10M | Change, pp |
| --- | ---: | ---: | ---: | ---: | ---: |
| Archive | 63.41% (60.37–66.41) | 21.61 → 29.30% | +7.68 (3.00–12.95) | 13.28 → 16.67% | +3.39 (0.58–6.25) |
| Blend | 58.20% (55.56–60.64) | 35.16 → 40.76% | +5.60 (1.67–9.14) | 20.05 → 24.87% | +4.82 (1.30–8.68) |
| Depth | 56.38% (52.26–60.57) | 31.12 → 43.62% | +12.50 (7.66–17.86) | 19.66 → 26.43% | +6.77 (2.20–11.44) |

All six fits improved against their own earlier weights. Blunder and Book each gained 4.82 points against L1-long using the blend. The [Blunder checkpoint report](../../benchmarks/results/v63-growth-blunder.json) uses the same design as Book. The six head-to-head comparisons show that learning continued through the second half of this schedule. They cannot separate the effect of fresh examples from extra optimization and learning-rate decay.
