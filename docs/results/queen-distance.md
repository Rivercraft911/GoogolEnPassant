# Can a tiny player learn to finish in fewer moves?

Blunder converted **108 of 128** winning pawn endings on average after learning which queen moves force mate fastest. Matched ordinary replay converted 98.5, win/draw/loss training converted 101 and the frozen release converted 102. The same update improved Book’s move choices on queen endings without improving its conversion rate. In ordinary games Blunder scored 52.3% against the WDL control and 50.4% against ordinary replay.

## What the teacher knew

The [precommitted trial](../training/queen-distance.md) uses chess rules to solve KQvK, with optimal attack and the longest legal defense. Retrograde analysis found 43,241 winning states among 46,137 legal states after square symmetries. Its win/draw classification agreed with local Syzygy throughout. The longest forced mate was 20 plies, including the defender’s turn.

Each fit used 4,096 visits, including 512 queen-ending positions in the experimental arms, 128 Adam steps and the frozen parent's policy anchor. On those 512 boards an average of 26.12 moves kept the win, but only 2.73 matched the shortest forced mate. The sparse control picked that same number of winning moves at random on each board. All arms used two orders of the same positions, starting from the same released checkpoint per size. Blunder kept 469,142 weights and Book 982,214. Both played one greedy forward call per decision.

## Where the extra information helped

The positions in the training, move test and conversion sets were disjoint by placement family. The move test included 256 new KQvK boards, half with a legal stalemate. The conversion games started before promotion against a seeded tablebase defender. All players saved every drawn start, 64 in KPvK and 32 in KBPvK. All games reached a result.

| Size and target | Shortest-mate move / 256 | Gives up win / 256 | KPvK wins / 128 | KBPvK wins / 64 |
| --- | ---: | ---: | ---: | ---: |
| Blunder, frozen | 159 | 62 | 102 | 44 |
| Blunder, ordinary | 159 | 62 | 98.5 | 40.5 |
| Blunder, WDL | 190.5 | 36.5 | 101 | 43 |
| Blunder, random winning subset | 188 | 29 | 99.5 | 45 |
| Blunder, distance | **197** | 34.5 | **108** | 44.5 |
| Book, frozen | 211 | 16 | 91 | 47 |
| Book, ordinary | 210 | 18 | 93 | 47 |
| Book, WDL | 213.5 | 10 | 94 | 47 |
| Book, random winning subset | 216 | 8.5 | 93.5 | 44 |
| Book, distance | **220** | 11.5 | 92 | 47.5 |

The two distance-trained Blunders converted 110 and 106 KPvK wins. Against ordinary replay, their mean paired gain was **7.42 percentage points** (95% interval +0.39 to +14.45). Against WDL the gain was +5.47 points (−0.39 to +11.33), against equally sparse winning targets +6.64 (−0.78 to +14.06) and against the parent +4.69 (−1.95 to +11.33). The interval resamples starts after averaging the two orders. The four comparisons share these starts and were not adjusted for multiple comparisons. For Book the paired change against WDL was −1.56 points (−7.81 to +4.69).

There is evidence that the labels affected decisions several moves from mate. Across the two orders, Blunder and its WDL controls both preserved the win on 433 of 512 paired move-test decisions. Distance training chose a shorter forced finish on 16 and a longer one on three. All 16 shorter choices came from roots with at least five plies left under best play. Book chose a shorter finish on 14 and a longer one on zero of its 489 common winning decisions. These counts reuse the same 256 boards across shuffles.

In Blunder's 128 winning KPvK games, WDL training averaged 14 stalemates and 13 repetitions. Distance training reduced these to 10.5 and 9.5. The defender preserved WDL with reproducible tie breaks and did not deliberately maximize mate length. The primary result measures conversion against that defender. Between 17 and 18 of Blunder’s 288 games per distance shuffle visited a training placement family after promotion, and both Book shuffles did so in 17 games. These short endgames can transpose even from distinct roots.

## Ordinary play

Blunder cleared the locked rule for ordinary games. In its two orders it beat both WDL and ordinary replay on KPvK conversions, exceeded the four-point mean margin against both, and held all draws. Book missed that rule. All 1,152 Blunder screen games finished. Each matchup used the same 96 openings and both colors at both shuffles.

| Distance-trained Blunder vs | Wins | Draws | Losses | Points | Four-ply family 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary replay | 97 | 193 | 94 | 50.4% | 47.1–53.6% |
| WDL training | 103 | 196 | 85 | 52.3% | 50.4–54.1% |
| Frozen Blunder | 95 | 198 | 91 | 50.5% | 46.5–54.4% |

The ordinary book distinguishes the two endgame recipes. It leaves the comparison with the released player and the standard update uncertain. All intervals use the same 49 four-ply opening families and condition on the fitted players.

## Did the released parents see any of the starts?

A post-trial [input audit](../../benchmarks/reporting/queen_history.py) reconstructed the original 30M and 61M training prefixes. Of the 128 primary conversion roots, Blunder had seen three exact mover-oriented inputs and 14 placement families. Book had seen two exact inputs and seven families. Family matching also considers file reflection and swapping sides with rank reflection, plus all square symmetries for pawnless inputs. This check uses the full 64 squares for each match.

On the 114 primary root families absent from Blunder pretraining, the paired distance gain remained +8.33 points against ordinary (95% interval +0.88 to +16.23) and +5.26 against WDL (−0.89 to +11.84). Book’s change against ordinary on its remaining 121 roots was −1.65 points (−8.26 to +4.55). This exploratory recheck was outside the locked advancement rule. Later games can still reach positions in pretraining.

The [protocol and commands](../training/queen-distance.md) reproduce the local fits, conversion grades and ordinary screen. [Trial measurements](../../benchmarks/results/v63-queen-distance.json)
