# Which wins can Book actually finish?

**Book secured 57.08% of fresh queen endings against every legal defense,
up from 49.17% for its frozen parents.** The paired change was +7.91
percentage points (95% interval +6.54 to +9.25). Shortest-mate training
reached 44.46%. Book's lead over that control was +12.62 points (+11.21 to
+14.06), with gains of 15.92 and 9.33 points for the two independent fits.

**Keep the original Book for general play.** The update failed the transfer
rule, converted fewer bishop-and-pawn wins and showed no clear advantage
in ordinary games.

[Locked design and reproduction](../training/v64-queen.md) ·
[Measurements](../../benchmarks/results/v64-queen.json) ·
[Earlier shortest-mate trial](queen-distance.md)

## Guarantees against the strongest defense

The first two score columns cover all 144,508 legal queen placements with
the attacking side to move, retaining rotations and reflections. They include
training examples. The last column uses 2,048 fresh starts
from different placement families. Scores average the same starts across two
10M Book parents. A win means the actual greedy player mates against **every**
legal defense from a fresh position.

| Training target | Full set after round 1 | Full set after round 2 | Fresh starts after round 2 |
| --- | ---: | ---: | ---: |
| Original weights | 49.64% | 49.64% | 49.17% |
| Ordinary replay | 48.68% | 46.15% | 46.07% |
| Preserve the win | 48.83% | 46.74% | 46.31% |
| Shortest mate | 48.37% | 44.74% | 44.46% |
| Random winning subset | 50.44% | 44.21% | 43.70% |
| Finish with frozen Book | 49.51% | 57.19% | **57.08%** |

The first round had little net effect. We recomputed which positions each
updated Book could finish, trained on a fresh set of repairable errors, and
solved each updated policy again. The second round cleared the specified
queen test. We did not include a second update with stale labels, so this
experiment cannot isolate the benefit of refreshing them.

Some fresh starts can lead to previously trained positions. In an exploratory
check, 1,037 of 2,048 roots could never reach a training family from the
corresponding fit, under any defense, with the original, shortest-mate or
continuation policies. The continuation player secured 81.44% there, the
original 79.22% and shortest mate 74.54%. These easier roots were selected
using the fitted policies.

## Does the gain carry into pawn endings?

We played 12,288 games from 1,024 fresh pawn starts with 12 players.
The defending king preserved the Syzygy result with reproducible tie breaks.
A conversion requires finishing the game. These scores cannot be compared
directly to the all-defenses guarantee on queen starts.

| Target | KPvK wins converted | KBPvK wins converted |
| --- | ---: | ---: |
| Original weights | 86.04% | 72.27% |
| Ordinary replay | 84.77% | 71.29% |
| Preserve the win | 84.96% | 72.07% |
| Shortest mate | 84.96% | 70.12% |
| Random winning subset | 84.77% | 72.66% |
| Finish with frozen Book | 87.21% | 67.58% |

For king and pawn against king (KPvK), the gain over the parents was +1.17
points (95% interval −0.78 to +3.13). The challenger gained 2.44 points over
ordinary replay and 2.25 over shortest mate. The transfer rule also required
improvement in both fits against each control. Seed 6222 tied ordinary replay
at 442 out of 512. Every fit held all 128 drawn starts of each material type.

Adding a bishop (KBPvK) cost the challenger 4.69 points against the parent
(−8.20 to −1.17). Seed 6221 gained three wins out of 256. Seed 6222 dropped
from 190 wins to 163. It recovered ten old misses but lost 37 previously won
games. All 37 first went wrong **after promotion with the bishop still on the
board**, with 21 stalemates and 16 repetitions. These are secondary comparisons
without adjustment for multiple tests.

### First loss of a forced win

The [replay audit](../../benchmarks/results/v64-queen-misses.json) pairs the
same starts and counts each missed win once. Entries show the original count
followed by the updated count, summed over seeds.

| Material at the first failure | Stalemate | Repetition | Still in play |
| --- | ---: | ---: | ---: |
| KPvK before promotion | 0 → 0 | 0 → 0 | 15 → 15 |
| KQvK after a KPvK start | 71 → 93 | 57 → 23 | 0 → 0 |
| KBPvK before promotion | 9 → 8 | 0 → 0 | 0 → 1 |
| KQBvK after a KBPvK start | 88 → 102 | 43 → 55 | 0 → 0 |
| KQvK after a KBPvK start | 0 → 0 | 2 → 0 | 0 → 0 |

Of 1,024 winning KPvK attempts across seeds, 147 reached a queen training
family with the challenger, compared with 148 for the parent. In the 512
winning KBPvK attempts those counts were two and one.

## Ordinary games

The challenger played both colors from 96 development openings with each
seed. All 1,152 games finished. Draws scored half. The intervals resample the
49 four-ply opening families, pairing colors and seeds. The intervals for
endings above resample whole starts. All use 20,000 draws and describe the
fitted players.

| Opponent | Wins | Draws | Losses | Score | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original parent | 85 | 203 | 96 | 48.57% | 44.70–52.55% |
| Shortest mate | 90 | 202 | 92 | 49.74% | 47.79–51.88% |
| Ordinary replay | 98 | 199 | 87 | 51.43% | 48.94–53.68% |

No comparison established a gain in ordinary play.

## Why the two targets disagree

The attacking player can choose a theoretically winning move and still fail
on its next turn. With a fresh clock and the strongest defense, the original
Book guaranteed mate from 71,046 of 144,508 queen endings for seed 6221 and
72,413 for seed 6222. Every starting position in this count is winnable with
perfect play. Of the missed wins, 71,667 and 70,096 respectively began with
a theoretically winning move. Changing just that first move restored a
forced finish for the same player in 24,520 and 27,715 of those cases.

Consider this first-round training position for seed 6221, White to move.

```text
5K2/3k4/Q7/8/8/8/8/8 w - - 0 1
```

**1.Qb6** is the only move that forces mate in five with perfect play. Book
chose it. After **1...Kc8 2.Ke7**, Black has no legal move and is not in
check. The result is stalemate. The only move the original Book could
reliably finish was **1.Qa5**. One longest defense went **1...Kc8 2.Ke7 Kb8
3.Kd7 Kb7 4.Qb5+ Ka8 5.Kc7 Ka7 6.Qa4#**. The final 6221 challenger
still stalemated after 1.Qb6 on this training example.

## What changed

Each 982,214-weight Book started from the [10M blend](rev2-confirmation.md).
Two rounds each used 512 queen decisions and 3,584 ordinary archive rows,
with a KL anchor to that arm's preceding player. The ordinary control used
4,096 archive rows per round. Each update used 128 Adam steps on CPU.
Every player made a greedy choice from the current board in one network call.
The exhaustive analysis was used only to construct lessons and grade play.

The continuation target contained every first move that guaranteed mate
with the frozen Book playing the rest. The other endgame controls used the
same boards. WDL rewarded every move preserving the theoretical win.
Shortest mate rewarded every move minimizing mate distance with perfect
play on both sides. The random control drew as many winning moves as the
continuation target contained. Round two used fresh failures of the
first-round challenger for every endgame arm. This tests the targets on
the challenger's errors. It does not compare independently mined curricula.

The audit checked all 56,916 legal moves on 2,048 training examples against
the stored policy, direct legal replay and Syzygy. Each seed used distinct
placement families across rounds. The seeds shared 124 families. The tests
excluded earlier endgame studies, the standard placement masks, both parents'
10M pretraining inputs and all new training root families. Different starts
can still reach the same later positions.

## The first move can be misleading

On the 2,048 training examples, the theoretical win labels averaged 25.73
moves. Shortest mate averaged 3.14 and the continuation target averaged 2.52.
On 917 examples (44.8%) the last two sets had no move in common.

Across both players and all 144,508 attacker placements per player, the
second update left Book with 38,104 newly secured wins and 16,274 broken
ones relative to its original weights. This includes training and test roots.
On 21,015 of those gains and 11,749 of the losses, the first move was
unchanged. The difference came from later decisions. Both updated fits
actually made more immediate mistakes under perfect-play WDL grading.
Together they gave up the theoretical win on 4,675 first moves, up from
3,794. A first-move test alone would have missed the improved finishes.

## One follow-up to test

Can replaying successful queen-and-bishop finishes prevent the loss on
bishop-and-pawn starts? Keep both rounds of queen targets and the total
update budget fixed. Replace 256 ordinary examples per round with one
post-promotion decision from each of 256 fresh bishop-and-pawn games the
original Book won. Require the bishop to be present. Teach the original
move. Compare with equally many successful queen-only demonstrations and
the existing recipe. Measure conversion on fresh starts with and without
the bishop, alongside the queen guarantee. This proposal is untested.
