# Independent 10M matches

**Both sizes passed.** The 982,214-parameter Book scored **61.20%** against its matched archive control. The 469,142-parameter Blunder scored **59.90%** against its own control. All six seed pairs cleared 55%. The interval for every puzzle and endgame measure cleared the allowed drop.

[Decision and hashes](../training/rev2-confirmation.md) · [Book grade](../../benchmarks/results/v63-confirmation-book.json) · [Blunder grade](../../benchmarks/results/v63-confirmation-blunder.json) · [Development comparison](rev2-replication.md) · [GPU costs](rev2-cuda.md#what-the-full-gpu-experiments-cost)

## What changed

Each pair started with identical tensors and saw the same 10M positions in the same order. Both used two passes through ordinary Echo, batch 512, 256 warmup steps and 19,540 Muon updates. Both kept the archive value target. The candidate replaced 80% of the archive policy with L1-long's probabilities for all legal moves. In a game the student makes one network call and selects its highest-scoring legal move. It never queries the teacher or searches the board.

We [selected the candidate](rev2-replication.md) on separate openings and seeds, then froze both sizes before opening either confirmation set. Each size uses 256 new starts, half from an opening policy and half from random legal moves. Points include half a point per draw. The 95% intervals resample openings 20,000 times after averaging colors and seeds. They measure opening uncertainty for these players. Each size needs 55% overall, a lower bound above 50%, and a majority of seed pairs above 50%.

Training used **one pass over 10M distinct board inputs per player**. The two sizes, both policies and all seeds share the same source positions. In total 12 independent fits made 120M visits. The [training data](../datasets/rev2-supply.md#how-many-examples-are-distinct) include 1.70M positions with at most twelve pieces. Teacher pretraining is a separate cost.

## Blunder

| Seed | Wins | Draws | Losses | Score | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| 6211 | 183 | 243 | 86 | 59.47% | 56.45–62.40% |
| 6212 | 179 | 244 | 89 | 58.79% | 55.96–61.62% |
| 6213 | 194 | 241 | 77 | 61.43% | 58.50–64.36% |
| All | 556 | 728 | 252 | **59.90%** | **58.20–61.59%** |

All 1,536 games finished. The 256 starts had 256 distinct placements after four plies, so grouping by those placements gave the same interval.

Blunder scored **60.09%** on the 128 policy openings (95% interval 57.68–62.57%) and **59.70%** on the 128 random openings (57.36–61.98%). A [CPU replay with one board per call](../../benchmarks/results/v63-diagnostics-single-blunder.json) matched the batched choice on all 124,214 post-opening decisions.

| Sealed test | Cases | Archive | Blend | Change, points per 100 | 95% paired interval | Allowed drop |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Complete puzzle lines | 8,192 | 41.74% | 48.43% | +6.69 | +6.08 to +7.30 | 1 |
| Won endings converted | 1,024 | 56.61% | 67.42% | +10.81 | +8.72 to +12.92 | 2 |
| Drawn endings held | 1,024 | 100% | 100% | 0 | 0 to 0 | 2 |

Each test averages the same cases across three seeds. These puzzles were held back from model selection and differ from the familiar 10,000 public puzzle lines used in development.

### Three opening suites for Blunder

Each [suite](../datasets/opening-suites.md) uses 128 starts, both colors and three seeds. The 95% intervals group related openings by their board after four plies.

| Suite | Opening families | Blend vs archive | 95% interval |
| --- | ---: | ---: | ---: |
| Realistic | 63 | 61.98% | 60.00–64.26% |
| Balanced | 48 | 58.01% | 55.53–60.25% |
| Chaotic | 128 | 60.55% | 58.07–63.02% |

The [training overlap check](../../benchmarks/results/v63-prefix-check-blunder.json) found no shared roots. Removing two realistic lines and one balanced line that crossed a training placement at ply ten gave 61.90% and 57.87%, respectively.

### How strong is Blunder against other players?

The new Blunder scored **49.61% against the 61M V1 release**, with 384 wins, 756 draws and 396 losses. The interval includes an even match. Blunder reached this result with 10M position visits and additional supervision from L1-long. It still trails both Pawn and L1-long.

Each recipe played [1,536 games per opponent](../../benchmarks/results/v63-secondary-blunder.json) on 256 starts. The change compares scores against the same opponent, pairing seed, color and opening.

| Opponent | Archive | Blend | Blend 95% interval | Change, points per 100 | 95% paired interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| V1 Blunder | 39.81% | 49.61% | 47.82–51.43% | +9.80 | +7.39 to +12.21 |
| Pawn | 32.88% | 41.34% | 39.68–42.97% | +8.46 | +6.09 to +10.87 |
| L1-long | 18.72% | 24.93% | 23.27–26.63% | +6.22 | +4.30 to +8.14 |
| Stockfish 19, 64 nodes | 52.96% | 60.03% | 58.40–61.59% | +7.06 | +5.05 to +9.08 |
| Stockfish 19, 1,024 nodes | 22.69–22.75% | 27.08–27.28% | 25.33–29.10% | +4.33 to +4.59 | +2.34 to +6.51 |

At 1,024 nodes three blend games and one archive game reached the 320-ply limit. The ranges give the unfinished games zero and full credit. The search settings match Book's below.

### Did Blunder keep its lead?

The [checkpoint comparison](../../benchmarks/results/v63-curves-blunder.json) used 768 games at each mark. All games finished. Both players improved on the same 8,192 development boards, and the archive opponent narrowed the match gap.

| Visits per fit | Blend vs archive | 95% interval | Archive agreement | Blend agreement |
| --- | ---: | ---: | ---: | ---: |
| 1M | 66.93% | 64.19–69.53% | 41.54% | 44.95% |
| 5M | 64.13% | 61.72–66.47% | 45.66% | 49.09% |
| 10M | 60.42% | 58.07–62.70% | 48.99% | 51.52% |

The two players change together. A [separate development match](rev2-replication.md#did-blunder-improve-after-5m) found that 10M blended Blunder scored 58.20% against its own 5M checkpoint.

### How long were Blunder's solved lines?

The [line breakdown](../../benchmarks/results/v63-lines-blunder.json) counts the moves the player had to choose. Puzzle replies are supplied.

| Solver decisions | Cases | Archive solved | Blend solved | Change, points per 100 | 95% paired interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Two | 3,790 | 54.79% | 61.88% | +7.09 | +6.21 to +7.98 |
| Three | 3,226 | 34.00% | 40.76% | +6.76 | +5.72 to +7.77 |
| Four or more | 1,176 | 20.92% | 26.11% | +5.19 | +3.71 to +6.66 |

On the longest lines Blunder missed the first move 33.39% of the time and started correctly but failed later on 40.50%. A first-move test would miss many of the failures.

### Where did Blunder lose wins?

Blunder converted 63.41% of bishop and pawn against king, up from 55.14%, and 71.42% of knight against pawn, up from 58.07%. Across the three fits, it failed to convert **1,001 of 3,072** wins. The first loss of the win was stalemate 604 times, repetition 194 times and a move to a live draw 203 times. In 703 cases a pawn had already promoted.

In the [comparison to L1-long](../../benchmarks/results/v63-diagnostics-panels-blunder.json) Blunder trailed by 15.67 points on puzzles and 28.87 points on winning endings. All three seeds solved 158 puzzles and converted five wins that L1-long missed. L1-long solved 994 puzzles and converted 106 wins that every student missed.

### Would a larger teacher have helped Blunder?

We [replayed the first lost win](../../benchmarks/results/v63-choices-blunder.json) in each of those 1,001 games. The defender could claim a draw on its own turn in 159 games. In the other 842, we gave both teachers the student's position and checked their top choices against the tablebase. Both teachers could promote only to a queen.

| First student error | Cases | Winning move available | L1-long kept win | BT4 kept win |
| --- | ---: | ---: | ---: | ---: |
| Stalemate | 604 | 598 | 590 | 598 |
| Live draw | 203 | 203 | 147 | 203 |
| Repetition | 35 | 35 | 31 | 30 |
| Total | 842 | 836 | 768 | 831 |

BT4 saved 64 wins that L1-long missed. L1-long saved one that BT4 missed. **56 of the 64 additional saves came on live draws.** A rook promotion retained the win in all six cases with no winning move in the policy's action set. These numbers describe single decisions selected for a Blunder mistake, and the three seeds sometimes reached the same position. See the [same check for Book](#would-a-larger-teacher-have-kept-the-win) for the common 1,024 starting positions.

### How often did Blunder find a better move?

On 8,192 development boards, [Stockfish 19 at 4,096 nodes per proposed move](../../benchmarks/results/v63-diagnostics-quality-blunder.json) rated the blend 0.80 expected points per hundred above the archive control (95% interval +0.64 to +0.95). The gain was 0.57 (+0.30 to +0.85) on 1,476 boards with at most twelve pieces.

Blunder disagreed with L1-long on 7,045 of 24,576 decisions. The judge favored Blunder by at least five percentage points 742 times and the teacher 1,635 times. Across all boards the student trailed by 1.24 points per hundred. Choosing the better of their two moves according to that same judge would gain 0.85 points over L1-long. The [outcome study](rev2-question.md) tests whether game results can guide that choice.

### What did Blunder's teacher cost?

At [equal optimizer time](../../benchmarks/results/v63-cost-blunder.json), the blend reduced development move loss by 0.036 to 0.094 nats across three seeds. Charging each fit the entire 10M cache cost changed the loss differences to +0.0018, −0.0145 and +0.0337. Charging one sixth per fit reduced loss by 0.025 to 0.080 nats. The Mac ran other local work during these fits, so elapsed time includes changing system load.

## Book

| Seed | Wins | Draws | Losses | Score | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| 6221 | 188 | 249 | 75 | 61.04% | 58.11–63.87% |
| 6222 | 199 | 245 | 68 | 62.79% | 59.96–65.63% |
| 6223 | 182 | 248 | 82 | 59.77% | 56.93–62.60% |
| All | 569 | 742 | 225 | **61.20%** | **59.67–62.76%** |

All 1,536 games finished. An additional check grouped starts by their placement after four plies. Each of the 256 starts had a different prefix, so that interval was unchanged.

The blend scored **60.61%** on the 128 policy openings (95% interval 58.27–62.89%) and **61.78%** on the 128 random openings (59.70–63.93%). We [replayed every post-opening decision](../../benchmarks/results/v63-diagnostics-single-book.json) with one board per network call on CPU. All 125,189 moves matched the batched games.

| Sealed test | Cases | Archive | Blend | Change, points per 100 | 95% paired interval | Allowed drop |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Complete puzzle lines | 8,192 | 45.61% | 53.81% | +8.21 | +7.55 to +8.87 | 1 |
| Won endings converted | 1,024 | 60.42% | 76.43% | +16.02 | +13.77 to +18.26 | 2 |
| Drawn endings held | 1,024 | 100% | 100% | 0 | 0 to 0 | 2 |

Each test averages three fits on the same cases. The intervals resample cases with the three seeds together. All six players saved every draw, so this panel gives little information about harder defensive positions.

### Three opening suites

Book kept its advantage on all three [opening suites](../datasets/opening-suites.md). Each suite contains 128 starts with both colors and all three seeds. The intervals keep starts with the same position after four plies together.

| Suite | Opening families | Blend vs archive | 95% interval |
| --- | ---: | ---: | ---: |
| Realistic | 63 | 61.65% | 59.47–64.12% |
| Balanced | 48 | 61.33% | 59.44–63.66% |
| Chaotic | 128 | 60.48% | 58.01–62.96% |

No starting board from these suites appeared in training. Three longer lines passed through a training placement at ply ten. [Removing those lines](../../benchmarks/results/v63-prefix-check-book.json) changed the realistic score to 61.64% and the balanced score to 61.22%. The chaotic suite was unchanged.

### How strong is Book against other players?

Each recipe played [1,536 games against each opponent](../../benchmarks/results/v63-secondary-book.json) on 256 starts. The change compares the two recipes against the same opponent, pairing by seed, color and opening. The last column gives the interval for that change.

| Opponent | Archive | Blend | Blend 95% interval | Change, points per 100 | 95% paired interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| V1 Book | 40.17% | 53.03% | 51.53–54.52% | +12.86 | +10.55 to +15.14 |
| Pawn | 38.51% | 50.49% | 48.70–52.25% | +11.98 | +9.47 to +14.45 |
| L1-long | 22.43% | 33.14% | 31.51–34.80% | +10.71 | +8.53 to +12.89 |
| Stockfish 19, 64 nodes | 57.10% | 66.63% | 64.94–68.29% | +9.54 | +7.39 to +11.69 |
| Stockfish 19, 1,024 nodes | 25.49–25.62% | 32.71–32.91% | 31.02–34.57% | +7.10 to +7.42 | +5.01 to +9.51 |

**The 10M blend edged the 30M V1 Book** with 431 wins, 767 draws and 338 losses. The Pawn result remains compatible with an even match. L1-long still leads the student by a wide margin.

Stockfish used one thread, a 1 MiB hash, a new game per query and the requested search budget at each move. The neural players chose each move in one forward pass. At 1,024 nodes three blend games and two archive games reached the 320-ply limit. The score ranges give those games zero and full credit in turn. These limits measure performance against specific settings. They cannot establish a tournament rating.

### Did the blend keep its lead?

At each [saved checkpoint](../../benchmarks/results/v63-curves-book.json), Book played its matched archive opponent on the same 128 development openings. Each row covers 768 games with both colors and all three seeds. All games finished. The last two columns measure agreement with any top archive move on 8,192 development boards.

| Visits per fit | Blend vs archive | 95% interval | Archive agreement | Blend agreement |
| --- | ---: | ---: | ---: | ---: |
| 1M | 64.58% | 62.50–66.67% | 43.09% | 46.63% |
| 5M | 65.10% | 62.70–67.51% | 47.25% | 51.19% |
| 10M | 63.28% | 60.87–65.69% | 50.70% | 53.38% |

The lead persisted while both players improved their agreement with the archive. These matches change both opponents at once. The [separate comparison against a fixed 5M player](rev2-replication.md#did-book-improve-after-5m) measures the additional strength of the final player.

### How long were the solved lines?

The [additional breakdown](../../benchmarks/results/v63-lines-book.json) was specified after the first two Book matches and has no effect on qualification. Solver decisions exclude the replies supplied by the puzzle.

| Solver decisions | Cases | Archive solved | Blend solved | Change, points per 100 | 95% paired interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Two | 3,790 | 59.24% | 67.27% | +8.03 | +7.09 to +8.94 |
| Three | 3,226 | 37.54% | 45.79% | +8.26 | +7.18 to +9.35 |
| Four or more | 1,176 | 23.78% | 32.43% | +8.65 | +7.00 to +10.32 |

The gain held on longer combinations. On the longest lines the blend missed the first move 29.65% of the time and started correctly but failed later on 37.93%. This test measures repeated tactical decisions with supplied replies. It cannot measure how far ahead a network plans.

### Where did the winning endings go?

Book converted 70.51% of bishop and pawn against king, up from 57.68%, and 82.36% of knight against pawn, up from 63.15%. Each group has 512 winning starts. Across the three candidate fits **724 of 3,072** wins slipped away. The first loss of the win came after a promotion 484 times.

| Event | First loss of a forced win | Final game result |
| --- | ---: | ---: |
| Stalemate | 403 | 426 |
| Threefold repetition | 181 | 222 |
| Move to a drawn but live board | 140 | — |
| Insufficient material | 0 | 76 |

For example, 23 of the stalemates came after Book had already lost its winning advantage. The [tablebase review](../training/rev2-diagnostics.md#which-long-lines-and-won-endings-fail) uses positions from the completed test games only for analysis.

### Would a larger teacher have kept the win?

We [checked both policies](../../benchmarks/results/v63-choices-book.json) after grading. For each decision we tried the teacher's top move and checked immediate draw claims and the tablebase outcome. Only queen promotions were available. BT4 received the board without history, matching its training adapter. The probability columns sum each teacher's probabilities across moves that keep the forced win, then average across decisions.

| Positions tested | Cases | Winning move available | L1-long kept win | BT4 kept win | L1-long probability | BT4 probability |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All winning starts | 1,024 | 1,024 | 1,007 | 1,024 | 88.21% | 97.96% |
| First student mistakes | 583 | 577 | 507 | 574 | 85.63% | 96.15% |
| Stalemate | 403 | 397 | 388 | 397 | 95.95% | 96.72% |
| Live draw | 140 | 140 | 82 | 140 | 53.87% | 95.28% |
| Repetition | 40 | 40 | 37 | 37 | 92.82% | 93.57% |

The first row uses each start once. BT4 gained 1.66 percentage points on L1-long there (95% paired interval +0.98 to +2.54). The remaining rows select missed wins across three student fits. They describe where extra supervision could help. Repeated positions are possible and 141 games ended in a draw claim on the defender's turn. We excluded those claims from the 583 student decisions.

**58 of BT4's 67 additional saves were on moves that left a playable draw.** The larger policy had less room to improve on stalemates. In all six cases with no winning move in the students' action set, a rook promotion would have retained the win. These are single-move checks. Keeping a theoretical win still requires playing the rest of the game well.

### Can the larger teacher finish the game?

Yes. On the [same lines and full games](../../benchmarks/results/v63-teacher-games.json), the BT4 policy converted all but five of the winning starts. BT4 has about 185M weights and L1-long has 981,889. Neither player used search. BT4 received the current board without game history, as in the training adapter. The defender used the same tablebase procedure as in the student tests.

| Test | L1-long | BT4 | BT4 only | L1-long only | Difference, pp (95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Complete lines, 8,192 | 5,251 (64.10%) | 7,165 (87.46%) | 2,144 | 230 | +23.36 (+22.33 to +24.39) |
| Wins converted, 1,024 | 986 (96.29%) | 1,019 (99.51%) | 36 | 3 | +3.22 (+2.05 to +4.39) |
| Draws held, 1,024 | 1,024 (100%) | 1,024 (100%) | 0 | 0 | 0 (0 to 0) |

The [comparison](../training/rev2-diagnostics.md#can-the-teachers-complete-the-game) resampled whole cases 20,000 times. These intervals condition on one fixed model per teacher. Their training overlap with these panels is unknown. BT4's 2,144 extra puzzle solutions show what a student could learn. They do not establish that a smaller player can recover them through imitation. At 5M the [BT4 student](rev2-transfer.md) scored 44.8% against the L1-long student in games. Keep L1-long fixed in the first data comparison and test selective BT4 supervision separately on training positions.

### What can Book do that L1-long misses?

On the [same full lines and games](../../benchmarks/results/v63-diagnostics-panels-book.json), L1-long solved 5,251 puzzles (64.10%), converted 986 wins (96.29%) and saved every draw. The student averaged 10.29 percentage points behind on puzzles and 19.86 behind on winning endgames. All three Book fits solved 162 puzzles and converted five wins that L1-long missed. In the other direction L1-long solved 678 puzzles and converted 83 wins that all three students missed. Overlap between the teacher's training and these tests is unknown.

### How good were the disagreements?

On 8,192 familiar development boards, [Stockfish 19 at 4,096 nodes per proposed move](../../benchmarks/results/v63-diagnostics-quality-book.json) rated the blend 0.62 expected points per hundred above archive training (95% paired interval +0.48 to +0.77). The gain was 0.37 (+0.08 to +0.65) on the 1,476 boards with at most twelve pieces. These are estimates for individual moves. The game scores above measure actual finishes.

Across three seeds Book chose a different move from L1-long on 5,964 of 24,576 decisions. The judge preferred Book by at least five percentage points on 694 of them and L1-long by that much on 1,317. Always taking Book's choice cost 0.93 points per hundred across all boards relative to L1-long. Picking whichever move the judge favored would gain 0.79. That last number uses the judge to both select and score the move. A student would have to learn the distinction on other positions.

### What did the teacher cost?

[Matched timing](../../benchmarks/results/v63-cost-book.json) compares archive move loss on the same 8,192 development boards at a common elapsed optimizer time. Without charging for cached labels the blend improved all three pairs by 0.058 to 0.154 nats. The 10M teacher cache took 1,804 seconds of Mac inference. Adding that entire cost to one B200 fit left no common measured interval. Charging one sixth per fit gave changes of −0.042, −0.0002 and +0.024 nats. That accounting combines different devices and assumes serial work. The strength result is for equal training visits. The practical cost advantage depends on preparing the data in advance and reusing it.

## How much does the teacher add at play time?

The teacher supplies training targets offline. At play time the blend and archive players use the same two-pass network at each size. We timed [Book](../../benchmarks/results/v63-latency-book.json) and [Blunder](../../benchmarks/results/v63-latency-blunder.json) on the M4 Pro CPU after training, one legal decision at a time. Each player saw the same 384 boards three times after warmup. The [timing protocol](../training/rev2-cost-checks.md) alternates the first player.

| 10M player | Seed | Blend median, ms | Archive median, ms | Blend 95th percentile, ms | Archive 95th percentile, ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Book | 6221 | 2.656 | 2.655 | 2.920 | 2.962 |
| Book | 6222 | 2.629 | 2.628 | 2.813 | 2.817 |
| Book | 6223 | 2.630 | 2.634 | 2.853 | 2.848 |
| Blunder | 6211 | 2.133 | 2.135 | 2.395 | 2.420 |
| Blunder | 6212 | 2.117 | 2.109 | 2.274 | 2.283 |
| Blunder | 6213 | 2.116 | 2.113 | 2.251 | 2.247 |

Across 13,824 timed moves, median decision time differed by less than 0.01 ms within every matched pair. By comparison, [adding a third pass](rev2-passes.md#what-does-each-pass-cost-at-play-time) cost about 1.14 ms per Book move. All results include encoding and move selection. Batch inference and other hardware can differ.
