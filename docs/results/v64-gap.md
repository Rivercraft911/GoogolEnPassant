# How much of the gap to L1-long is training data?

**More training helped Book. The role of training targets and model
design is still open.** The two players have similar parameter
counts and very different training histories. We have no controlled
estimate of how much each difference explains.

[Book at 180M](v65.md) scored 40.47% against L1-long on the 320 policy
openings. It had seen as many training examples as Pawn and about
one seventh as many as L1-long.

## Positions and visits

A visit is one use of a position during training. A reasoning pass
is one application of a group of layers to the same board inside the
network. Repeating the dataset changes the first count. Repeating
a block in the model changes the second.

| Player | Weights | Positions in training set | Visits | Visits relative to 60M Book |
| --- | ---: | ---: | ---: | ---: |
| V64 Book | 982,214 | 60M | 60M | 1× |
| [V65 Book](v65.md) | 982,214 | 180M | 180M | 3× |
| [Pawn](https://huggingface.co/d3xvn/pawn#training) | 942,057 | 180M | 180M | 3× |
| L1 | 981,889 | 254M | 762M | 12.7× |
| L1-long | 981,889 | 254M | 1,270M | 21.2× |

Neither rival reports a count of source games. A single game can
supply many positions, and the same position can occur in different
games. The [Pawn training notes](https://huggingface.co/d3xvn/pawn#training)
describe one pass through the first 180M Lichess evaluation records.
Another 70M after restarting at one tenth the learning rate lowered
their puzzle score from 74.6% to 74.2%. That test changed the learning
rate schedule as well as the training budget.

The [L1 training log](https://github.com/KilroyHere/chess-nn/blob/main/experiments/goal150/LEDGER.md)
reports 1.41 times as many source positions as 180M Book and five
visits per position for L1-long. It uses 14 layers of width 80, a
roughly four-million-weight T4 teacher and a batch of 1,024. Standard
Book uses four shared blocks of width 144 twice, L1-long as its teacher
and a batch of 512. Visits measure exposure. The cost per visit and the
number of parameter updates also differ.

Two results in that log argue against a simple visit count explanation.
Their 20M students using T4 scored 77.08% and 77.65% on puzzles in
experiment P6. [Book at 60M](v64-late.md) scored 76.27% with two
passes and 77.10% when it learned a third pass late. Different graders,
training data and targets limit that comparison. Within their study,
extending from three visits to five brought a small puzzle gain and no
clear game improvement in their [one-pass game results](https://github.com/KilroyHere/chess-nn/blob/main/weights/README.md).

## What we can compare directly

| Book | Score vs L1-long | Score vs Pawn | Full lines / 10,000 | Lines solved among L1-long's 1,915 misses |
| --- | ---: | ---: | ---: | ---: |
| 10M | 30.86% | 47.27% | 7,297 | 277 |
| 30M | 36.80% | 53.91% | 7,523 | 264 |
| 60M | 38.98% | 58.13% | 7,627 | 261 |
| 60M with a late third pass | 40.47% | 59.69% | 7,710 | 285 |
| [180M](v65.md) | 40.47% | 61.02% | 7,769 | 298 |

Each score uses [640 games per rival](v64-suites.md#the-final-doubling)
with both colors, half points for draws and the same 320 opening
families. From 10M to 60M the gain against L1-long was +8.13 percentage
points [95% interval +4.84, +11.41]. Going from 30M to 60M added
+2.19 points [−1.17, +5.47]. More positions and more updates changed
together.

From 10M to 60M on [complete puzzle lines](v64-recovery.md), Book
gained 346 solutions on lines the teacher solved. Its net change on
the teacher's misses was −16, consistent with no change. Some of those lines will be harder
for any model. This split cannot establish that distillation caused
the difference. [Another pass at 60M](v64-late.md) recovered a net 24
on the same misses with the same labels, while the direct match stayed
close. These measurements share one seed.

From 60M to 180M Book [gained a net 37 solutions on teacher misses](v65.md#puzzles-and-teacher-errors).
Its score against L1-long rose by 1.48 percentage points on the
primary openings [95% interval −1.88, +4.84]. We have clearer evidence
of a gain on those puzzles than of a gain in games against the teacher.

## What would separate the causes?

The [30M comparison](v64-replay.md) held training visits
fixed while changing the number of labeled positions. Three visits
to the first 10M earned 319 of 640 points against 30M fresh boards.
This gives little evidence of a fresh-data advantage in games at this
scale. The ending comparison is less precise.

A fair architecture test would
train a 14-layer student and Book from scratch on the same positions,
targets and evaluation, first at matched visits and then at matched
time. To isolate the teacher, hold the architecture fixed and vary
the targets separately.

The [180M projection](v64-refit.md#forecasts-through-60m) of 39.9–47.9%
against L1-long applies to one visit per position with the current
recipe. The range describes differences between three predictions
on the original 96 starts. Book [scored 44.79%](v65.md#forecast-check)
on those starts. The range cannot establish a ceiling on playing strength.
