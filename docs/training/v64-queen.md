# Can Book learn wins it can actually finish?

## Decision fixed before running the study

Use the two 10M Book checkpoints from the 80/20 blend, seeds 6221 and 6222.
Each has 982,214 weights and makes one greedy decision per call. The proposed
lesson asks which move guarantees mate if this specific player makes every
later attacking move. A shorter mate under optimal play is the strongest
alternative. No inference changes are allowed.

**Primary measure.** Compare the final policies on 2,048 fresh KQvK roots.
Count a win only if every legal defense loses to the actual updated policy.
Report newly secured and broken wins against the parent. The hypothesis passes
if the mean gain over shortest mate is at least two percentage points, positive
for both parents, with the lower paired 95% bound above zero. Also require a
positive mean gain over the original player, ordinary replay, WDL and random
winning subsets. Treat the full state space as a deterministic diagnostic.
Positions share continuations, so even disjoint starts cannot make this an
independent test of general play.

**Transfer.** Use fresh KPvK starts with 512 wins and 128 draws. Check KBPvK
separately with 256 wins and 128 draws. The pawn is on rank five or six from
its own side. Use the V63 seeded, WDL-preserving Syzygy defense, immediate draw
claims and a 240-ply cap. Recheck the played lines, and count transpositions
into training placement families. Grade the final checkpoint of each arm.
For transfer require at least two points of mean KPvK conversion gain over
both ordinary replay and shortest mate, a positive gain against each in both
seeds and no more than two points of lost draw retention against either.
Report 95% paired intervals and treat an interval crossing zero as uncertain.

If either test passes, play the final challenger against shortest mate,
ordinary replay and its original parent on the already public V63 screen.
Use all 96 starts in both colors, a 320-ply cap, and four-ply family intervals.
This is an exploratory screen. It cannot establish the general strength or
puzzle gate for scaling. Never use sealed evaluations. For the two endgame
tests, pair positions across arms and average both fits before drawing
20,000 bootstrap samples of whole starts. Intervals condition on the fitted
models. Secondary comparisons receive no multiplicity correction.

## Exact label

Use every legal king, queen, king placement, retaining orientation and side
to move. The deployment encoder reflects ranks for Black and swaps colors.
Resolve exact ties in python-chess order for each color. Verify the optimal
recurrence against the [earlier complete table](queen-distance.md), which was
checked against Syzygy. Use square symmetries only to split placement families
and validate the optimal solver. They cannot identify equivalent Book moves.

Start at mate with rank zero. On attack, a position enters the next rank if
Book's chosen move reaches a solved child. On defense all legal replies must
reach solved children, with rank one plus the largest child rank. Queen loss,
stalemate and survivable cycles give no guarantee. From fresh positions,
certify mates within 99 plies. Ranks decrease strictly, ruling out repetition.
Check the prospective fifty-move claim boundary. This calculation assumes a
fresh clock and no previous occurrences. The pawn games use actual histories.

Focus training on failures where Book currently keeps the theoretical win and
one different move would force a finish under its frozen continuation policy.
Target all such moves with finite child rank below 99. Never label empty sets.
Count repairable failures, including those excluded from training, and measure
how often the target differs from shortest mate. Recompute every guarantee
after **each** update round. Training can break wins that the frozen teacher
was counting on.

## Matched updates

Reserve tests before fitting, with distinct placement families. Use the
existing placement exclusions in `finish_positions.protection`, both V63
finish experiments and all relevant placements in the parents' actual 10M
training shards to exclude familiar test roots. Seeds for data, transfer defense
and uncertainty are 640701, 640702 and 640703. Draw one oriented attacking
position per KQvK test family. Hold out both colors of every such family.

Run two rounds. Each round uses up to 512 repairable, distinct placement
families per parent, sampled without replacement. Use the same count for both
seeds, in multiples of 128. If fewer than 128 are eligible for either seed,
stop adding rounds. If the proposed and shortest targets differ on fewer than
10% of eligible roots for either seed, stop adding rounds. Report the last
completed round, even when the first round was better. Round two mines fresh
families under the first challenger for every matched ending arm. No test
performance selects training positions.

The five arms start each round from their own preceding weights. Four see
the same ending boards with different labels.

* Book continuations maximize total probability on moves that force a finish
  with this round's frozen challenger.
* Shortest mate uses all moves minimizing optimal worst-case plies to mate.
* WDL uses every move preserving the theoretical win.
* Random subsets draw the same number of theoretically winning moves as the
  Book-continuation target, uniformly without replacement.
* Ordinary replay replaces each ending with another archive position.

Reuse the [V63 small-update recipe](queen-distance.md). Use seven screened
ordinary archive rows with over four pieces per ending slot, a fresh slice
per round, the same shuffled schedule across arms, one epoch, batch 32,
FP32 Adam at 0.00003 and a policy KL anchor of weight one to the arm's
starting model each round. This is archive replay during adaptation. The
parent's original pretraining used the 80/20 blend. Do not tune the learning
rate on these tests. Save inputs, weights, move tables and traces under
`work/v64/queen` on the external SSD. Use one low-priority CPU worker.
