# V63 trial order

The [hybrid study](rev2-hybrid.md) defines the matched teacher, regret and forecast comparisons. This note fixes the extra development checks before either BT4 student plays. None of these games counts toward the [three-seed grade](rev2-confirmation.md).

## Teacher transfer

Train 469,142-parameter Blunder on the same first 5M archive rows and the original order for seeds 6341 and 6342. Use Metal for all four fits. Score the 80% policy blend from each teacher at 5M on the 96-start screen. Check learning curves at 1M and 3M with the original 5M decay horizon.

Also test the direct pairing and the transfer to released Pawn on the [320-start development set](../../benchmarks/data/rev2_extra.py). Its builder verified 320 distinct four-ply groups and two offline Stockfish evaluations per start. The starting evaluations are close to equal. Excluding earlier families makes these prefixes unusual. Report this set separately. Save the second 96-start book for the later 10M comparisons.

* Prefer BT4 if it wins the direct comparison on both seeds of the larger set, the paired lower endpoint exceeds 50% there, and it improves the pooled score against Pawn there. Check the smaller screen for contradictory evidence. A clear reversal there calls for another comparison.
* If the direct and transfer tests disagree or are unresolved, retain L1 for the breadth comparison until a fresh seed pair or broader budget demonstrates BT4 transfer. Avoid selecting among near-ties on favorite agreement with the teacher.
* Both students also play against L1. On the original 2,048-position teacher panel, compare expected points on their chosen moves at 4,096 nodes. The development panel selected the teacher and cannot independently qualify the student.

## Breadth and confirmation

Use seeds 6351 and 6352 for 5M architecture and target comparisons. Compare Echo, feedback, reinjection, depth mixing, competing endpoints and registers with the same teacher at 80%. Compare pure teacher, fade and a constant teacher share matched to fade's mean against ordinary Echo. Judge the regret loss separately against the same model with no extra loss and the shuffled target. Use the corresponding control on the same device and training implementation. Compare against Pawn, L1 and fixed-node Stockfish in addition to direct games. Retain simpler designs when improvements are unresolved.

Check the selected recipe with fresh 10M seeds 6361 and 6362 at Blunder and 6371 and 6372 at Book against the 80% Echo reference. If ordinary Echo wins selection, use an archive-only control and add the best distinct challenger. Compare against the archive as well. Decide on a common recipe across both sizes before the sealed grade. A favorable screen alone is insufficient for promotion.

## Hardware and costs

The session has a $40 total Modal ceiling including credit-covered usage, with the account billing limit left intact. Use the H100 for the first 5M BT4 labels. Price any extension separately. Mac CPU plays all measured games. Keep GPU jobs short enough to enforce a local time cap and account for setup, validation, output transfers and shutdown. Compare training speed on complete fits. A kernel must clear its speed and loss checks twice at the same size before enabling it for development. Keep the unmodified path available throughout.
