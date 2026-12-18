# Model versions

**[Release 1.0.0](../results/v27-scale.md)** uses Echo for Blunder (61M training positions), Book (30M) and Holy Hell (1M). [Centered Echo 2](../results/echo2.md) and [Echo 3](../results/echo3.md) are experiments. V60 starts from Blunder and tests whole-game feedback.

## First family

Each release identifies the player, version, training seed, positions and weight digest. Architecture or inference changes advance the major version, new training advances the minor version, and packaging changes advance the patch. A trial such as `V27 / Blunder Staged / 2701 / 1M` identifies a checkpoint. The Python package has its own version.

## Early Reply tests

V1 compared [Reply](architecture.md) with specialist training. V2 tried new labels, repeated move queries, geometry features and a defense lesson. V3 compared five visits to the same 65,536 boards with one visit to 327,680 fresh boards. Its safety guard learned which moves allowed immediate mate. The fresh base became the starting point for [peer learning](../training/training.md#earlier-tests-of-peer-learning-and-self-play).

## Experiment index

Open a trial number for the method or **data** for the measurements. V1–3, V7, V10, V13 and V22 share one file keyed by trial. V53 shares the V52 record. Puzzle counts use 10,000 public lines unless stated otherwise. Hard starts at 1600. Local Pawn is our matched control. Released Pawn trained on about 180M positions.

| Trial | Study | Finding | Records |
| --- | --- | --- | --- |
| [V1](versions.md#early-reply-tests) | Reply and rook lessons | The specialist finished 48 of 270 rook exercises, up from 8, but lost 101 general puzzle solves. | [data](../../benchmarks/results/early-studies.json) |
| [V2](versions.md#early-reply-tests) | Reply heads and defense | No variant passed the screen. The original player drew 8 games and lost 120 against Pawn and David. | [data](../../benchmarks/results/early-studies.json) |
| [V3](versions.md#early-reply-tests) | Fresh boards and safety guard | With 327,680 visits, fresh boards beat repetition by 152 puzzles. The guard added 25. | [data](../../benchmarks/results/early-studies.json) |
| [V4](../../benchmarks/results/v4.md#results-across-three-seeds) | Peer and tactical training | Copying two peers fixed 742 moves but spoiled 761 per seed on average. | [data](../../benchmarks/results/results.csv) · [setup](../../benchmarks/results/run.json) · [imitation](../../benchmarks/results/imitation.json) |
| [V5](../training/scaling.md#first-500k-checkpoint) | Compact, Workspace, Reply and two Pawn controls | At 500K, Reply led on puzzles with 4,102 solves. Workspace led on move agreement at 39.25%. | [data](../../benchmarks/results/v5-500k.json) · [timings](../../benchmarks/results/v5.json) |
| [V6](../results/half.md#what-happened-at-1-million) | Echo and CompactReply | At 1M, Echo solved 4,620 puzzles against 3,451 for local Pawn. Both small players led in games. | [data](../../benchmarks/results/v6-1m.json) · [500K](../../benchmarks/results/v6-500k.json) · [probes](../../benchmarks/results/v6-probes.json) · [pool](../../benchmarks/results/v6-data.json) |
| [V7](../datasets/reserve.md) | Training pool | All 360 new shards passed verification. The 200M pool includes the 180M pool. | [data](../../benchmarks/results/early-studies.json) |
| [V8](../results/at-2m.md#play-both-colors) | Half size at 2M | Echo scored 56.64% against local Pawn and solved 658 more puzzles. | [data](../../benchmarks/results/v8-2m.json) |
| [V9](../results/at-3m.md#where-pawn-caught-up) | Half size at 3M | Echo’s puzzle lead over local Pawn narrowed to 474. Workspace led with 5,684 solves. | [data](../../benchmarks/results/v9-3m.json) |
| [V10](echo-workspace.md#make-the-trade-off-measurable) | EchoWorkspace at 500K | Turning off the workspace on one frozen model cut solves from 4,018 to 3,988. | [data](../../benchmarks/results/early-studies.json) |
| [V11](../results/hard-puzzles.md#same-boards-different-lessons) | Pawn teaches EchoWorkspace | The teacher lifted hard solves from 594 to 643 or 644 across three training orders. | [data](../../benchmarks/results/v11-hard.json) |
| [V12](../results/duel.md#results) | Duel move comparison | At 1M on seed 701, the first read solved 787 hard puzzles and the latent read solved 768. | [data](../../benchmarks/results/v12-duel.json) |
| [V13](../results/at-5m.md) | Midway comparison | At 4.5M, Echo solved 1,148 of 2,000 sampled puzzles to local Pawn’s 1,010. | [data](../../benchmarks/results/early-studies.json) |
| [V14](../results/at-5m.md#general-chess) | Half size at 5M | CompactReply solved 5,776 puzzles to Echo’s 5,754. The 22-puzzle lead was uncertain. | [data](../../benchmarks/results/v14-local.json) |
| [V15](../training/fast-experiments.md#what-was-timed) | Cached move features | Training 30 heads on frozen features took 8.75 seconds instead of 244.59. | [data](../../benchmarks/results/v15-speed.json) |
| [V16](../training/backbone-speed.md#keep-both-passes) | EchoWorkspace on Metal | In the repeat timing test, training rose from 872 to 1,034 boards per second. | [data](../../benchmarks/results/v16-backbone.json) |
| [V17](../results/echo-misses.md#what-the-misses-tell-us) | Hard puzzle errors | At 10M, Echo missed the first move in 1,558 of its 2,436 failed hard puzzles. | [data](../../benchmarks/results/v17-errors.json) |
| [V18](../results/echo-eight.md#results) | Eight candidate moves | Scoring candidates independently gained 68 solves over Echo. Combining all three lessons gained 56. | [data](../../benchmarks/results/v18-echo-eight.json) |
| [V19](../results/echo-consequences.md#how-strong-is-the-teacher) | Consequences of two moves | The teacher chose correctly on 332 of 356 clear decisions. Echo got 183 and its student averaged 185. | [data](../../benchmarks/results/v19-consequences.json) |
| [V20](../results/echo-distillation.md#results-across-the-controls) | Distillation on 102,400 boards | Training against every legal move gained 22.7 puzzles on average but lost 2.7 hard solves. | [data](../../benchmarks/results/v20-distillation.json) |
| [V21](../results/echo-survival.md#what-changed) | One saving move | Across three training orders, Echo rose from 6,290 to 6,499 solves and gained 48 hard puzzles. | [data](../../benchmarks/results/v21-survival.json) |
| [V22](echo.md#controls) | Frozen 10M models | Removing Echo’s second board pass cost 1,832 solves. Removing its scratch slots alone gained two. | [data](../../benchmarks/results/early-studies.json) |
| [V23](../results/sub-million.md#who-leads-on-puzzles) | Published rivals and PassEcho | L1-long solved 8,085 puzzles and released Pawn solved 7,464. PassEcho averaged 6,505. | [data](../../benchmarks/results/v23-references.json) |
| [V24](../results/move-edits.md#how-we-tested-the-reply-lesson) | Opponent replies | On 1,306 confident Echo errors with two replies available, the reply changed in 1,160 cases. | [data](../../benchmarks/results/v24-replies.json) |
| [V25](../results/move-edits.md#scores) | Square changes and reply labels | Across 39 runs, adding square changes and reply labels gained 78 solves, versus 79.7 for ordinary training. | [data](../../benchmarks/results/v25-edits.json) |
| [V26](../results/scale-screen.md#short-training-runs) | Early depth and width | After 65,536 boards, one pass led standard Echo by 1.67 engine points per 100. | [data](../../benchmarks/results/v26-scale.json) |
| [V27](../results/v27-scale.md#1m-training-positions) | Once, Echo, Staged, Hinge, Streams and local Pawn | Echo’s speed broke a close tie with Streams at 5M. Blunder, Book and Holy Hell all used Echo. | [data](../../benchmarks/results/v27-scale.json) · [1M](../../benchmarks/results/v27-screen.json) · [5M](../../benchmarks/results/v27-selection.json) · [speed](../../benchmarks/results/v27-throughput.json) |
| [V28](../results/refinements.md#v28-can-the-other-moves-expose-a-bad-favorite) | Switching to the second move | Of 108 switches, 16 gained at least 0.05 expected points and 21 lost that much. | [data](../../benchmarks/results/v28-counterfactual.json) |
| [V29](../results/refinements.md#v29-what-deserves-a-third-pass) | Adjusting the second pass | Learning how much of the update to keep gained ten solves but lost five hard puzzles. | [data](../../benchmarks/results/v29-depth.json) · [confidence](../../benchmarks/results/v29-confidence.json) |
| [V30](../results/refinements.md#v30-can-a-player-tell-good-decisions-from-lucky-replies) | Self-play credit | A correction cut label variance by 5.14% on 4,096 games. The move gain was uncertain. | [data](../../benchmarks/results/v30-credit.json) |
| [V31](../results/refinements.md#v31-to-v35-what-held-up) | Teacher pairs | Averaging two copies cut loss from 1.9847 to 1.9537. Mixing architectures saved another 0.0003. | [data](../../benchmarks/results/v31-pairs.json) |
| [V32](../results/refinements.md#v31-to-v35-what-held-up) | Four candidates in training | Switching between the top two gained 0.297 points per 100 on reused boards. V35 tested fresh boards. | [data](../../benchmarks/results/v32-four.json) |
| [V33](../results/refinements.md#v31-to-v35-what-held-up) | One pass imitates two | The student averaged 4,954 solves against 4,753 with archive labels. Its parent solved 6,290. | [data](../../benchmarks/results/v33-imitation.json) |
| [V34](../results/refinements.md#v31-to-v35-what-held-up) | Self-play update | On the teacher panel, 98 of 99 shuffled updates matched or beat the trained update. | [data](../../benchmarks/results/v34-update.json) |
| [V35](../results/refinements.md#v31-to-v35-what-held-up) | Four-candidate replication | The V32 gain disappeared on 4,096 fresh boards. The change was −0.095 points per 100. | [data](../../benchmarks/results/v35-replication.json) |
| [V36](../results/hybrid.md#v36-change-the-teacher) | L1-long teaches Echo and Streams | An 80% teacher blend improved both updates. Both original players still solved more puzzles. | [data](../../benchmarks/results/v36-teacher.json) |
| [V37](../results/hybrid.md#v37-spend-fewer-weights-on-each-layer) | Deep Echo | Fourteen narrow layers with a memory trace fit in 462,303 weights but ran slower than Echo on one board at a time. | [data](../../benchmarks/results/v37-costs.json) |
| [V38](../results/hybrid.md#v38-combine-the-ideas-from-the-first-update) | Depth, memory and teacher targets | On one seed, Echo with the teacher gained 99 hits over archive training and led the deeper hybrid by 56. | [data](../../benchmarks/results/v38-hybrid.json) · [trace](../../benchmarks/results/v38-trace.json) |
| [V39](../results/hybrid.md#v39-does-the-teacher-still-help-on-eight-times-the-data) | Teacher replication | At 65,536 training boards, the blend cut Echo’s mean loss by 0.0640 across three seeds. | [data](../../benchmarks/results/v39-replication.json) |
| [V40](../results/teachers.md#v40-do-we-need-two-designs) | Voting across seeds | Voting across three copies gained 0.292 engine points per 100 over single players. | [data](../../benchmarks/results/v40-consensus.json) |
| [V41](../results/teachers.md#v41-can-the-teacher-rank-moves-with-missing-scores) | Unscored moves | Among unscored proposals on 361 boards, L1-long beat voting by 3.44 engine points per 100. | [data](../../benchmarks/results/v41-coverage.json) |
| [V42](../results/teachers.md#v42-did-the-student-pick-better-moves) | Teacher transfer | On a separate 1,024-board panel, the V39 blend gained 1.86 engine points per 100. | [data](../../benchmarks/results/v42-transfer.json) |
| [V43](../results/teachers.md#v43-how-far-should-a-player-look-during-training) | Reply depth | Following eight plies instead of two cost 3.94 times as many calls with no clear gain. | [data](../../benchmarks/results/v43-horizon.json) |
| [V44](../datasets/quality.md#v44-check-the-existing-200m) | Stricter data checks | Material and placement checks left 198,188,257 candidate rows out of 200M. | [data](../../benchmarks/results/v44-audit.json) |
| [V45](../datasets/quality.md#v45-reserve-more-than-attacking-puzzles) | Quiet and defensive puzzles | We reserved 8,192 lines from separate games. Of these, 2,616 start without a check or capture. | [data](../../benchmarks/results/v45-puzzles.json) |
| [V46](../datasets/quality.md#v46-let-the-player-try-any-legal-move) | Four-piece endgames | Echo preserved the best result on 13,671 of 14,232 first moves, including 768 of 855 quiet saves. | [data](../../benchmarks/results/v46-endgames.json) |
| [V47](../training/model-family.md#v47-what-fits-in-half-an-hour) | Equal time or equal data | Holy Hell led on loss at 1M positions. Given the same 1,812 seconds, Blunder led at 8M. | [data](../../benchmarks/results/v47-size.json) |
| [V48](../results/blunder-10m.md) | Blunder at 10M | Blunder gained 415 puzzles since 5M, including 308 from better first moves. | [data](../../benchmarks/results/v48-progress.json) |
| [V49](../datasets/quality.md#v49-can-echo-keep-the-win-after-a-good-start) | Six-turn endgames | Echo preserved 13,258 of 14,232 results through six turns under the first reply order. | [data](../../benchmarks/results/v49-rollouts.json) |
| [V50](../results/blunder-61m.md#how-often-was-the-solution-among-the-top-moves) | Blunder at 61M | Blunder solved 1,584 hard lines. Perfect choices between its top two at every turn could solve 2,651. | [data](../../benchmarks/results/v50-rankings.json) |
| [V51](../training/model-family.md#v51-does-book-catch-up-in-two-hours) | Book versus Blunder | After two hours, Book had 0.02461 lower loss at 19M positions than Blunder at 33.5M. | [data](../../benchmarks/results/v51-training-time.json) |
| [V52](../results/echo2.md#v52-should-every-rival-count-equally) | Echo versus uniform and policy-weighted Echo 2 | Policy weighting cut loss by 0.00910 versus Echo. Equal weights raised it. | [data](../../benchmarks/results/v52-echo2.json) |
| [V53](../results/echo2.md#v53-can-we-make-the-comparison-more-consistent) | Centered Echo 2, comparison on and off | Centering beat Echo by 0.01384 on loss. Enabling the comparison improved loss on all three reused seeds. | [data](../../benchmarks/results/v52-echo2.json) |
| [V54](../results/echo2.md#v54-does-it-work-on-three-new-seeds) | Echo versus centered Echo 2 | At 65,536 boards, Echo 2 gained 0.95 engine points per 100 across three new seeds. | [data](../../benchmarks/results/v54-echo2.json) |
| [V55](../results/echo2-speed.md#v55-cache-the-teacher-once) | L1-long labels on GPU | Labeling ran 11.8 times faster in paired timings. All 65,536 top moves matched the CPU labels. | [data](../../benchmarks/results/v55-teacher.json) |
| [V56](../results/echo2-speed.md#v56-spend-fewer-updates-at-full-depth) | Early single passes | At batch 128, delaying the second pass cut update time by 22.8%. The engine difference was uncertain. | [data](../../benchmarks/results/v56-schedules.json) |
| [V57](../results/echo2-speed.md#v57-can-we-train-just-256-weights) | Frozen Blunder | Training only the 256 comparison weights on 65,536 new boards gave no clear improvement. | [data](../../benchmarks/results/v57-frozen.json) |
| [V58](../results/echo2-speed.md#v58-use-the-saved-time-for-extra-practice) | Replay pilot | Revisiting 12,288 of 65,536 boards improved loss on all three seeds and saved 0.91 seconds per fit. | [data](../../benchmarks/results/v58-replay.json) |
| [V59](../results/echo2-speed.md#v59-does-replay-help-at-one-million-positions) | Echo 2 at 1M, full depth vs replay | Replay saved 5.7% of fit time but raised loss on all three seeds. We skipped the four-hour run. | [data](../../benchmarks/results/v59-million.json) |
| [V60](../results/echo3.md) | Echo 3 learns from complete games | Real outcomes improved predictions over shuffled labels. Carrying move state had little effect on games, and the initial endgame gain did not replicate. | [data](../../benchmarks/results/v60-outcomes.json) |
| [V61](../results/rev2-development.md) | Blunder learns a distribution over legal moves | At 1M, L1-long policy distillation scored 65.53% against archive training and 12.01% against L1-long on the development openings. | [data](../../benchmarks/results/v61-development.json) · [outcomes](../../benchmarks/results/v61-consequences.json) |

## Try a checkpoint

Keep the weights and their JSON record together. Use the [release commands](../../README.md#try-echo) to play a position or the [checkpoint evaluator](../training/model-family.md#recheck-a-checkpoint) to score a model.
