# Where in a game does more training help?

In [640 games against L1-long](../results/v64-suites.md) the 30M Book scored 5.94 percentage points more than the 10M Book. Did the stronger player reach better positions or play better from the same positions? A comparison of games that reach an ending would mix these effects. We can change which player continues a game while holding the board and its full history fixed.

## Design before playing the continuations

Use the 320 four-ply families of the additional development test, with both colors. Every line starts with 14 fixed plies. Play through Black's 30th move (60 plies total) with one Book, then let the second Book make all remaining decisions. Repeat with the two players in reverse order. Reproduce every move before the switch against the corresponding ordinary game. Include games that end early, with the original result. Use the original rules, including immediate draw claims, the 320-ply limit after the opening and half credit for draws. Neither player has access to future moves.

First compare 10M and 30M, then 30M and 60M. The main rival is L1-long. Check transfer against Pawn. Each comparison reuses 2,560 ordinary games and adds 2,560 games with a switch. Use the same 982,214-weight, two-pass players from seed 6411, one greedy forward call per move. The two checkpoints are a diagnostic and are never entered together as a candidate for promotion. The cutoff tests later play, which may include middlegames.

## Pairing

For each opening and seat, call the older player A and the later player B. Let AB be the score when A plays first and B takes over. Compare all four schedules.

* **Later contribution** averages AB minus AA and BB minus BA. Each difference holds the first 30 moves fixed.
* **Earlier contribution** averages BA minus AA and BB minus AB. Each difference holds the continuation player fixed.
* The two contributions add to BB minus AA. Our main contrast is the earlier contribution minus the later one, equal to BA minus AB. A positive value favors upgrading the earlier moves. Report both effects and their individual components even if the contrast is uncertain.

Use all games as the denominator. Average the colors within each opening. For each contrast, apply its coefficients before taking bounds over incomplete games. Resample whole families with the same 20,000 draws as the original comparison. Count the number of games reaching the handoff, changed lines, improved results and worse results for each fixed prefix player. Keep these counts separate from the unconditional scores.

These comparisons use observed opponents, published starts and a shared training seed. They cannot establish longer planning, distinguish every chess phase or measure the effect of changing the training distribution. Keep the independent material sealed.

## Reproduce

Use the [local shell](v64-local.md#local-reproduction) with the [expanded games](../results/v64-suites.md) at the requested budget. The [CPU evaluator](../../benchmarks/reporting/v64_switch.py) binds both policies and their original matches to every comparison. A `STOP` file in `$W/v64/switch/6411` interrupts this study alone. Repeating the command resumes from completed opening blocks.

```sh
nice -n 13 "$P" -Bu -m benchmarks.reporting.v64_switch --work "$W" --through 30 --execute
V64_SWITCH_WORK="$W" V64_SWITCH_THROUGH=30 nice -n 13 "$P" -B -m unittest tests.reporting.test_v64_switch
```

Set both budgets to 60 for the second comparison. The tests replay all saved move histories, check the first part of each switched game against the corresponding ordinary game and reproduce the previously observed total change and its interval. Omit `--execute` to read only complete blocks.
