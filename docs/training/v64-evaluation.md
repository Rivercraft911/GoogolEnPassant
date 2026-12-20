# Evaluating finished Book schedules

Use this CPU check to compare the [V63 forecasts](../results/rev2-laws.md) with a finished 10M, 30M or 60M Book on the [revised training selection](../datasets/rev2-supply.md). The comparison uses 982,214 weights, two passes through four shared blocks and one greedy network call per move. These are development measurements. The release decision needs separate games, tactics and endgames.

## Run one comparison

From the checkout on the SSD, choose a finished fit and any earlier budgets of the same training seed. The example compares 30M with 10M.

```sh
export PYTHONPATH="$PWD/src:$PWD"
W="$PWD/../work"
P="$W/.venv/bin/python"
S="$W/v64/scale"
E="$W/v64/scale-eval"
mkdir -p "$E"
export TMPDIR="$E"
"$P" -B -m benchmarks.reporting.v64_endpoints --work "$W" \
    --fit "$S/book-6411-30m" --previous "$S/book-6411-10m" \
    --out "$E/book-6411-30m.json"
```

For 10M, omit `--previous`. For 60M, repeat `--previous` for 10M and 30M to measure both direct matches. Add `--loss-only` and use a separate output filename to skip all games. The runner uses one CPU process and limits numerical library threads to one.

The [runner](../../benchmarks/reporting/v64_endpoints.py) checks the inference weights, schedule, training manifest and teacher audit. It checks the local runner's request and completion receipts when present. Earlier runs must match the seed, initial weights, data prefix and permutations. A shared run must preserve the earlier training history up to the start of its decay. Intermediate snapshots from a longer schedule are ineligible.

Match records stay in `$E/matches/SEED`. Each player faces Pawn and L1-long and the largest budget faces each smaller one. Each pairing uses 192 games. A 30M vs 10M report includes 960 games, of which 384 can come from the previous 10M report. The 60M report with both earlier fits includes 1,536 games. Never sum reports as independent trials.

Rerun the same command after an interruption. The evaluator replays completed 32-opening blocks, including both colors, and plays missing blocks. It checks for `$W/v63/control/STOP`, `$W/v64/STOP`, `$E/STOP` and the [original study's stop files](../../benchmarks/reporting/rev2_endpoint_games.py). It never overwrites a different completed report.

## Read the report

- **Policy error.** `fits` records KL divergence and cross-entropy in nats on the 8,192 V59 development boards. The target mixes 80% L1-long and 20% archive probabilities over legal moves. Inference uses CPU batches of 64 for the teacher and 128 for Book.
- **Forecasts.** Each fit's `comparison` reads [the original estimates](../../benchmarks/results/v63-laws.json) without refitting. At 10M, `observed_v63` compares with the old five-seed average on a different training selection. At 30M and 60M, the three assumed floors predict both KL and game score. The steady log-odds trend predicts only game score. Errors are absolute, measured in nats or percentage points.
- **Games.** `games.scores` covers both fixed opponents. `games.direct` scores the larger budget against each earlier fit. `games.changes` subtracts the earlier score against a common opponent from the later one on each opening. Scores and changes are fractions. A draw earns half a point. `attempted` includes every game that reaches the 320-ply cap after the opening. `completed` counts wins, draws and losses. Each unresolved result contributes zero to the lower bound and one to the upper bound. Its match has no point estimate.
- **Uncertainty.** Both colors use the 96 opening histories from the original development study. The 95% intervals use 20,000 bootstrap draws over the 50 four-ply families. They condition on the fitted players. The budgets share one seed. Their intervals do not measure training variance.

This tool leaves the reserved opening suites, puzzles and endgames untouched. Apply the [separate confirmation protocol](rev2-confirmation.md) with fresh material before promotion. A lower policy error alone cannot establish a gain in play.

## Check against existing games

The optional smoke test recomputes V59 for the unsealed 10M Book at seed 6371. It replays the 384 stored development games, checks the historical receipts and verifies the first batch of decisions for each player. It starts no new games. Use the same shell setup as above.

```sh
V64_SMOKE_WORK="$W" VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    "$P" -B -m unittest tests.reporting.test_v64_endpoints
```

## Complete puzzle lines and ending conversions

Use the same finished directories and earlier budgets as in the match report. This additional CPU evaluation runs only on the familiar development panels.

```sh
"$P" -B -m benchmarks.reporting.v64_panels --work "$W" \
    --fit "$S/book-6411-30m" --previous "$S/book-6411-10m"
```

Each `$E/book-SEED-BUDGETm-panels.json` reports archive agreement and loss on 8,192 boards, complete solutions on 10,000 public lines and conversion and defense on 256 won and 256 drawn endings. The loss here uses archive labels. The match report computes KL against the teacher blend. The two objectives have different numerical scales. Earlier cases are cached by model and protocol. Paired intervals resample cases together across budgets and condition on one training seed. Repeated use of the same panels makes these exploratory diagnostics.

## Combine the forecasts and games

After the [early forecasts](v64-forks.md) and both reports for every finished main budget are available, use this command with the largest available point. The run accepts 10, 30 or 60 million positions.

```sh
nice -n 13 "$P" -B -m benchmarks.reporting.v64_laws --work "$W" --seed 6411 --through 10
```

The [aggregator](../../benchmarks/reporting/v64_laws.py) checks the saved forecasts, identities and repeated observations and retains every distinct match once. The last original report omits the earlier 30M against 10M match. At 60M, expect nine distinct matches with 192 games each. Report each forecast's absolute error. The signed residual is the measured policy KL minus the forecast. Include the forecasts at 180M without treating them as results. Adjacent logarithmic slopes describe changes within one trajectory. They cannot establish the limiting error or the model's playing strength against a new opponent.

Actual student visits exclude inherited history. The full series with three short schedules uses 73.5M visits and 60M distinct labels, compared with 114M visits and the same labels from six independent fits. The first 10M labels already existed on disk. The cost summary charges their original generation time once for a comparison from scratch. Teacher seconds are included in the total preparation time. No timing here includes the cost of playing the games.

The [early match forecasts](v64-forks.md#predict-match-scores-before-playing-the-10m-games) must be saved before the first 10M games. The combined report checks their early KL values and compares score predictions with the observed development games on the same opening families. These 1,536 early games are separate from the 1,728 distinct games at 10M, 30M and 60M. When a predicted or observed score has bounds, the minimum absolute error is the distance between the intervals, or zero if they overlap. The maximum error uses their most distant endpoints. Both are expressed in percentage points. The bounds propagate capped games and are separate from the opening-family confidence intervals.

The secondary changes from the 2M, 4M and 8M baselines reuse both rivals' receipts. The code verifies each player's weights, the opening book and the recorded games, then resamples the same opening families after subtracting scores within starts. These estimates are descriptive. The budgets share training history and an evaluation panel. To reproduce the aggregate report and check its differences on the original SSD, use `V64_SERIES_WORK="$W" "$P" -B -m unittest tests.reporting.test_v64_laws`.
