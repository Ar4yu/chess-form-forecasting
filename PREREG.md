# PRE-REGISTRATION: the untouched final test (January–February 2018)

> **Awaiting Aaryaman's approval.** Revised 9 Nov 2026 (evening), before approval, after Prof. Preciado's feedback and the no-form simulation; every change is listed in section 7. **Amended 16 Nov 2026** (section 9): the primary state is now finished-games-only, on instructor feedback of 12 Nov, before any final test; the approval status is unchanged. **Amended 29 Nov 2026 (section 10)**, after instructor feedback of 25 Nov, before any 2018 data. Nothing below has been run. January–February 2018 has not been downloaded or looked at. Once approved, this file is frozen: any later change gets a new dated section explaining why, written *before* the data are opened. The git commit that adds this file timestamps it.

Written 9 Nov 2026 (overnight run, batch 6), after all exploratory work on April–December 2017. Repo: this repository.

## 1. Why this exists
Everything on June–December 2017 has been looked at many times: about 320 cells of tables, several definitions changed after seeing results (the baseline fix, idle time instead of start-to-start gap, established players), and two kernel time scales chosen on validation months. Those results are **exploratory**. This file fixes, in advance, the few tests that will be run **once** on data that played no part in choosing them. Their results are **confirmatory**, whatever they show.

## 2. Hypotheses (three, primary first), stated as predictive gains
All three are one-sided and tested as one family with Holm's correction at α = 0.05. "Log-loss" is the expected-score log-loss (draw = ½). The fast state is a *predictive* latent state; nothing here tests a psychological mechanism.

**H1 (primary): the fast state adds predictive value beyond the slow state, by more than a no-form pipeline can produce.**
- **Comparison:** on January–February 2018, the two-state filter (B2 + fast state + slow state) vs the slow-only filter (B2 + slow state).
- **Estimand:** the mean over scored test rows of [log-loss(two-state) − log-loss(slow-only)].
- **H1 predicts** that it is below −m, where **m is the no-form margin**: the largest spurious gain that the same comparison produced in any replication of the no-form simulation (`scripts/false_positive_sim.py`; frozen in `results/prereg_frozen.json`). This is needed because, tested against zero, the comparison is "significant" in most no-form replications where the rating over-reacts (`results/false_positive_sim_f100.md`).
- **H1 is supported only if, in addition,** the fast state's fitted weight is positive in Blitz (the largest pool), the sign a fast state predicts.

**H2: the forecast error after streaks depends on idle time, within player.**
Among established players, in a player-fixed-effects regression, the post-loss residual gap (after 2+ losses vs after 0 losses) in quick returns (idle ≤ 10 min) minus the same gap in slow returns (idle > 1 h) is negative, after subtracting the regression's mechanical bias. H2 predicts < 0. (This describes where the rating's forecast errs; it is not a test of tilt.)

**H3: the adaptive filter forecasts better than the course baseline.**
The two-state filter has a lower mean log-loss than B2 on January–February 2018. H3 predicts < 0.

**Secondary (reported with intervals and one-sided p, not in the Holm family):**
- **The win/draw/loss forecast:** an ordered logit on B2's inputs, with and without the two states, scored by multiclass log-loss and the ranked probability score. Each predicts < 0 for "with minus without".
- **Also:** the same as H2 for wins (predicted > 0); per-pool versions of H1; the fast-state weights per pool; the key figure and the idle-time table for January–February 2018; Brier scores.

## 3. Frozen choices (chosen on 2017 validation months; not to be re-chosen)
| item | frozen value | where it was chosen |
|---|---|---|
| fast τ | **30 minutes = 1,800 s** (half-life 20.8 min) | pooled two-kernel validation profile, `draft/form_kernel2.md` |
| slow τ | **2 days = 172,800 s** (half-life 1.39 days) | same |
| residuals r_k in the form term | score − B2 fitted on **April 2017 only** (per pool, the coefficients in `results/prereg_frozen.json`) | `scripts/form_kernel.py` |
| model fitting | per pool (Bullet, Blitz, Classical); logistic regression by Newton/IRLS with ridge 1e-4 on the mean log-loss; draws as y = ½ | `src/form.py` |
| training data for H1 and H3 | **all of April–December 2017** | — |
| features | B2: (rating gap)/400, white. Form: form(τ) = Σ r_k·exp(−Δt_k/τ) over the player's earlier games in the same pool **that had ended by this game's start** (estimated end = start + clock time both sides used; amended 16 Nov, section 9), Δt in seconds between game starts, history carried from April 2017 | `src/form.py` (`form_features_finished`) |
| established player (H2) | replayed Glicko-2 RD < 110 before the game (Lichess's provisional cut); replay continued through January–February 2018 with the same code | `scripts/glicko_replay.py` |
| idle time (H2) | this game's start − previous game's clock-estimated end, same player and pool | `scripts/build_extra.py` |
| quick / slow (H2) | idle ≤ 600 s / idle > 3,600 s (the `pd.cut` bins used in 2017) | — |
| H1 no-form margin m | the largest spurious H1 gain in the no-form simulation, read from `results/prereg_frozen.json` (`h1_null_margin`) | `scripts/false_positive_sim.py`, `scripts/freeze_prereg.py` |
| rows scored | **every test row** (amended 16 Nov, section 9; before that: all except the rows where an earlier game was still running at the start, 1.07% of 2017 rows) | `scripts/final_test.py` |
| win/draw/loss model (secondary) | ordered logit per pool on gap/400 and white, ± the two states, fitted on April–December 2017 | `src/outcome3.py` |
| streak definitions | consecutive losses (wins) in the same pool, earlier games only, a draw ends both, capped at 6; history carried from 2017 | `src/data.py` |
| H2 regression | residual (score − B2 fitted on Apr–Dec 2017) on: class dummies (quick, medium, slow; quick omitted), class × [2+ losses], player fixed effects; rows with 0 or 2+ losses (the same model as `scripts/timescale_confounds.fe_streak_by_class`) | `src/fe.py` |
| H2 bias correction | subtract the mean of the same estimate over **5** simulations of the B2 null (results drawn from B2, streaks rebuilt), seeds 0–4 | `scripts/timescale_checks.py` |

## 4. Tests and decision rules
- **Uncertainty:** a two-way (player × opponent) bootstrap, 1,000 resamples, seed 0. Every username gets a Poisson(1) weight; a row's weight is the product of its player's and opponent's weights. So a game between two cohort players moves as one, and so do all games against one opponent. For H2 the bootstrap refits the weighted regression on each resample. (In 2017 these intervals are 1.2–1.9× wider than the player bootstrap; `draft/dependence_check.md`.)
- **Test statistic:** z = (estimate − null value) / bootstrap standard error, with null value −m for H1 and 0 for H2 and H3; one-sided p = Φ(z) (all three predict below the null value).
- **Multiple testing:** Holm over {H1, H2, H3} at family-wise α = 0.05.
- **Support:** a hypothesis is supported if its Holm-adjusted p < 0.05 (for H1, also a positive Blitz fast weight). **Failure:** otherwise, reported as "not replicated out of sample", with the estimate and its 95% interval. A wrong-signed estimate is reported as such.
- **Effect sizes reported regardless:** H1 and H3 in nats per game and as a share of B2's gain over the raw rating; H2 in points per game and in rating points (0.01 ≈ 7 points; `results/rating_points.md`).
- **What would count against the form story:** H1 fails (no out-of-sample value in the fast term) **and** H2 fails. One of the two failing is a partial replication and will be described as one.

## 5. Data steps, restated so they can't drift
1. Stream `lichess_db_standard_rated_2018-01.pgn.zst` and `-02` from https://database.lichess.org/ through `scripts/fetch_month.sh` (no retries mid-stream; `set -o pipefail`). Never save the compressed file. Check every month's total count against the count Lichess publishes, **before** any analysis.
2. **Cohort:** sha1(lowercase username) mod 40 == 0 (`src/pgn_stream.py`, `COHORT_K = 40`). Keep every game with a cohort player.
3. **Pools:** keep games rated in the pool that continues the 2017 8–25-minute rating, under whatever name the 2018 dumps use ("Classical", "Standard" or "Rapid"), mapped to Classical; Bullet and Blitz as named. **Gate, using ratings only, not results:** for players active in both December 2017 and January 2018, the first January rating in the mapped pool must correlate above 0.95 with the last December rating in the 2017 Classical pool. If the gate fails, stop and write a dated amendment before looking at any outcome. The 25-minute-plus pool is set aside, as in November–December 2017.
4. **Rows:** one per (cohort player, game); drop games with fewer than 2 plies or a missing rating; target = score (1, ½, 0).
5. **Exclusions:** none beyond step 4. All rows count for H1 and H3; established players only for H2.
6. Histories (streaks, form, Glicko-2 replay, idle time) continue from 2017 without a reset.

## 6. What is run, in order, once
```
scripts/fetch_month.sh 2018-01 && scripts/fetch_month.sh 2018-02
.venv/bin/python -m scripts.final_test      # written and committed BEFORE the fetch; it reads results/prereg_frozen.json
```
`scripts/final_test.py` is written and committed before the data are fetched. It does exactly sections 3–5 and writes `results/final_test.md`. It is run once; if it crashes, it is fixed **without looking at any outcome** and rerun, and the fix is logged.

## 6b. Dry run and expected precision (done 9 Nov, on exploratory data)
`scripts/final_test.py --dry-run` trains on April–November 2017 and tests on December 2017. That month is already exploratory, so this is a code check, not evidence; it is in `results/final_test_DRYRUN.md`. It ran end to end.

One month (756k rows) gave bootstrap standard errors of the following. The revised script (two-way intervals, overlap rows not scored, H1 against the margin) was dry-run again on 9 Nov, evening.

| | first dry run (player bootstrap) | revised dry run (two-way) |
|---|---|---|
| H1 | 0.00003 nats | 0.00004 nats |
| H2 | 0.0037 points | 0.0061 points |
| H3 | 0.00005 nats | 0.00006 nats |

In the revised dry run (rerun with the full-size margin m = 1.65 ×10⁻⁵), December's estimates were H1 −0.00022 (z = −4.7 against the margin), H2 −0.018 (bias-corrected two-way interval [−0.028, −0.004], z = −2.9) and H3 −0.00036 (z = −5.7). The win/draw/loss secondary was −0.00037 multiclass log-loss. December is exploratory, so these are code checks, not evidence. January–February 2018 should have roughly twice the rows. H2 is the least powered test under two-way intervals. With SE ≈ 0.0061/√2 ≈ 0.0043 on two months and a true value of −0.016, its power is Φ(3.7 − 2.13) ≈ 0.94 even at Holm's strictest level (α/3).

**Dry run of 16 Nov 2026 (after the section 9 amendment; finished-games-only state, every row scored, m = 1.68 ×10⁻⁵).** It ran end to end on December 2017 (`results/final_test_DRYRUN.md`, git f0373bd): all 755,935 test rows scored (6,170 had an earlier game still running, which is left out of their state); H1 −0.00023 (z = −4.7 against the margin, Blitz fast weight +0.087), H2 −0.018 (interval [−0.028, −0.005], z = −3.1), H3 −0.00036 (z = −5.3); win/draw/loss secondary −0.00038. The three secondary end-time rows printed: +5 min −0.00010, clock-bound −0.00007, rating-confirmed −0.00022. As before, December is exploratory, so this is a code check and not evidence.

**Dry run of 30 Nov 2026 (after the section 10 amendment; commit 54201af).** It ran end to end on December 2017 (`results/final_test_DRYRUN.md`): H1 −0.00023 and H3 −0.00036, unchanged as expected, since the fixed replay does not touch them; H2 −0.0177 (interval [−0.027, −0.004], z = −3.0); the gate fallback, dependence and equivalence lines print (shared-game rows 2.54%, two-way H1 interval 1.51 times the player-only width). Its output is identical, line for line, to the organiser's scratch-worktree precheck of 29 Nov. As before, this is a code check on an exploratory month, not evidence.

## 7. Revision of 9 Nov 2026 (evening), before approval and before any 2018 data
Written after Prof. Preciado's proposal feedback (`references/preciado_feedback_2026-11-09.md`) and the no-form simulation. January–February 2018 is still not downloaded. Changes:

1. **Framing:** hypotheses are stated as predictive gains; H2 is described as where the rating's forecast errs, not as tilt.
2. **H1 against the no-form margin m, not zero.** In the full-size no-form simulation (all cohort players: 200 replications where the rating reacts like Lichess's, 200 where true strength drifts and the rating lags, 100 with nothing to find), the two-state vs slow-only comparison was "significant" against zero in 100% of "rating reacts" and 78% of "strength drifts" replications, with tiny gains (median −0.09 and −0.04 ×10⁻⁴) and a fast τ at the 2-hour grid edge. The real data's gain is −2.02 ×10⁻⁴. Testing against zero would let a rating artefact pass. **m = 1.65 ×10⁻⁵ nats per game**, the largest of the 500 spurious gains, frozen in `results/prereg_frozen.json` (`results/false_positive_sim_f100.md`). A first run on half the players gave m = 1.96 ×10⁻⁵ (`results/false_positive_sim_f50.md`); full size is used because the final test uses all players.
3. **H1 also requires a positive Blitz fast weight,** the sign a fast state predicts. (The artefact can produce either sign.)
4. **Two-way intervals** (player × opponent) replace the player bootstrap.
5. **Rows whose features used a still-running earlier game are not scored** (1.07% in 2017; dropping them changed nothing there).
6. **The win/draw/loss forecast is added as a secondary test.**
7. **H2's class boundary is written as the 2017 code had it** (idle ≤ 600 s is quick), and its regression now comes from `src/fe.py` (the same model, with weights).
8. **The report prints H2's interval** (two-way percentile interval, shifted by the same mechanical bias as the estimate). Before this it printed only the standard error; the test itself (z from the standard error) is unchanged.

`scripts/final_test.py` is revised to match, and dry-run again on December 2017 (`results/final_test_DRYRUN.md`).

## 9. Amendment of 16 Nov 2026, before approval and before any 2018 data
Written after Prof. Preciado's feedback on the baseline checkpoint (12 Nov 2026, verbatim in `references/preciado_feedback_2026-11-12.md`): "Make finished-game availability primary: the current end times are estimates, and an unfinished earlier game cannot update the next game's state." January–February 2018 is still not downloaded, and no final test has been run. The approval status in section 8 is unchanged by this amendment. Changes:

1. **The primary state is finished-games-only.** A game's surprise enters a player's state only once that game has ended (estimated end = start + clock time both sides used). Section 3's "features" row is amended to say so. Code: `src/form.py` (`end_times`, `form_features_finished`), used by `scripts/final_test.py`.
2. **Every test row is scored.** This replaces item 5 of section 7 ("rows whose features used a still-running earlier game are not scored"). Nothing is dropped; time forfeits and resignations are ordinary results.
3. **The no-form margin m is re-frozen from the simulation run on the finished-games-only state** (`results/false_positive_sim_f100_finished.md`; same 500 no-form replications and seeds). **m = 1.68 ×10⁻⁵ nats per game** (was 1.65 ×10⁻⁵ on the old state), frozen in `results/prereg_frozen.json` on 16 Nov. Run by run, no no-form gain moved by more than 0.006 ×10⁻⁴. Checked by split halves (m from one half of the runs, tested on the other): the calibrated test fired in 0 of the held-out no-form runs, against 71% for the test against zero.
4. **End-time sensitivity is a pre-specified secondary output** (reported with two-way intervals, not tested, not in the Holm family): the H1 quantity under "estimated end + 5 minutes", under the clock-bound end (start + the most both clocks could have run + 1 minute), and under the rating-confirmed rule ("certain only": a game counts once the next game's pre-game rating includes its rating change, otherwise after the clock-bound end + 1 minute). On 2017 data the fast state shrinks under these rules because they also discard results the player did know (`results/endtime_sensitivity.md`); the pre-specified reading is that H1's sign should not flip under any of the three.
5. **The time scales stay frozen at 30 minutes and 2 days.** Re-running the selection on the finished-games-only state (`draft/form_kernel2.md`, 16 Nov) picks the same pair on the pooled validation months, so nothing is re-chosen.
6. **Multiplicity and selection rules, restated in one place** (no change of substance from sections 2–4):
   - **Estimand.** H1 and H3 are differences in *expected-score* log-loss, with a draw coded ½. This is not a forecast of the win/draw/loss distribution. The three-outcome forecast is a separate, secondary estimand, scored by multiclass log-loss and the ranked probability score.
   - **How many confirmatory tests:** three (H1, H2, H3), one-sided, one family. **H1 is the primary one;** the paper's main claim stands or falls with it.
   - **Multiplicity:** Holm's step-down correction over the three at family-wise α = 0.05. A hypothesis is "supported" only on its Holm-adjusted p-value (H1 also needs a positive Blitz fast weight).
   - **Intervals:** 95% two-way (player × opponent) bootstrap percentile intervals, 1,000 resamples, seed 0, reported unadjusted next to the Holm decision.
   - **Everything else is secondary or descriptive** (win/draw/loss, per-pool H1, wins version of H2, Brier, end-time rules, figures): reported with unadjusted intervals, labelled as such, and never described as "significant".
   - **Selection.** τ was chosen on the pooled 2017 validation months (May–November, each scored by models fitted on earlier months only), never on the month being tested, and is frozen. The surprise model is fitted on April 2017 only. No model, feature, time scale, margin or row rule is chosen on January–February 2018.

`scripts/final_test.py` is revised to match and dry-run again on December 2017 (`results/final_test_DRYRUN.md`). The earlier outputs are kept in `results/old_state_2026-11-15/`.

## 10. Amendment of 29 Nov 2026, before approval and before any 2018 data

Written after Prof. Preciado's feedback on the early paper draft (25 Nov 2026, verbatim in `references/preciado_feedback_2026-11-25.md`), which asks to finalise the protocol and run the held-out comparison once for 30 Nov. January–February 2018 is still not downloaded, and no final test has been run. This section replaces the unapproved proposal of 23 Nov (`PREREG_AMENDMENT_PROPOSED_2026-11-23.md`). Changes:

1. **The no-form margin stays as frozen, and a fourth no-form world does not touch it.** m = 1.68 ×10⁻⁵ nats per game (`results/prereg_frozen.json`, `h1_null_margin`), from the three simulated worlds of section 9 item 3 (ratings fixed, rating reacts, strength drifts). A fourth world, skill that changes within a session (warming up, tiring), has not been built. It will not change m, H1, H2, H3, the Holm family or any support decision, whatever it shows and whenever it is run. If it is run, it uses the same pipeline and seeds scheme as `scripts/false_positive_sim.py`, it is reported as exploratory in an appendix with its spurious gains plotted next to m, and every drift size tried is reported. If its spurious gains exceed m, the paper says that the margin does not cover within-session drift; the H1 decision is not revisited.
   **How m is read.** m is conditional on the three simulated worlds. It is not protection against every no-form explanation. "H1 supported" means "the fast state's out-of-sample gain is larger than anything the three no-form worlds produced, and has the sign a fast state predicts". It does not mean that form exists. The 71% figure (the zero-gain test firing in no-form runs where the rating's errors are genuinely predictable) is a warning against reading a predictive gain as evidence of form. It is not a failure of that test's type-I error rate for its own null of zero gain.

2. **Equivalence test if H1 is not supported (secondary, outside the Holm family).** If H1 is not supported, the H1 quantity is tested for equivalence to zero by two one-sided tests (TOST) with bound **Δ = 1.0 ×10⁻⁴ nats per game**, which is half of the 2017 exploratory H1 gain (−2.0 ×10⁻⁴). Equivalence is concluded only if the 90% interval, estimate ± 1.645 × the two-way bootstrap standard error, lies inside (−Δ, +Δ), i.e. both one-sided p-values are below 0.05. The conclusion is worded as "any fast-state gain is smaller than half of the 2017 estimate", never as "no effect". If equivalence is not shown, the 95% interval is reported with the effect sizes it rules out. `scripts/final_test.py` prints this line on every run; it is read only if H1 is not supported.

3. **Continuity gate for every pool, and what happens if one fails.** The ratings-only check of section 5 step 3 is applied to all three pools. Classical: the label holding the 8–25 minute games, mapped to Classical, against December 2017's Classical, as before. Blitz and Bullet: the same-named pool, first January rating against last December rating, for players active in both months. Each correlation must exceed 0.95. Results are not read for the gate.
   - If **Blitz** fails, the run stops before any outcome is read and a dated amendment is written (H1 needs the Blitz fast weight).
   - If **Bullet or Classical** fails, that pool is dropped from H1–H3 and from the secondary outputs, and only its row count is reported. The Holm family stays {H1, H2, H3} and m is not re-simulated; the paper says m was simulated on all three pools.
   - Code check on 2017 ratings only (29 Nov, no 2018 data, no results used), with October 2017 in the role of December and November 2017's raw labels in the role of January: the gate found "Standard" as the 8–25 minute label, Classical continuity 0.965, Blitz 0.974, Bullet 0.970.

4. **The Glicko-2 replay used by the final test is the fixed one of 23 Nov.** The RD replay behind H2's established-player filter (RD < 110) is `replay(rows, safe=True)` in `scripts/glicko_replay.py`: a (player, pool) seen for the first time starts at RD 350, and in a game between two sampled players both rows read the opponent's pre-game state. H1 and H3 do not use RD. On 2017 June–December the median replayed RD is 76.1 under either version.

5. **Uncertainty: how shared games and repeated roles are handled** (restates section 4 and section 9 item 6 precisely; no change to the computation).
   - **Unit.** A row is one (sampled player, game). The estimands are means over scored test rows, so a game between two sampled players contributes two rows, one from each side, as it always has.
   - **Bootstrap.** Two-way (player × opponent) bootstrap with product Poisson weights (Owen and Eckles, 2012), 1,000 resamples, seed 0. Every username gets one weight u ~ Poisson(1) per resample, **whatever role it appears in**: a sampled player who is also another sampled player's opponent has a single weight that multiplies every row they appear in, on either side. A row's weight is u(player) × u(opponent). The two rows of a game between two sampled players therefore always carry the same weight and move together, and all games against one opponent move together.
   - **What it covers and what it does not.** It covers dependence within players, within opponents and between the two rows of a shared game. It does not cover uncertainty in the models fitted on April–December 2017, which are held fixed (the comparison is of two fixed forecasts on a held-out window), nor in m, which is a frozen constant. For H2 the fixed-effects regression is refitted on every resample, as before; the spread of the 5 mechanical-bias simulations is printed next to H2 but not added to its standard error.
   - **Reported alongside, not tested:** the number and share of scored rows from games with two sampled players, the number of sampled players who also appear as an opponent, and H1's 95% interval under the player-only bootstrap, for comparison with the two-way interval used by the test.

6. **End-time convention for the confirmatory tests.** H1, H2 and H3 use one convention only: a game enters a player's state once its estimated end has passed, estimated end = start + the clock time both sides used (section 9 item 1). The other rules of section 9 item 4 stay secondary and untested. Two statements are fixed now so that they cannot be adjusted after the result:
   - **Rating confirmation is a documented proxy, not proof.** The rating-confirmed rule shows only that, in the dump's records, a game's rating change had been applied when the next game in the same pool was created. That is evidence the earlier game had ended in the server's records, not that the player had seen the result. It says nothing when the rating did not move, and for a player's last game in a pool; together about 2% of consecutive pairs (2.1% in 2017) fall back to the clock bound, which is itself not certain (lag compensation, added time). It also relies on the dump's pre-game ratings, which chain exactly in 98.9% of 2017 pairs. Fixed buffers and the clock bound likewise do not guarantee that a result was available or seen.
   - **The half-life is conditional on the convention.** The frozen fast τ of 30 minutes gives a half-life of τ ln 2 ≈ 20.8 minutes under the estimated-end convention. On 2017 validation months, re-selecting τ under the +2, +5 and +10 minute buffers or the clock bound picks 1–2 hours instead, and the rating-confirmed rule picks 30 minutes again (`results/endtime_sensitivity.md`). Any half-life quoted in the paper names the convention it belongs to. τ is not re-chosen on 2018.

7. **Multiplicity is unchanged.** Three confirmatory tests (H1 primary, H2, H3), one-sided, one family, Holm's step-down at family-wise α = 0.05, exactly as in section 9 item 6. Nothing added in this section enters the family: the equivalence test (item 2), the dependence counts (item 5), the end-time rows, the fourth world (item 1) and every secondary output keep unadjusted intervals and are never called significant.

8. **Units.** Log-loss differences are reported in nats per game. H2 and every effect size in the prose and the worked example are in **expected-score points** (1 point = a whole game's score; a draw is ½). Win-probability points are used only when reporting the separate win/draw/loss model.

9. **Provenance.** `results/prereg_frozen.json` records `"written_at_git": "4f76b60+uncommitted"`; the file as frozen is committed in `f0373bd`, and its values (m, τ, the April B2 coefficients) are unchanged since. The approval line in section 8 names the commit that adds this section together with the matching `scripts/final_test.py`, and that commit is tagged `prereg-approved-2026-11-29`.

`scripts/final_test.py` is revised to match (pool gate for all three pools and its fallback, `replay(..., safe=True)`, the equivalence line, the dependence line, the spread of the H2 bias simulations) and dry-run again on December 2017 (`results/final_test_DRYRUN.md`) before the 2018 fetch.

## 8. Approval
- [x] Aaryaman has read this file and approves it (date, and the git hash of the approved version): Mon 30 Nov 2026, about 1:00 AM ET (his reply in the organiser chat: "approved as recommended", covering the approval packet `APPROVAL_PACKET_2026-11-29.md` and section 10), 54201af (tag prereg-approved-2026-11-29), including section 10. prereg_frozen.json as committed in f0373bd.
