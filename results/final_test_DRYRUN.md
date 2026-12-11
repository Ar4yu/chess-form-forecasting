# Final test (DRY RUN on December 2017: code check only, not a result)

Pool gate: skipped in the dry run (December 2017 already mapped).

Test rows: 755,935; scored: 755,935 (all; finished-games-only state, 6,170 rows had an earlier game still running at the start and that game is left out of their state) (7,236 players). H2 rows: 555,086. H2 raw -0.0214, mechanical bias (mean of 5 B2 nulls) -0.0037 (sd across the 5 nulls 0.0030; not added to H2's standard error). H1 no-form margin 1.68e-05. Fast-state weights (two-kernel fit): Blitz +0.087, Bullet +0.039, Classical +0.192 (H1 also needs Blitz > 0).

Intervals and standard errors: two-way (player x opponent) bootstrap, 1,000 resamples, seed 0.

| hypothesis                                                         |   estimate |       lo |       hi |       se |   null value |        z |   p one-sided (predicts < 0) |   Holm p | supported (Holm p < 0.05)   |
|:-------------------------------------------------------------------|-----------:|---------:|---------:|---------:|-------------:|---------:|-----------------------------:|---------:|:----------------------------|
| H1: two-kernel minus slow-only (log-loss)                          |   -0.00023 | -0.00031 | -0.00013 | +0.00004 |     -0.00002 | -4.71752 |                     +0.00000 | +0.00000 | True                        |
| H2: within-player post-loss gap, quick minus slow (bias-corrected) |   -0.01770 | -0.02740 | -0.00412 | +0.00592 |     +0.00000 | -2.98944 |                     +0.00140 | +0.00140 | True                        |
| H3: two-kernel minus B2 (log-loss)                                 |   -0.00036 | -0.00049 | -0.00022 | +0.00007 |     +0.00000 | -5.33685 |                     +0.00000 | +0.00000 | True                        |

Dependence (PREREG section 10, B): 19,178 scored rows (2.54%) are from games with both players sampled (two rows per game, always the same bootstrap weight); 3,624 of 7,236 sampled players also appear as another sampled player's opponent (one weight per username, whatever the role). H1 95% interval two-way [-0.00031, -0.00013] vs player-only [-0.00029, -0.00017] (width ratio 1.51; for comparison only).

Equivalence (secondary; read only if H1 is not supported; PREREG section 10, A1): TOST at Δ = 1.0e-04 nats per game, 90% interval -0.00030 to -0.00015 (estimate ± 1.645 two-way SE), p = 0.9978: not shown equivalent.

Secondary (reported, not in the Holm family):

| secondary                                                                 |   estimate |       lo |       hi |       se |   p one-sided (predicts < 0) |
|:--------------------------------------------------------------------------|-----------:|---------:|---------:|---------:|-----------------------------:|
| win/draw/loss (ordered logit): two states minus none, multiclass log-loss |   -0.00038 | -0.00051 | -0.00023 | +0.00007 |                     +0.00000 |
| same, ranked probability score                                            |   -0.00018 | -0.00024 | -0.00011 | +0.00003 |                     +0.00000 |

End-time sensitivity of the H1 quantity (two states minus slow only; reported, not tested):

| end-time rule (secondary)                  |   H1 quantity |       lo |       hi |       se |   Blitz fast weight |
|:-------------------------------------------|--------------:|---------:|---------:|---------:|--------------------:|
| estimated end + 5 min                      |      -0.00010 | -0.00016 | -0.00005 | +0.00003 |            +0.08009 |
| clock-bound end + 1 min                    |      -0.00007 | -0.00012 | -0.00002 | +0.00003 |            +0.07111 |
| rating-confirmed, else clock-bound + 1 min |      -0.00022 | -0.00030 | -0.00012 | +0.00004 |            +0.08672 |

_Provenance: `.venv/bin/python -m scripts.final_test --dry-run`, seed 0, git 8a109ca+uncommitted, run 2026-11-30 01:06._
