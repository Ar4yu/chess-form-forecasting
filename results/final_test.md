# Final test (January-February 2018, run once)

Pool gate: label holding the 8-25 minute games = 'Standard' (100.0% of its games in that range); rating continuity with December's Classical: correlation 0.959 over 32,992 players (must exceed 0.95). Mapping: {'Bullet': 'Bullet', 'Blitz': 'Blitz', 'Standard': 'Classical', 'Classical': 'Classical25plus'}. Same-name continuity (must exceed 0.95): Blitz 0.972, Bullet 0.968.

Test rows: 1,675,922; scored: 1,675,922 (all; finished-games-only state, 12,525 rows had an earlier game still running at the start and that game is left out of their state) (10,089 players). H2 rows: 1,231,982. H2 raw -0.0158, mechanical bias (mean of 5 B2 nulls) -0.0034 (sd across the 5 nulls 0.0015; not added to H2's standard error). H1 no-form margin 1.68e-05. Fast-state weights (two-kernel fit): Blitz +0.088, Bullet +0.039, Classical +0.195 (H1 also needs Blitz > 0).

Intervals and standard errors: two-way (player x opponent) bootstrap, 1,000 resamples, seed 0.

| hypothesis                                                         |   estimate |       lo |       hi |       se |   null value |        z |   p one-sided (predicts < 0) |   Holm p | supported (Holm p < 0.05)   |
|:-------------------------------------------------------------------|-----------:|---------:|---------:|---------:|-------------:|---------:|-----------------------------:|---------:|:----------------------------|
| H1: two-kernel minus slow-only (log-loss)                          |   -0.00016 | -0.00022 | -0.00009 | +0.00003 |     -0.00002 | -4.20887 |                     +0.00001 | +0.00004 | True                        |
| H2: within-player post-loss gap, quick minus slow (bias-corrected) |   -0.01244 | -0.01932 | -0.00322 | +0.00398 |     +0.00000 | -3.12431 |                     +0.00089 | +0.00089 | True                        |
| H3: two-kernel minus B2 (log-loss)                                 |   -0.00025 | -0.00036 | -0.00010 | +0.00007 |     +0.00000 | -3.66423 |                     +0.00012 | +0.00025 | True                        |

Dependence (PREREG section 10, B): 41,262 scored rows (2.46%) are from games with both players sampled (two rows per game, always the same bootstrap weight); 5,331 of 10,089 sampled players also appear as another sampled player's opponent (one weight per username, whatever the role). H1 95% interval two-way [-0.00022, -0.00009] vs player-only [-0.00020, -0.00010] (width ratio 1.31; for comparison only).

Equivalence (secondary; read only if H1 is not supported; PREREG section 10, A1): TOST at Δ = 1.0e-04 nats per game, 90% interval -0.00021 to -0.00010 (estimate ± 1.645 two-way SE), p = 0.9566: not shown equivalent.

Secondary (reported, not in the Holm family):

| secondary                                                                 |   estimate |       lo |       hi |       se |   p one-sided (predicts < 0) |
|:--------------------------------------------------------------------------|-----------:|---------:|---------:|---------:|-----------------------------:|
| win/draw/loss (ordered logit): two states minus none, multiclass log-loss |   -0.00025 | -0.00038 | -0.00010 | +0.00007 |                     +0.00018 |
| same, ranked probability score                                            |   -0.00012 | -0.00018 | -0.00006 | +0.00003 |                     +0.00002 |

End-time sensitivity of the H1 quantity (two states minus slow only; reported, not tested):

| end-time rule (secondary)                  |   H1 quantity |       lo |       hi |       se |   Blitz fast weight |
|:-------------------------------------------|--------------:|---------:|---------:|---------:|--------------------:|
| estimated end + 5 min                      |      -0.00007 | -0.00012 | -0.00003 | +0.00002 |            +0.07973 |
| clock-bound end + 1 min                    |      -0.00007 | -0.00011 | -0.00002 | +0.00002 |            +0.07118 |
| rating-confirmed, else clock-bound + 1 min |      -0.00016 | -0.00022 | -0.00009 | +0.00003 |            +0.08734 |

_Provenance: `.venv/bin/python -m scripts.final_test`, seed 0, git 3721c22, run 2026-11-30 01:48._
