# Score residual -> rating points (near an even game)

- Raw Elo slope at d = 0: numerical 0.001439 per point; ln(10)/1600 = 0.001439.
- 0.01 points per game = 6.95 rating points on the raw Elo curve.

B2 (per pool, fit on Apr-Nov 2017, the Dec origin's training data):

| pool | coefficient on diff/400 | slope at d=0 per point | points per 0.01 of score |
|---|---|---|---|
| Blitz | 1.785 (raw Elo: 2.303) | 0.001116 | 9.0 |
| Bullet | 1.904 (raw Elo: 2.303) | 0.001190 | 8.4 |
| Classical | 1.735 (raw Elo: 2.303) | 0.001085 | 9.2 |

_Provenance: `.venv/bin/python -m scripts.rating_points`, seed 0, git 1780944, run 2026-11-09 00:46._
