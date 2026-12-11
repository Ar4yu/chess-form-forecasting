"""Convert a residual in points per game into rating points, near an even game.

Raw Elo: p = 1/(1+10^(-d/400)). Its slope at d = 0 is ln(10)/1600 per rating point, so a score change of
0.01 corresponds to 0.01 / (ln(10)/1600) rating points. B2 is a recalibrated logistic with a flatter slope
(coefficient b on d/400), so its slope at d = 0 is b/1600 and the same 0.01 is worth more points.

Usage: .venv/bin/python -m scripts.rating_points
"""
import os

import numpy as np
import pandas as pd

from src.data import ROOT, elo_expected
from src.models import PoolLogit, b2_features
from src.provenance import stamp


def main():
    # numerical slope of the raw Elo curve at d = 0
    h = 1e-3
    slope_elo = (elo_expected(h) - elo_expected(-h)) / (2 * h)
    lines = ["# Score residual -> rating points (near an even game)", "",
             f"- Raw Elo slope at d = 0: numerical {slope_elo:.6f} per point; ln(10)/1600 = {np.log(10) / 1600:.6f}.",
             f"- 0.01 points per game = {0.01 / slope_elo:.2f} rating points on the raw Elo curve.", ""]
    # B2 as fitted for the last origin (train + valid = Apr-Nov, per pool, C = 1)
    rows = pd.read_parquet(os.path.join(ROOT, "data", "rows_cohort.parquet"))
    rows = rows[rows["month"] < "2017-12"]
    model = PoolLogit(b2_features, C=1.0, per_pool=True).fit(rows)
    lines += ["B2 (per pool, fit on Apr-Nov 2017, the Dec origin's training data):", "",
              "| pool | coefficient on diff/400 | slope at d=0 per point | points per 0.01 of score |",
              "|---|---|---|---|"]
    for pool, m in sorted(model.models.items()):
        b = m.coef_[0][0]
        lines.append(f"| {pool} | {b:.3f} (raw Elo: {np.log(10):.3f}) | {b / 1600:.6f} | {0.01 / (b / 1600):.1f} |")
    lines += ["", stamp()]
    out = "\n".join(lines)
    with open(os.path.join(ROOT, "results", "rating_points.md"), "w") as f:
        f.write(out + "\n")
    print(out)


if __name__ == "__main__":
    main()
