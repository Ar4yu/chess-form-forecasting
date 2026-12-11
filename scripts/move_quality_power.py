"""Batch 5: could the Stockfish sample see a form effect in move quality at all? Appends a 'Reading' section to
draft/move_quality_v2.md (run after scripts.move_quality_v2 analyse).

Expected size: form is worth about 7 rating points (2017) or 20 (2026); converted to accuracy points with the
between-player slope of accuracy on rating (draft/accuracy_to_rating_fits.csv), an upper bound because within player
accuracy barely moves with rating (draft/accuracy_offset.md).
Sensitivity: the two 95% intervals below are copied from the between-player quick-return rows of the table in
draft/move_quality_v2.md (run at git d727cf4); SE = half-width / 1.96, MDE = 2.8 x SE.

Usage: .venv/bin/python -m scripts.move_quality_power
"""
import os

import numpy as np
import pandas as pd

from src.data import ROOT
from src.provenance import stamp

INTERVALS = {"3+ losses, quick, between players": (-1.12, 0.73), "3+ wins, quick, between players": (-1.35, 0.35)}
GAMES, RATE = 11041, 4133


def main():
    fits = pd.read_csv(os.path.join(ROOT, "draft", "accuracy_to_rating_fits.csv"))
    b = fits.groupby("pool").apply(lambda d: np.average(d["inverse_slope_acc_per_100"], weights=d["test_rows"]),
                                   include_groups=False)
    L = ["## Reading: is this sample able to see a form effect in move quality?", "",
         "Expected accuracy shift if form is worth 7 rating points (2017) or 20 (2026), converted with the between-player "
         "slope of accuracy on rating (an upper bound: within player the slope is about 0):", ""]
    for pool, slope in b.items():
        L.append(f"- {pool}: {slope:.2f} accuracy points per 100 rating points → 7 points ≈ {0.07 * slope:.2f}, "
                 f"20 points ≈ {0.20 * slope:.2f} accuracy points.")
    for name, (lo, hi) in INTERVALS.items():
        se = (hi - lo) / 2 / 1.96
        mde = 2.8 * se
        L.append(f"- {name}: bootstrap SE ≈ {se:.2f}, MDE (80% power) ≈ {mde:.2f} accuracy points; detecting 0.1 would "
                 f"need about {(mde / 0.1) ** 2:,.0f}× as many games (≈ {GAMES * (mde / 0.1) ** 2 / RATE:,.0f} engine-hours "
                 f"at tonight's {RATE:,} games per hour).")
    L += ["", "**Verdict:** move quality cannot see an effect of this size, in this sample or any affordable one. Per "
          "game, accuracy is too noisy, and a 7–20-point form effect corresponds to at most 0.1–0.3 accuracy points. "
          "The null here is uninformative, not evidence against form. The point estimates for wins go the wrong way for "
          "form (quick returns after wins slightly *less* accurate), but are within noise. Recommendation: report move "
          "quality as a feasibility result and drop it as a test.", "", stamp(0)]
    with open(os.path.join(ROOT, "draft", "move_quality_v2.md"), "a") as f:
        f.write("\n" + "\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
