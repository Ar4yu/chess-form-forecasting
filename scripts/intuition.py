"""Plain-language sizes for the filter's gain (for LEARN/OWN_IT.md and the working draft). EXPLORATORY, June-December 2017.

Nothing is fitted here. It reads the stored out-of-sample forecasts (B2 refit and the two-state filter F2) and reports:
  1. how far F2 moves the forecast away from B2 (percentage points of expected score);
  2. whether players really score that much more or less (realised score minus B2, by size of the move);
  3. where the log-loss gain comes from (share of the gain by size of the move, and by idle time);
  4. how many games it takes before the gain is visible (per-game spread of the log-loss difference; betting reading).

Usage: .venv/bin/python -m scripts.intuition
"""
import os

import numpy as np
import pandas as pd

from src.data import ROOT
from src.form import logloss
from src.provenance import stamp

SEED = 0


def main():
    f = pd.read_parquet(os.path.join(ROOT, "data", "predictions_form.parquet"),
                        columns=["player", "game_id", "y", "p_B2", "p_form2", "pool"])
    ex = pd.read_parquet(os.path.join(ROOT, "data", "rows_extra.parquet"), columns=["player", "game_id", "idle_s"])
    d = f.merge(ex, on=["player", "game_id"], how="left")
    y, pb, pf = d["y"].values, d["p_B2"].values, d["p_form2"].values
    shift = pf - pb
    dll = logloss(y, pf) - logloss(y, pb)
    n = len(d)
    L = ["# How big is the filter's gain, in plain terms? (EXPLORATORY: June–December 2017 test months)", "",
         f"{n:,} test player-games. 'Move' = F2's forecast minus B2's forecast for the same game, in percentage points "
         "of expected score. Nothing is fitted here; these are the stored out-of-sample forecasts.", "",
         "## 1. How far the filter moves the forecast", ""]
    a = np.abs(shift) * 100
    L += [f"- mean log-loss difference F2 − B2: **{dll.mean() * 1e4:+.2f} ×10⁻⁴** nats per game",
          f"- typical move: median |move| {np.median(a):.2f} points, mean {a.mean():.2f}, root-mean-square {np.sqrt((a ** 2).mean()):.2f}",
          f"- share of games moved by more than 1 point: {(a > 1).mean() * 100:.1f}%; more than 2: {(a > 2).mean() * 100:.1f}%; "
          f"more than 3: {(a > 3).mean() * 100:.2f}%; more than 5: {(a > 5).mean() * 100:.2f}%", ""]
    L += ["## 2. Do players really score that much more or less?", "",
          "Games grouped by the filter's move. If the filter is right, the realised score minus B2's forecast should be "
          "about equal to the move.", ""]
    edges = [-1, -0.03, -0.02, -0.01, -0.005, 0.005, 0.01, 0.02, 0.03, 1]
    lab = ["below −3", "−3 to −2", "−2 to −1", "−1 to −0.5", "−0.5 to +0.5", "+0.5 to +1", "+1 to +2", "+2 to +3", "above +3"]
    b = np.digitize(shift, edges[1:-1])
    rows = []
    tot = dll.sum()
    for i, l in enumerate(lab):
        m = b == i
        rows.append({"filter's move (points)": l, "games": f"{m.sum():,}", "share of games": f"{m.mean() * 100:.1f}%",
                     "mean move": f"{shift[m].mean() * 100:+.2f}",
                     "realised score − B2": f"{(y[m] - pb[m]).mean() * 100:+.2f}",
                     "realised score − F2": f"{(y[m] - pf[m]).mean() * 100:+.2f}",
                     "share of the total gain": f"{dll[m].sum() / tot * 100:.0f}%"})
    L += [pd.DataFrame(rows).to_markdown(index=False), ""]
    big = a > 1
    L += [f"Games moved by more than 1 point are {big.mean() * 100:.1f}% of games and carry "
          f"{dll[big].sum() / tot * 100:.0f}% of the total log-loss gain.", ""]
    L += ["## 3. By time since the previous game ended", ""]
    idle = d["idle_s"].values
    bins = [("under 2 min", idle < 120), ("2–10 min", (idle >= 120) & (idle < 600)),
            ("10–60 min", (idle >= 600) & (idle < 3600)), ("1–12 h", (idle >= 3600) & (idle < 43200)),
            ("over 12 h", idle >= 43200), ("no earlier game / unknown", ~np.isfinite(idle))]
    rows = []
    for l, m in bins:
        if m.sum() == 0:
            continue
        rows.append({"idle time": l, "games": f"{m.sum():,}", "share of games": f"{m.mean() * 100:.1f}%",
                     "RMS move (points)": f"{np.sqrt((shift[m] ** 2).mean()) * 100:.2f}",
                     "F2 − B2 (×10⁻⁴)": f"{dll[m].mean() * 1e4:+.2f}",
                     "share of the total gain": f"{dll[m].sum() / tot * 100:.0f}%"})
    L += [pd.DataFrame(rows).to_markdown(index=False), ""]
    L += ["## 4. How many games before it shows?", ""]
    sd = dll.std()
    mu = dll.mean()
    L += [f"- per-game standard deviation of the log-loss difference: {sd:.5f} (mean {mu:.6f}); ratio {abs(mu) / sd:.4f}",
          f"- games needed for the mean difference to be 2 standard errors from zero, if games were independent: "
          f"**{(2 * sd / abs(mu)) ** 2:,.0f}**",
          f"- betting reading: someone betting at B2's odds with F2's probabilities (Kelly stakes) grows their log-wealth by "
          f"{-mu * 1e4:.2f} ×10⁻⁴ per game, i.e. doubles after about **{np.log(2) / -mu:,.0f}** games",
          f"- the same for only the games moved by more than 1 point: mean difference {dll[big].mean() * 1e4:+.2f} ×10⁻⁴, "
          f"sd {dll[big].std():.5f}, games needed {(2 * dll[big].std() / abs(dll[big].mean())) ** 2:,.0f}", "",
          "These are descriptive sizes on development months that have been inspected many times; no intervals are given "
          "here (the intervals for the mean difference are in `results/scores_v3.md` and `results/leakage_check.md`).", "",
          stamp(SEED)]
    out = "\n".join(L)
    with open(os.path.join(ROOT, "results", "intuition.md"), "w") as fh:
        fh.write(out + "\n")
    print(out)


if __name__ == "__main__":
    main()
