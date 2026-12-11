"""Checkpoint v3: baselines vs the adaptive filter, out-of-sample log-loss per rolling origin and pooled.

Models (all scored on the test month of each origin; everything fitted on the training months, settings chosen on
the validation month; EXPLORATORY, June-December 2017):
  B1  raw Elo formula on the two pre-game ratings
  B2  logistic recalibration of the rating gap and colour, per pool
  B4  B2 with the gap scaled by Glicko-2's g(RD) (RD from our replay of Lichess's Glicko-2)
  F1  B2 + one decaying-form state (tau chosen on validation)          [the adaptive filter, one kernel]
  F2  B2 + a fast and a slow decaying-form state (both taus on validation) [the adaptive filter, two kernels]
Log-loss on the expected-score target (a draw counts as y = 1/2), 95% intervals from 500 player-bootstrap resamples.
Also: the same differences with the rows dropped whose features used a game still running at the start
(data/overlap_flag.parquet, from scripts.game_audit_v3).

Usage: .venv/bin/python -m scripts.scores_v3
"""
import os

import numpy as np
import pandas as pd

from src.bootstrap import player_bootstrap
from src.data import ROOT
from src.form import logloss
from src.provenance import stamp

SEED = 0


def main():
    b4 = pd.read_parquet(os.path.join(ROOT, "data", "predictions_b4.parquet"),
                         columns=["player", "game_id", "origin", "pool", "score", "p_B1", "p_B2", "p_B4"])
    form = pd.read_parquet(os.path.join(ROOT, "data", "predictions_form.parquet"),
                           columns=["player", "game_id", "p_B2", "p_form1", "p_form2"]).rename(
        columns={"p_B2": "p_B2refit"})
    ov = pd.read_parquet(os.path.join(ROOT, "data", "overlap_flag.parquet"))
    d = b4.merge(form, on=["player", "game_id"]).merge(ov, on=["player", "game_id"], how="left")
    y = d["score"].values
    ll = {m: logloss(y, d[f"p_{m}"].values) for m in ["B1", "B2", "B4", "B2refit", "form1", "form2"]}
    cols = np.column_stack([ll["B1"], ll["B2"], ll["B4"], ll["form1"], ll["form2"],
                            ll["B4"] - ll["B2"], ll["form1"] - ll["B2refit"], ll["form2"] - ll["B2refit"],
                            ll["form2"] - ll["B4"]])
    names = ["B1", "B2", "B4", "F1 (one kernel)", "F2 (two kernels)",
             "B4 − B2", "F1 − B2", "F2 − B2", "F2 − B4"]
    tab_ll, tab_d = [], []
    groups = [(o, (d["origin"] == o).values) for o in sorted(d["origin"].unique())] + [("pooled", np.ones(len(d), bool))]
    for label, m in groups:
        pt, lo, hi = player_bootstrap(d["player"].values[m], cols[m], seed=SEED)
        tab_ll.append({"test month": label, "rows": f"{m.sum():,}", "players": f"{d['player'][m].nunique():,}",
                       **{names[i]: f"{pt[i]:.4f}" + (f" [{lo[i]:.4f}, {hi[i]:.4f}]" if label == "pooled" else "")
                          for i in range(5)}})
        tab_d.append({"test month": label, **{names[i]: f"{pt[i] * 1e4:+.1f} [{lo[i] * 1e4:+.1f}, {hi[i] * 1e4:+.1f}]"
                                              for i in range(5, 9)}})
    # sensitivity: drop rows whose features used a game still running at the start
    clean = ~(d["overlap_s"].fillna(-1).values > 0)
    pt_c, lo_c, hi_c = player_bootstrap(d["player"].values[clean], cols[clean][:, 5:], seed=SEED)
    sens = pd.DataFrame({"difference": names[5:],
                         "all test rows": [tab_d[-1][n] for n in names[5:]],
                         f"without the {(~clean).sum():,} overlap rows":
                             [f"{pt_c[i] * 1e4:+.1f} [{lo_c[i] * 1e4:+.1f}, {hi_c[i] * 1e4:+.1f}]" for i in range(4)]})
    # brier, pooled
    brier = {m: ((y - d[f"p_{m}"].values) ** 2) for m in ["B1", "B2", "B4", "form1", "form2"]}
    bp, blo, bhi = player_bootstrap(d["player"].values, np.column_stack(list(brier.values())), seed=SEED)
    L = ["# Baselines vs the adaptive filter, out of sample (checkpoint v3, EXPLORATORY: June–December 2017)", "",
         "Each test month is scored once, by models fitted on all earlier months with settings chosen on the month "
         "before it (rolling origins). Log-loss on the expected-score target (draw = ½). Lower is better.", "",
         "## Log-loss (nats per game)", "", pd.DataFrame(tab_ll).to_markdown(index=False), "",
         "## Differences (×10⁻⁴ nats per game; negative = the first model is better; 95% player-bootstrap intervals)",
         "", pd.DataFrame(tab_d).to_markdown(index=False), "",
         "F1 and F2 are compared with B2 refitted by the same fitter as the filter (Newton/IRLS), so the difference "
         "isolates the form state; that refit differs from the stored B2 by 2.7e-4 in probability on average (`draft/form_kernel.md`).", "",
         "## Sensitivity: rows whose features used a game still running at the start", "",
         sens.to_markdown(index=False), "",
         "## Brier score, pooled", "",
         pd.DataFrame({"model": ["B1", "B2", "B4", "F1", "F2"],
                       "Brier": [f"{bp[i]:.5f} [{blo[i]:.5f}, {bhi[i]:.5f}]" for i in range(5)]}).to_markdown(index=False),
         "", stamp(SEED)]
    out = "\n".join(L)
    with open(os.path.join(ROOT, "results", "scores_v3.md"), "w") as f:
        f.write(out + "\n")
    print(out)


if __name__ == "__main__":
    main()
