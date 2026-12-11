"""Leak-free B4, per test month (for the working draft's per-origin table). EXPLORATORY, June-December 2017.

`scripts.leakage_check` (section 5b) refits B4 with an opponent RD that uses nothing from the game being forecast
(the replayed RD for cohort opponents, the pool's April median for everyone else) and reports pooled differences.
This script repeats exactly that refit (same code path: `b4_features_rd`, `select_and_fit`, same rolling origins),
saves the forecasts to data/predictions_b4safe.parquet, and reports the per-month log-loss and differences that the
per-origin table needs. Monthly intervals: player bootstrap, 500 resamples, seed 0 (as in `scripts.scores_v3`).

Usage: .venv/bin/python -m scripts.b4safe_by_month            (original: reads data/rows_glicko.parquet)
       .venv/bin/python -m scripts.b4safe_by_month --safe     (23 Nov 2026 fix: reads data/rows_glicko_safe.parquet,
           written by `python -m scripts.glicko_replay` with a fixed starting RD of 350 and pre-game opponent
           snapshots; writes data/predictions_b4safe_v2.parquet and results/b4safe_by_month_v2.md)
"""
import os
import sys

import numpy as np
import pandas as pd

from scripts.leakage_check import b4_features_rd
from src import glicko2 as G
from src.bootstrap import player_bootstrap
from src.data import ROOT
from src.form import logloss
from src.models import select_and_fit
from src.provenance import stamp

SEED = 0


def main(v2=False):
    sfx = "_v2" if v2 else ""
    g = pd.read_parquet(os.path.join(ROOT, "data", "rows_glicko_safe.parquet" if v2 else "rows_glicko.parquet"))
    fallback = {}
    april = g[g["month"] == "2017-04"]
    for pool, part in april.groupby("pool"):
        vals = [G.implied_rd(c, 1 - s, -d) for c, s, d in zip(part["opp_rating_change"], part["score"], part["diff"])]
        vals = [v for v in vals if v is not None]
        fallback[pool] = float(np.median(vals)) if vals else 100.0
    g["opp_rd_safe"] = np.where(g["opp_rd_source"] == "replayed", g["opp_rd"], g["pool"].map(fallback))
    months = sorted(g["month"].unique())
    preds = []
    for t in range(2, len(months)):
        test_m, valid_m, train_ms = months[t], months[t - 1], months[:t - 1]
        tr, va, te = g[g["month"].isin(train_ms)], g[g["month"] == valid_m], g[g["month"] == test_m]
        m, _ = select_and_fit(lambda df: b4_features_rd(df, "opp_rd_safe"), tr, va)
        preds.append(pd.DataFrame({"player": te["player"].values, "game_id": te["game_id"].values,
                                   "p_B4safe": m.predict(te)}))
    safe = pd.concat(preds)
    safe.to_parquet(os.path.join(ROOT, "data", f"predictions_b4safe{sfx}.parquet"), index=False)

    pred = pd.read_parquet(os.path.join(ROOT, "data", "predictions_b4.parquet"),
                           columns=["player", "game_id", "origin", "score", "p_B1", "p_B2", "p_B4"])
    form = pd.read_parquet(os.path.join(ROOT, "data", "predictions_form.parquet"),
                           columns=["player", "game_id", "p_B2", "p_form1", "p_form2"]).rename(columns={"p_B2": "p_B2refit"})
    d = pred.merge(safe, on=["player", "game_id"]).merge(form, on=["player", "game_id"])
    y = d["score"].values
    ll = {k: logloss(y, d[f"p_{k}"].values) for k in ("B1", "B2", "B4", "B4safe", "B2refit", "form1", "form2")}
    cols = np.column_stack([ll["B1"], ll["B2"], ll["B4safe"], ll["form1"], ll["form2"],
                            ll["B4safe"] - ll["B2"], ll["form2"] - ll["B2refit"], ll["form2"] - ll["B4safe"],
                            ll["B4"] - ll["B4safe"]])
    names = ["B1", "B2", "B4 (leak-free)", "F1", "F2",
             "B4 (leak-free) − B2", "F2 − B2", "F2 − B4 (leak-free)", "old B4 − leak-free B4 (the leak)"]
    t1, t2 = [], []
    groups = [(o, (d["origin"] == o).values) for o in sorted(d["origin"].unique())] + [("pooled", np.ones(len(d), bool))]
    for label, m in groups:
        pt, lo, hi = player_bootstrap(d["player"].values[m], cols[m], seed=SEED)
        t1.append({"test month": label, "rows": f"{m.sum():,}", **{names[i]: f"{pt[i]:.4f}" for i in range(5)}})
        t2.append({"test month": label, **{names[i]: f"{pt[i] * 1e4:+.1f} [{lo[i] * 1e4:+.1f}, {hi[i] * 1e4:+.1f}]"
                                           for i in range(5, 9)}})
    L = ["# Leak-free B4 per test month (EXPLORATORY: June–December 2017)" + (
             " — v2, 23 Nov 2026: own starting RD fixed at 350, pre-game opponent snapshots" if v2 else ""), "",
         "B4 refitted with an opponent RD that uses nothing from the game being forecast (replayed RD for sampled "
         "opponents, the pool's April median otherwise), on the same rolling origins and rows as `results/scores_v3.md`. "
         "The pooled two-way intervals are in `results/leakage_check.md` (section 5b); the monthly intervals here "
         "resample players (500 resamples).", "",
         "## Log-loss (nats per game; lower is better)", "", pd.DataFrame(t1).to_markdown(index=False), "",
         "## Differences (×10⁻⁴ nats per game; negative = the first model is better; 95% player-bootstrap intervals)", "",
         pd.DataFrame(t2).to_markdown(index=False), "", stamp(SEED)]
    out = "\n".join(L)
    with open(os.path.join(ROOT, "results", f"b4safe_by_month{sfx}.md"), "w") as fh:
        fh.write(out + "\n")
    print(out)


if __name__ == "__main__":
    main(v2="--safe" in sys.argv)
