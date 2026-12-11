"""Batch 3, two extra referee checks on the time-scale result (EXPLORATORY, June-December 2017).

(h) Mechanical bias of the within-player regression. Fixed effects plus regressors built from earlier outcomes are
    biased (Nickell 1981): a player's own mean includes the games that formed the streak. Measured directly by running
    the same regression on results simulated from B2 (no form, ratings fixed), with streaks rebuilt from the simulated
    results. Whatever the regression finds there is bias, not behaviour.
(i) Fatigue or session position. Loss streaks happen later in long sessions, and later games might be worse anyway.
    Session = consecutive games in the pool with idle time under 30 minutes. The quick-return contrast is shown within
    strata of how many games the player has already played in the session.

Usage: .venv/bin/python -m scripts.timescale_checks
"""
import os

import numpy as np
import pandas as pd

from scripts.key_figure import draw_rates, simulate_null
from scripts.timescale_confounds import fe_streak_by_class, fe_table
from src.data import ROOT
from src.provenance import stamp
from src.timescale_tools import contrast, load_test_rows

SEED = 0
CLASSES = ["quick (<10 min)", "medium (10-60 min)", "slow (>1 h)"]


def main():
    pred = load_test_rows()
    pred["cls"] = pd.cut(pred["idle_s"], [-np.inf, 600, 3600, np.inf], labels=CLASSES).astype(str)
    rows = pd.read_parquet(os.path.join(ROOT, "data", "rows_cohort.parquet"), columns=["month", "pool", "score"])
    L = ["# Time scale: two extra checks (batch 3, EXPLORATORY)", ""]

    # (h) Nickell bias on the B2 null
    rng = np.random.default_rng(SEED)
    sims = []
    for m in sorted(pred["origin"].unique()):
        test = pred[pred["origin"] == m]
        earlier = sorted(x for x in rows["month"].unique() if x < m)
        sims.append(simulate_null(test, draw_rates(rows, earlier), rng))
    sim = pd.concat(sims).loc[pred.index]
    s = pred.copy()
    s["resid"] = sim["score"] - sim["p"]
    s["loss_streak"] = sim["loss_streak"]
    s["win_streak"] = sim["win_streak"]
    est_real = pred[pred["established"]]
    est_sim = s[s["established"]]
    L += ["## (h) Is the within-player regression biased by construction?", "",
          "Same regression as batch 3 (d), run on one simulation where results are drawn from B2 itself and streaks are "
          "rebuilt from the simulated results (seed 0). The true effect there is zero in every class.", ""]
    for col, nm in (("loss_streak", "after 2+ losses"), ("win_streak", "after 2+ wins")):
        r_sim, _, _ = fe_streak_by_class(est_sim, col, CLASSES)
        r_real, _, _ = fe_streak_by_class(est_real, col, CLASSES)
        t = fe_table(r_real).rename(columns={"within-player gap": "real", "lo": "real lo", "hi": "real hi", "se": "real se"})
        ts = fe_table(r_sim)
        t["null (bias)"] = ts["within-player gap"].values
        t["null se"] = ts["se"].values
        t["real minus bias"] = t["real"] - t["null (bias)"]
        L += [f"**{nm}**", "", t[["class", "real", "real lo", "real hi", "null (bias)", "null se", "real minus bias"]]
              .to_markdown(index=False, floatfmt="+.4f"), ""]
        print(nm, flush=True)

    # (i) session position
    p = pred.sort_values(["player", "pool", "ts", "game_id"]).copy()
    new = (p["player"] != p["player"].shift()) | (p["pool"] != p["pool"].shift()) | ~(p["idle_s"] < 1800)
    p["session"] = new.cumsum()
    p["pos"] = p.groupby("session").cumcount()
    p["pos_bin"] = pd.cut(p["pos"], [-1, 0, 1, 4, 9, 19, np.inf],
                          labels=["first of session", "2nd", "3rd-5th", "6th-10th", "11th-20th", "21st+"])
    q = p[p["established"] & (p["idle_s"] < 600)]
    tab = []
    for b in p["pos_bin"].cat.categories:
        d = q[q["pos_bin"] == b]
        for col, nm in (("loss_streak", "2+ losses − 0"), ("win_streak", "2+ wins − 0")):
            r = contrast(d, col)
            tab.append({"games already played in the session": b, "contrast": nm, **r})
    tab = pd.DataFrame(tab)
    # does the residual itself fall with session position (fatigue)?
    fat = q.groupby("pos_bin", observed=True)["resid"].agg(["mean", "size"]).rename(columns={"mean": "mean residual", "size": "rows"})
    fat["rows"] = fat["rows"].map("{:,}".format)
    L += ["## (i) Fatigue and session position (quick returns, idle under 10 minutes, established)", "",
          "Session = consecutive games in the pool with idle time under 30 minutes.", "",
          "Mean residual by session position (if later games were simply worse, this would fall):", "",
          fat.to_markdown(floatfmt="+.4f"), "",
          "The streak contrast within each session-position stratum:", "",
          tab[["games already played in the session", "contrast", "diff", "lo", "hi", "n_streak", "n_base"]]
          .to_markdown(index=False, floatfmt="+.4f"), "", stamp(SEED)]
    out = "\n".join(L)
    with open(os.path.join(ROOT, "draft", "timescale_checks.md"), "w") as f:
        f.write(out + "\n")
    print(out)


if __name__ == "__main__":
    main()
