"""Batch 7: an open "game rating": the rating implied by one game's accuracy and ACPL.

chess.com's single-game estimated rating is proprietary. This is a plain, open version:
for each test month, fit (on earlier months only, per pool) a linear regression of the player's pre-game rating on
game accuracy, ACPL and log(ACPL + 1), then predict the "implied rating" for the test month's games.
Third lens on tilt: after consecutive losses, does the implied rating fall below the player's actual rating?
The forward regression (rating on accuracy) answers "how well does one game's accuracy predict a rating?" (R^2, error
in points), but its prediction is shrunk toward the pool average, so it cannot be used to compare against a rating
that has just moved. For the streak lens the implied rating comes from the inverse fit instead: per pool, on earlier
months, accuracy = a + b * rating; implied rating = (accuracy - a) / b, which is not shrunk. Then, within player:
change in implied rating minus change in actual rating, each relative to the player's own average over earlier
measured games at least 7 games back (as in scripts.move_quality). Positive = played like a stronger player than the
rating change says.

Usage: .venv/bin/python -m scripts.accuracy_to_rating   (after scripts.move_quality analyse)
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from src.bootstrap import player_bootstrap
from scripts.move_quality import own_baseline
from src.data import ROOT, STREAK_CAP

SEED = 0


def features(df):
    return np.column_stack([df["accuracy"], df["acpl"].clip(upper=300), np.log1p(df["acpl"].clip(upper=300))])


def main():
    r = pd.read_parquet(os.path.join(ROOT, "data", "accuracy_rows.parquet"))
    r = r[r["source"] == "dump"]   # one evaluation source only (the Stockfish sample is another engine setting)
    months = sorted(r["month"].unique())
    fits, preds = [], []
    for t in range(1, len(months)):
        test_m = months[t]
        train = r[r["month"] < test_m]
        test = r[r["month"] == test_m].copy()
        test["implied"] = np.nan
        for pool, part in test.groupby("pool"):
            tr = train[train["pool"] == pool]
            if len(tr) < 500:
                continue
            m = LinearRegression().fit(features(tr), tr["elo"])
            test.loc[part.index, "implied_fwd"] = m.predict(features(part))
            inv = LinearRegression().fit(tr[["elo"]].values, tr["accuracy"].values)   # accuracy = a + b * rating
            a, b = inv.intercept_, inv.coef_[0]
            test.loc[part.index, "implied"] = (part["accuracy"] - a) / b
            err = test.loc[part.index, "implied_fwd"] - part["elo"]
            ss_res = (err ** 2).sum()
            ss_tot = ((part["elo"] - part["elo"].mean()) ** 2).sum()
            fits.append({"test_month": test_m, "pool": pool, "train_rows": len(tr), "test_rows": len(part),
                         "R2": 1 - ss_res / ss_tot, "MAE_points": err.abs().mean(),
                         "RMSE_points": np.sqrt((err ** 2).mean()),
                         "inverse_slope_acc_per_100": 100 * b})
        preds.append(test.dropna(subset=["implied"]))
    fits = pd.DataFrame(fits)
    p = pd.concat(preds)
    p = p.sort_values(["player", "pool", "ts"]).reset_index(drop=True)
    for c in ("implied", "elo"):
        base = np.full(len(p), np.nan)
        for _, idx in p.groupby(["player", "pool"]).indices.items():
            base[idx] = own_baseline(p["n_prev_pool"].values[idx], p[c].values[idx])
        p[c + "_rel"] = p[c] - base
    p["gap_rel"] = p["implied_rel"] - p["elo_rel"]

    summary = fits.groupby("pool").apply(lambda d: pd.Series({
        "test_rows": d["test_rows"].sum(),
        "R2": np.average(d["R2"], weights=d["test_rows"]),
        "MAE_points": np.average(d["MAE_points"], weights=d["test_rows"]),
        "RMSE_points": np.average(d["RMSE_points"], weights=d["test_rows"]),
        "accuracy_points_per_100_rating": np.average(d["inverse_slope_acc_per_100"], weights=d["test_rows"])}),
        include_groups=False)
    out = ["# From accuracy to a rating (batch 7, for the 16 Nov draft)", "",
           "Open, simple stand-in for chess.com's proprietary single-game rating: per pool, a linear regression of "
           "the pre-game rating on accuracy, ACPL and log(ACPL+1), fit on earlier months only.", "",
           "## Fit on test months (weighted over origins)", "", summary.to_markdown(floatfmt=".3f"), "",
           "Single-game accuracy is noisy, so expect a low R^2 and errors of a few hundred points. The last column is the "
           "inverse fit used for the streak lens.", ""]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, col, label in ((axes[0], "loss_streak", "losses"), (axes[1], "win_streak", "wins")):
        tabs = {}
        for value in ("implied_rel", "elo_rel", "gap_rel"):
            pts = []
            d = p[p[value].notna()]
            for k in range(STREAK_CAP + 1):
                sel = d[col].values == k
                if sel.sum() < 30:
                    pts.append((k, np.nan, np.nan, np.nan, int(sel.sum())))
                    continue
                m, lo, hi = player_bootstrap(d["player"].values[sel], d[value].values[sel], 500, SEED)
                pts.append((k, m[0], lo[0], hi[0], int(sel.sum())))
            tabs[value] = pd.DataFrame(pts, columns=["k", "mean", "lo", "hi", "n"])
        t = tabs["gap_rel"]
        ax.fill_between(t["k"], t["lo"], t["hi"], color="tab:green", alpha=0.2)
        ax.plot(t["k"], t["mean"], "o-", color="tab:green")
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(range(STREAK_CAP + 1))
        ax.set_xlabel(f"Consecutive {label} before the game (same pool)")
        ax.set_title(f"After {label}")
        both = tabs["implied_rel"][["k", "mean", "lo", "hi"]].rename(
            columns={"mean": "implied_change", "lo": "imp_lo", "hi": "imp_hi"})
        both["actual_change"] = tabs["elo_rel"]["mean"]
        both = both.merge(tabs["gap_rel"].rename(columns={"mean": "implied_minus_actual", "lo": "gap_lo",
                                                           "hi": "gap_hi"}), on="k")
        out += [f"## After consecutive {label} (within player, points)", "",
                "Change in accuracy-implied rating and in actual rating, each relative to the player's own average over "
                "earlier measured games 7+ games back; last columns: implied minus actual change, 95% interval.", "",
                both.to_markdown(index=False, floatfmt=".1f"), ""]
    axes[0].set_ylabel("Change in accuracy-implied rating minus\nchange in actual rating, within player (points)")
    fig.suptitle("Third lens: rating implied by move quality after streaks (95% player-bootstrap bands)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "draft", "accuracy_to_rating.png"), dpi=150)
    fits.to_csv(os.path.join(ROOT, "draft", "accuracy_to_rating_fits.csv"), index=False)
    with open(os.path.join(ROOT, "draft", "accuracy_to_rating.md"), "w") as f:
        f.write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
