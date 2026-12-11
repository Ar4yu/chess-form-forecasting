"""Batch 2: baselines B0-B3 over rolling monthly origins, with player-bootstrap intervals.

Usage: .venv/bin/python -m scripts.run_baselines
Writes results/baseline_table.csv/.md, results/origin_settings.csv, figures/calibration.png,
and data/predictions.parquet (test-month predictions, used by the key figure).
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.bootstrap import player_bootstrap
from src.data import ROOT, STUDY_MONTHS, available_months, load_games, player_rows
from src.models import b2_features, b3_features, brier_rows, log_loss_rows, select_and_fit

SEED = 0
N_BOOT = 500
MODELS = ["B0", "B1", "B2", "B3"]


def build_rows():
    path = os.path.join(ROOT, "data", "rows_cohort.parquet")
    months = [m for m in STUDY_MONTHS if m in available_months()]
    if os.path.exists(path):
        rows = pd.read_parquet(path)
        if sorted(rows["month"].unique()) == months:
            return rows, months
    rows = player_rows(load_games(months))
    rows.to_parquet(path)
    return rows, months


def metric_columns(df):
    cols = {}
    for m in MODELS:
        cols[f"logloss_{m}"] = log_loss_rows(df["score"].values, df[f"p_{m}"].values)
        cols[f"brier_{m}"] = brier_rows(df["score"].values, df[f"p_{m}"].values)
    cols["dlogloss_B2_minus_B1"] = cols["logloss_B2"] - cols["logloss_B1"]
    cols["dlogloss_B3_minus_B2"] = cols["logloss_B3"] - cols["logloss_B2"]
    return pd.DataFrame(cols)


def summarise(df, label):
    metrics = metric_columns(df)
    point, lo, hi = player_bootstrap(df["player"].values, metrics.values, n_boot=N_BOOT, seed=SEED)
    out = {"origin": label, "rows": len(df), "players": df["player"].nunique()}
    for j, name in enumerate(metrics.columns):
        out[name] = point[j]
        out[name + "_lo"] = lo[j]
        out[name + "_hi"] = hi[j]
    return out


def calibration_plot(pred, path):
    bins = np.linspace(0, 1, 11)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for m, colour in (("B1", "tab:gray"), ("B2", "tab:blue")):
        idx = np.clip(np.digitize(pred[f"p_{m}"], bins) - 1, 0, 9)
        g = pred.groupby(idx)
        mean_p, mean_s, count = g[f"p_{m}"].mean(), g["score"].mean(), g.size()
        keep = count >= 200
        ax.plot(mean_p[keep], mean_s[keep], "o-", color=colour,
                label=f"{m}: {'raw Elo' if m == 'B1' else 'recalibrated logistic'}")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
    ax.set_xlabel("Predicted score (expected points per game)")
    ax.set_ylabel("Actual mean score")
    ax.set_title("Calibration on test months (pooled), bins of 0.1")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    rows, months = build_rows()
    rows = rows[rows["pool"].isin(["Bullet", "Blitz", "Rapid", "Classical"])]
    preds, results, settings = [], [], []
    for t in range(2, len(months)):
        test_m, valid_m, train_ms = months[t], months[t - 1], months[:t - 1]
        train = rows[rows["month"].isin(train_ms)]
        valid = rows[rows["month"] == valid_m]
        test = rows[rows["month"] == test_m].copy()

        test["p_B0"] = 0.5
        test["p_B1"] = test["p_elo"]
        b2, s2 = select_and_fit(b2_features, train, valid)
        b3, s3 = select_and_fit(b3_features, train, valid)
        test["p_B2"] = b2.predict(test)
        test["p_B3"] = b3.predict(test)
        test["origin"] = test_m
        settings.append({"test_month": test_m, "valid_month": valid_m, "train_months": ",".join(train_ms),
                         "B2_C": s2["C"], "B2_per_pool": s2["per_pool"],
                         "B3_C": s3["C"], "B3_per_pool": s3["per_pool"]})
        results.append(summarise(test, test_m))
        preds.append(test)
        print(f"origin {test_m}: rows={len(test)}  B1={results[-1]['logloss_B1']:.4f}  "
              f"B2={results[-1]['logloss_B2']:.4f}  B3={results[-1]['logloss_B3']:.4f}", flush=True)

    pred = pd.concat(preds, ignore_index=True)
    results.append(summarise(pred, "pooled"))
    table = pd.DataFrame(results)
    table.to_csv(os.path.join(ROOT, "results", "baseline_table.csv"), index=False)
    pd.DataFrame(settings).to_csv(os.path.join(ROOT, "results", "origin_settings.csv"), index=False)
    pred.to_parquet(os.path.join(ROOT, "data", "predictions.parquet"))
    write_markdown(table)
    calibration_plot(pred, os.path.join(ROOT, "figures", "calibration.png"))


def fmt(row, col, digits=4):
    return f"{row[col]:.{digits}f} [{row[col + '_lo']:.{digits}f}, {row[col + '_hi']:.{digits}f}]"


def write_markdown(table):
    lines = ["# Baseline results (test months; 95% player-bootstrap intervals)", "",
             f"Seed {SEED}, {N_BOOT} bootstrap resamples of players. Lower is better.", "",
             "## Log-loss", "",
             "| test month | rows | players | B0 coin | B1 raw Elo | B2 logistic | B3 B2+streak |",
             "|---|---|---|---|---|---|---|"]
    for _, r in table.iterrows():
        lines.append(f"| {r['origin']} | {r['rows']:,} | {r['players']:,} | {r['logloss_B0']:.4f} | "
                     f"{fmt(r, 'logloss_B1')} | {fmt(r, 'logloss_B2')} | {fmt(r, 'logloss_B3')} |")
    lines += ["", "## Differences in log-loss (negative = the second model is better)", "",
              "| test month | B2 minus B1 | B3 minus B2 |", "|---|---|---|"]
    for _, r in table.iterrows():
        lines.append(f"| {r['origin']} | {fmt(r, 'dlogloss_B2_minus_B1', 5)} | {fmt(r, 'dlogloss_B3_minus_B2', 5)} |")
    lines += ["", "## Brier score", "", "| test month | B1 | B2 | B3 |", "|---|---|---|---|"]
    for _, r in table.iterrows():
        lines.append(f"| {r['origin']} | {fmt(r, 'brier_B1')} | {fmt(r, 'brier_B2')} | {fmt(r, 'brier_B3')} |")
    with open(os.path.join(ROOT, "results", "baseline_table.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
