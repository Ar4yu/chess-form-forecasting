"""CEIL report: accuracy / Brier / log-loss for B1, B2, F2 and the ceiling models, with two-way intervals.
EXPLORATORY (2017 dev), June-December 2017, all 4,531,749 test player-games.

Two-way bootstrap = scripts.twoway_primary.boot_draws mode "T" (one Poisson(1) weight per username whatever its role,
row weight u(player) * u(opponent)), 1,000 resamples, seed 0.

Usage: python -m scripts.ceiling_report     -> results/ceiling_lgbm.md
"""
import json
import os

import numpy as np
import pandas as pd

from exploratory.ceiling_features import OUT, WT
from scripts.twoway_primary import boot_draws
from src.form import logloss
from src.provenance import stamp

SEED = 0
MODELS = [("B1", "p_b1", "Elo expected score from the dump's ratings"),
          ("B2", "p_b2", "recalibrated rating (logistic on gap/400 + white, per pool)"),
          ("F2", "p_f2", "two-state filter, τ frozen at 30 min / 2 days"),
          ("F2 (τ re-chosen)", "p_f2sel", "two-state filter, fast τ re-chosen on each validation month"),
          ("F2x: F2 with RD- and experience-dependent weights", "p_f2x",
           "logistic: F2 + fast and slow each times log RD and log(1 + games so far)"),
          ("L1: logistic, no surprises", "p_lin1", "logistic: B2 + log RD + log(1 + games so far) + rating"),
          ("L2: L1 + the two states", "p_lin2", "logistic: L1 + fast + slow"),
          ("L3: L2 + interactions", "p_lin3", "logistic: L2 + the four F2x interactions"),
          ("GBM: B2's inputs only", "p_b2nl", "LightGBM on gap, white, pool (a nonlinear B2)"),
          ("GBM: F2's inputs only", "p_f2in", "LightGBM on gap, white, pool, fast, slow"),
          ("GBM: F2's information only", "p_histonly",
           "LightGBM on gap, white, pool and the player's own surprise history (last 10 + ages, fast, slow, 28-day "
           "state, mean so far); no rating level, RD or activity counts"),
          ("GBM: F2's information, order destroyed", "p_histonly_orderless",
           "clean shuffle control for the row above: mean past surprise, expected states under random re-ordering, "
           "weights and ages; past only"),
          ("GBM: no surprises", "p_nohist", "LightGBM on gap, white, pool, rating, RD, activity counts, gaps"),
          ("GBM: no surprises + the two states", "p_states", "LightGBM on the no-surprise features plus fast and slow"),
          ("GBM: everything", "p_full", "LightGBM on all game-start features (incl. last 10 surprises + ages)"),
          ("GBM: everything + order-free summaries + 28-day state", "p_full_plus",
           "LightGBM on everything plus the player's mean surprise to date, counts, weights and a 28-day state"),
          ("GBM: same past, order destroyed", "p_orderless",
           "clean shuffle control: lagged surprises replaced by the mean of all past surprises, states by their "
           "expected value under random re-ordering of the past (past only, no future)"),
          ("GBM: everything, from B2", "p_b2off", "same, boosted starting from the B2 logit"),
          ("GBM: everything, surprises shuffled", "p_shuffled",
           "leak check: each player's surprises permuted in time before features are built"),
          ("GRU + B2", "p_gru", "small GRU over the last 32 finished games, output added to the B2 logit"),
          ("GRU + B2, order destroyed", "p_gru_orderless",
           "the same GRU with each row's past surprises randomly re-ordered within its own window (past only)")]


def acc_decisive(y, p):
    dec = y != 0.5
    return ((p > 0.5) == (y == 1.0)).astype(float), dec


def acc_half(y, p):
    """Pick the side with p > 0.5; a draw scores 1/2 whichever side was picked (p == 0.5 exactly: 1/2)."""
    pick = np.where(p > 0.5, 1.0, np.where(p < 0.5, 0.0, 0.5))
    return 1 - np.abs(pick - y)


def main():
    d = pd.read_parquet(os.path.join(OUT, "preds_baselines.parquet"))
    have = []
    for name, col, desc in MODELS:
        if col in d.columns:
            have.append((name, col, desc))
            continue
        f = os.path.join(OUT, f"preds_{col[2:]}.parquet")
        if col in ("p_f2x", "p_lin1", "p_lin2", "p_lin3"):
            f = os.path.join(OUT, "preds_lin.parquet")
        if os.path.exists(f):
            e = pd.read_parquet(f, columns=["player", "game_id", col])
            if len(e) != len(d):
                continue
            d = d.merge(e, on=["player", "game_id"], how="left", validate="one_to_one")
            assert d[col].notna().all(), col
            have.append((name, col, desc))
    y = d["y"].values.astype(float)
    dec = y != 0.5
    names, inv = np.unique(np.concatenate([d["player"].values, d["opponent"].values]), return_inverse=True)
    p_id, o_id = inv[:len(d)], inv[len(d):]

    LL = {c: logloss(y, d[c].values) for _, c, _ in have}
    BR = {c: (y - d[c].values) ** 2 for _, c, _ in have}
    AH = {c: acc_half(y, d[c].values) for _, c, _ in have}
    AD = {c: ((d[c].values > 0.5) == (y == 1.0)).astype(float) for _, c, _ in have}

    # level table (no intervals; differences below have them)
    lev = []
    for name, c, desc in have:
        lev.append({"model": name, "log-loss": f"{LL[c].mean():.5f}", "Brier": f"{BR[c].mean():.5f}",
                    "accuracy, decisive games (%)": f"{AD[c][dec].mean() * 100:.3f}",
                    "accuracy, draws = ½ (%)": f"{AH[c].mean() * 100:.3f}"})

    # differences, two-way. Computed in blocks of columns (same seed => the same resampling weights in every block).
    month = d["month"].values
    mos = sorted(np.unique(month))
    pdec = dec.mean()
    wdec = boot_draws(p_id, o_id, len(names), dec[:, None].astype(float), "T", n_boot=1000, seed=SEED)[:, 0]
    hc = {c for _, c, _ in have}
    nm = {c: n for n, c, _ in have}
    FULL_METRICS = {("p_b2", "p_b1"), ("p_f2", "p_b2"), ("p_full", "p_b2"), ("p_full", "p_f2"), ("p_gru", "p_f2"),
                    ("p_full_plus", "p_f2"), ("p_histonly", "p_f2"), ("p_gru", "p_b2")}
    comps = [("B2 − B1", "p_b2", "p_b1")]
    for name, c, _ in have:
        if c in ("p_b1", "p_b2"):
            continue
        comps.append((f"{name} − B2", c, "p_b2"))
        if c != "p_f2":
            comps.append((f"{name} − F2", c, "p_f2"))
    LADDER = [("p_b2nl", "p_b2", "rating curve made flexible (gap, white, pool)"),
              ("p_nohist", "p_b2nl", "+ own rating level, RD, games so far, activity, time since last game"),
              ("p_orderless", "p_nohist", "+ the player's past surprises, ORDER DESTROYED (mean so far, weights)"),
              ("p_full_plus", "p_orderless", "+ their order (last 10 surprises, fast/slow/28-day states): the time-order part"),
              ("p_states", "p_nohist", "(alt. path) + only the two filter states"),
              ("p_full", "p_states", "+ the last 10 surprises and ages on top of the two states"),
              ("p_full_plus", "p_full", "+ order-free summaries and a 28-day state on top of everything"),
              ("p_f2in", "p_b2nl", "flexible F2 inputs vs flexible B2 (compare F2 − B2)"),
              ("p_histonly", "p_f2", "ceiling on F2's own information set vs F2"),
              ("p_histonly", "p_f2in", "the rest of the surprise history on top of a flexible F2"),
              ("p_histonly_orderless", "p_b2", "F2's information with the order destroyed vs B2"),
              ("p_histonly", "p_histonly_orderless", "the time-order part within F2's information (clean shuffle check)"),
              ("p_full_plus", "p_histonly", "adding rating level, RD and activity on top of F2's information"),
              ("p_f2", "p_b2", "reference: F2 − B2 (linear)"),
              ("p_f2x", "p_f2", "F2 with RD- and experience-dependent weights vs F2"),
              ("p_lin3", "p_lin1", "logistic: states + interactions on top of the no-surprise logistic"),
              ("p_gru", "p_b2nl", "GRU vs flexible B2"),
              ("p_gru", "p_f2in", "GRU vs a flexible model of F2's five inputs"),
              ("p_gru", "p_gru_orderless", "GRU: the time-order part (clean shuffle check)")]
    ladder = [(f"{nm.get(a, a)} − {nm.get(b, b)}", a, b, why) for a, b, why in LADDER if a in hc and b in hc]

    def colfun(a, b, metric):
        if metric == "ll":
            return LL[a] - LL[b]
        if metric == "br":
            return BR[a] - BR[b]
        if metric == "ah":
            return AH[a] - AH[b]
        return np.where(dec, AD[a] - AD[b], 0.0)

    specs = []  # (key, a, b, metric)
    for lab, a, b in comps:
        for met in (("ll", "br", "ah", "ad") if (a, b) in FULL_METRICS else ("ll",)):
            specs.append(((a, b, met), a, b, met))
    for lab, a, b, _ in ladder:
        if (a, b, "ll") not in {k for k, *_ in specs}:
            specs.append(((a, b, "ll"), a, b, "ll"))
    res = {}
    for s0 in range(0, len(specs), 8):
        blk = specs[s0:s0 + 8]
        V = np.column_stack([colfun(a, b, met) for _, a, b, met in blk])
        dr = boot_draws(p_id, o_id, len(names), V, "T", n_boot=1000, seed=SEED)
        for jx, (key, a, b, met) in enumerate(blk):
            res[key] = (V[:, jx].mean(), dr[:, jx], [V[month == m, jx].mean() for m in mos])
        del V
        print(f"bootstrap block {s0 // 8 + 1} of {(len(specs) + 7) // 8}", flush=True)

    def ci(key, scale, decisive=False):
        pt_, dd, _ = res[key]
        if decisive:
            pt_, dd = pt_ / pdec, dd / wdec
        lo, hi = np.percentile(dd, [2.5, 97.5])
        return f"{pt_ * scale:+.2f} [{lo * scale:+.2f}, {hi * scale:+.2f}]"

    diff_rows, acc_rows = [], []
    for lab, a, b in comps:
        k = (a, b, "ll")
        neg = sum(v < 0 for v in res[k][2])
        diff_rows.append({"comparison": lab, "log-loss ×10⁻⁴ nats": ci(k, 1e4), "months < 0": f"{neg} of 7"})
        if (a, b) in FULL_METRICS:
            acc_rows.append({"comparison": lab, "log-loss ×10⁻⁴ nats": ci(k, 1e4),
                             "Brier ×10⁻⁴": ci((a, b, "br"), 1e4),
                             "accuracy, draws = ½ (pp)": ci((a, b, "ah"), 100),
                             "accuracy, decisive games (pp)": ci((a, b, "ad"), 100, decisive=True)})
    lad_rows = []
    for lab, a, b, why in ladder:
        k = (a, b, "ll")
        lad_rows.append({"step": why, "comparison": lab, "log-loss ×10⁻⁴ nats [95% two-way]": ci(k, 1e4),
                         "months < 0": f"{sum(v < 0 for v in res[k][2])} of 7"})

    # per-month log-loss differences for the key comparisons
    key = [(lab, a, b) for lab, a, b in comps if b == "p_f2" or (a, b) == ("p_f2", "p_b2")]
    mrows = []
    for i_m, m in enumerate(mos):
        row = {"test month": m, "rows": f"{(month == m).sum():,}"}
        for lab, a, b in key:
            row[lab] = f"{res[(a, b, 'll')][2][i_m] * 1e4:+.2f}"
        mrows.append(row)

    # forecast movement in expected-score points
    mov = []
    for name, c, _ in have:
        if c in ("p_b1", "p_b2"):
            continue
        dlt = np.abs(d[c].values - d["p_b2"].values) * 100
        dlf = np.abs(d[c].values - d["p_f2"].values) * 100
        mov.append({"model": name, "mean |p − B2| (points)": f"{dlt.mean():.2f}",
                    "share > 1 point from B2": f"{(dlt > 1).mean():.1%}",
                    "mean |p − F2| (points)": f"{dlf.mean():.2f}"})

    # feature importance
    imp_tabs = []
    for v in ("full", "full_plus", "histonly", "histonly_orderless", "orderless", "states", "b2off", "nohist", "f2in"):
        f = os.path.join(OUT, f"importance_{v}.csv")
        if os.path.exists(f):
            im = pd.read_csv(f, index_col=0).mean(1).sort_values(ascending=False)
            imp_tabs.append((v, im))
    logs = {}
    for v in ("full", "full_plus", "histonly", "histonly_orderless", "orderless", "states", "b2off", "nohist", "f2in", "shuffled"):
        f = os.path.join(OUT, f"lgbm_{v}_log.json")
        if os.path.exists(f):
            logs[v] = json.load(open(f))

    L = ["# Ceiling models: how much is left beyond the two-state filter? (EXPLORATORY (2017 dev): June–December 2017)", "",
         f"All {len(d):,} test player-games, rolling origins as in the paper (fit on months before the test month, "
         "settings chosen on the validation month only, test month scored once). Negative differences = the first model "
         "is better. Intervals: two-way player × opponent bootstrap (`scripts.twoway_primary.boot_draws`, mode T, 1,000 "
         "resamples, seed 0). Accuracy: pick the side with forecast > 0.5. *Decisive* = draws excluded "
         f"({(~dec).mean():.2%} of rows are draws); *draws = ½* = a draw scores half whichever side was picked.", "",
         "## Models", "", pd.DataFrame([(n, de) for n, _, de in have], columns=["model", "what it is"]).to_markdown(index=False), "",
         "## Levels", "", pd.DataFrame(lev).to_markdown(index=False), "",
         "## Accuracy and Brier barely move; log-loss sees the gain (two-way 95% intervals)", "",
         pd.DataFrame(acc_rows).to_markdown(index=False), "",
         "## Where the ceiling model's gain comes from (nested steps, two-way 95% intervals)", "",
         pd.DataFrame(lad_rows).to_markdown(index=False), "",
         "## All log-loss differences against B2 and F2 (two-way 95% intervals)", "", pd.DataFrame(diff_rows).to_markdown(index=False), "",
         "## Log-loss differences by test month (×10⁻⁴ nats)", "", pd.DataFrame(mrows).to_markdown(index=False), "",
         "## How far the forecasts move (expected-score points; 1 point = 0.01)", "", pd.DataFrame(mov).to_markdown(index=False), ""]
    if logs:
        L += ["## LightGBM settings chosen on validation (per origin: num_leaves, rounds)", ""]
        L += [f"- {v}: " + "; ".join(f"{e['test']} {e['num_leaves']}/{e['rounds']}" for e in lg) for v, lg in logs.items()]
        L += [""]
    for v, im in imp_tabs:
        L += [f"## Feature importance, GBM `{v}` (share of total split gain, mean over the 7 refits; top 15)", "",
              im.head(15).rename("gain share").to_frame().to_markdown(floatfmt=".3f"), ""]
    L += [stamp(SEED)]
    out = "\n".join(L)
    with open(os.path.join(WT, "results", "ceiling_lgbm.md"), "w") as fh:
        fh.write(out + "\n")
    print(out)


if __name__ == "__main__":
    main()
