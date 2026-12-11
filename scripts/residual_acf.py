"""Batch 4(a): is there structure left in B2's residuals? (Course Ch. 3 §3.4-3.8 and Ch. 4 §4.6.)

Each player's residual series (score minus B2, test months June-December, one series per player and pool, in time
order). The series are short, binary-valued and irregularly spaced, so the ACF is pooled across players:
    rho_k = [mean over all same-series pairs k games apart of (x_t - m)(x_{t+k} - m)] / [mean of (x_t - m)^2]
with two choices of centre m:
  - the overall mean: keeps each player's persistent offset, so a slow, player-level component (lag) shows up as
    autocorrelation that does not die out;
  - each series' own mean: removes the offset, leaving within-player dynamics, but biased down by about -1/T
    (Ch. 3: "the bias is additive"). The B2 null (results simulated from B2, ratings fixed) measures that bias.
PACF from the pooled ACF by the Durbin-Levinson recursion. Ljung-Box per series (100+ games). Then the same
correlation by CLOCK time between the two games, in bins, since the series are irregular.

Usage: .venv/bin/python -m scripts.residual_acf
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2

from scripts.key_figure import draw_rates, simulate_null
from src.data import ROOT
from src.provenance import stamp

SEED = 0
MAX_LAG = 50
MAX_PAIR_LAG = 300
TBINS = [0, 600, 1800, 3600, 3 * 3600, 12 * 3600, 86400, 3 * 86400, 7 * 86400, 14 * 86400, 30 * 86400, np.inf]
TLABELS = ["<10 min", "10-30 min", "30-60 min", "1-3 h", "3-12 h", "12-24 h", "1-3 d", "3-7 d", "1-2 wk", "2-4 wk", ">4 wk"]


def pooled_acf(x, grp, max_lag, centre):
    m = np.full(len(x), x.mean()) if centre == "overall" else (
        np.bincount(grp, x) / np.bincount(grp))[grp]
    d = x - m
    var = np.mean(d * d)
    acf, npairs = [], []
    for k in range(1, max_lag + 1):
        same = grp[k:] == grp[:-k]
        prod = d[k:][same] * d[:-k][same]
        acf.append(prod.mean() / var)
        npairs.append(same.sum())
    return np.array(acf), np.array(npairs)


def pacf_from_acf(rho):
    """Durbin-Levinson: partial autocorrelations phi_kk from autocorrelations rho_1..rho_K."""
    K = len(rho)
    r = np.concatenate([[1.0], rho])
    phi = np.zeros((K + 1, K + 1))
    out = []
    for k in range(1, K + 1):
        num = r[k] - sum(phi[k - 1, j] * r[k - j] for j in range(1, k))
        den = 1 - sum(phi[k - 1, j] * r[j] for j in range(1, k))
        phi[k, k] = num / den
        for j in range(1, k):
            phi[k, j] = phi[k - 1, j] - phi[k, k] * phi[k - 1, k - j]
        out.append(phi[k, k])
    return np.array(out)


def ljung_box_share(x, grp, lags=(10, 20), min_len=100):
    """Share of series (100+ games) whose Ljung-Box test rejects white noise at 5%."""
    out = {L: [] for L in lags}
    starts = np.flatnonzero(np.r_[True, grp[1:] != grp[:-1]])
    ends = np.r_[starts[1:], len(grp)]
    for s, e in zip(starts, ends):
        n = e - s
        if n < min_len:
            continue
        y = x[s:e] - x[s:e].mean()
        v = y @ y
        r = np.array([y[k:] @ y[:-k] / v for k in range(1, max(lags) + 1)])
        for L in lags:
            Q = n * (n + 2) * np.sum(r[:L] ** 2 / (n - np.arange(1, L + 1)))
            out[L].append(chi2.sf(Q, L) < 0.05)
    return {L: (np.mean(v), len(v)) for L, v in out.items()}


def clock_corr(x, grp, ts, centre):
    m = np.full(len(x), x.mean()) if centre == "overall" else (np.bincount(grp, x) / np.bincount(grp))[grp]
    d = x - m
    var = np.mean(d * d)
    sums = np.zeros(len(TLABELS))
    cnt = np.zeros(len(TLABELS))
    for k in range(1, MAX_PAIR_LAG + 1):
        same = grp[k:] == grp[:-k]
        dt = (ts[k:] - ts[:-k])[same]
        b = np.digitize(dt, TBINS[1:-1])
        sums += np.bincount(b, d[k:][same] * d[:-k][same], len(TLABELS))
        cnt += np.bincount(b, minlength=len(TLABELS))
    return sums / cnt / var, cnt


def main():
    pred = pd.read_parquet(os.path.join(ROOT, "data", "predictions.parquet"))
    rows = pd.read_parquet(os.path.join(ROOT, "data", "rows_cohort.parquet"), columns=["month", "pool", "score"])
    rng = np.random.default_rng(SEED)
    sims = []
    for mth in sorted(pred["origin"].unique()):
        test = pred[pred["origin"] == mth]
        sims.append(simulate_null(test, draw_rates(rows, sorted(x for x in rows["month"].unique() if x < mth)), rng))
    sim = pd.concat(sims).loc[pred.index]
    pred["resid"] = pred["score"] - pred["p_B2"]
    pred["resid_null"] = sim["score"] - sim["p"]
    pred = pred.sort_values(["player", "pool", "ts", "game_id"]).reset_index(drop=True)
    grp = pd.factorize(pred["player"] + "|" + pred["pool"])[0]
    ts = pred["ts"].values.astype("datetime64[s]").astype(np.int64)

    res = {}
    for name, col, centre in (("real, overall mean", "resid", "overall"), ("real, own mean", "resid", "own"),
                              ("null, overall mean", "resid_null", "overall"), ("null, own mean", "resid_null", "own")):
        a, npairs = pooled_acf(pred[col].values, grp, MAX_LAG, centre)
        c, cnt = clock_corr(pred[col].values, grp, ts, centre)
        res[name] = (a, npairs, c, cnt)
        print(name, flush=True)
    lb_real = ljung_box_share(pred["resid"].values, grp)
    lb_null = ljung_box_share(pred["resid_null"].values, grp)

    lags = np.arange(1, MAX_LAG + 1)
    tab = pd.DataFrame({"lag (games)": lags,
                        "real, overall mean": res["real, overall mean"][0],
                        "real, own mean": res["real, own mean"][0],
                        "null, own mean (bias)": res["null, own mean"][0],
                        "real minus null, own mean": res["real, own mean"][0] - res["null, own mean"][0],
                        "pairs": res["real, own mean"][1]})
    tab["lag (games)"] = tab["lag (games)"].astype(str)
    tab["pairs"] = tab["pairs"].map("{:,}".format)
    pacf = pacf_from_acf(res["real, own mean"][0] - res["null, own mean"][0])
    tab["PACF of (real − null), own mean"] = pacf
    band = 1.96 / np.sqrt(res["real, own mean"][1])
    ct = pd.DataFrame({"time between the two games": TLABELS,
                       "real, overall mean": res["real, overall mean"][2],
                       "real, own mean": res["real, own mean"][2],
                       "null, own mean (bias)": res["null, own mean"][2],
                       "real minus null, own mean": res["real, own mean"][2] - res["null, own mean"][2],
                       "pairs": [f"{int(v):,}" for v in res["real, own mean"][3]]})
    tab.to_csv(os.path.join(ROOT, "draft", "residual_acf.csv"), index=False)
    ct.to_csv(os.path.join(ROOT, "draft", "residual_corr_clock.csv"), index=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3))
    ax = axes[0]
    ax.plot(lags, tab["real, overall mean"], "o-", ms=3, color="tab:gray", label="real, centred on overall mean")
    ax.plot(lags, tab["real, own mean"], "o-", ms=3, color="tab:blue", label="real, centred on each player's mean")
    ax.plot(lags, tab["null, own mean (bias)"], "--", color="tab:blue", alpha=0.6, label="null (no structure), own mean: the −1/T bias")
    ax.fill_between(lags, -band, band, color="k", alpha=0.08, label="±1.96/√pairs (iid band)")
    ax.axhline(0, color="k", lw=0.7)
    ax.set_xlabel("Lag in games (same player and pool)")
    ax.set_ylabel("Pooled autocorrelation of B2 residuals")
    ax.set_title("ACF by lag in games", fontsize=10)
    ax.legend(fontsize=7)
    ax = axes[1]
    x = np.arange(len(TLABELS))
    ax.plot(x, ct["real, overall mean"], "o-", color="tab:gray", label="real, overall mean")
    ax.plot(x, ct["real, own mean"], "o-", color="tab:blue", label="real, own mean")
    ax.plot(x, ct["null, own mean (bias)"], "--", color="tab:blue", alpha=0.6, label="null, own mean")
    ax.axhline(0, color="k", lw=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(TLABELS, rotation=40, fontsize=7)
    ax.set_xlabel("Clock time between the two games")
    ax.set_title("Correlation of residuals by clock time apart (pairs up to 300 games apart)", fontsize=10)
    ax.legend(fontsize=7)
    fig.suptitle("Is there structure left in B2's residuals? June–December 2017 (exploratory)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "draft", "residual_acf.png"), dpi=150)

    L = ["# Structure left in B2's residuals (batch 4a, EXPLORATORY: June–December 2017)", "",
         "Course: Ch. 3 §3.4–3.8 (ACF, PACF, white noise and residual thinking) and Ch. 4 §4.6 (a good model's residuals "
         "show no autocorrelation). Ljung–Box is the standard portmanteau test of the first L autocorrelations together; "
         "it is not in the book but formalises the same check.", "",
         f"Series: {grp.max() + 1:,} player-pool residual series, {len(pred):,} games. Centring on each series' own mean "
         "removes the player's persistent offset but biases every lag down by about −1/T (Ch. 3: an additive bias no "
         "denominator fixes); the null column measures that bias by running the same estimator on residuals simulated "
         "from B2 itself.", "",
         "## ACF and PACF by lag in games (first 10 lags; all 50 in `draft/residual_acf.csv`)", "",
         tab.head(10).to_markdown(index=False, floatfmt="+.4f"), "",
         f"Lags 11–50, real minus null (own mean): mean {tab['real minus null, own mean'][10:].mean():+.4f}, "
         f"range {tab['real minus null, own mean'][10:].min():+.4f} to {tab['real minus null, own mean'][10:].max():+.4f}. "
         f"Overall-mean ACF at lag 50: {tab['real, overall mean'].iloc[-1]:+.4f}.", "",
         "## Ljung–Box, per series with 100+ test games", "",
         "| | lags | share rejecting white noise at 5% | series |", "|---|---|---|---|"]
    for Lg in (10, 20):
        L.append(f"| real residuals | {Lg} | {lb_real[Lg][0]:.1%} | {lb_real[Lg][1]:,} |")
        L.append(f"| null residuals (should be about 5%) | {Lg} | {lb_null[Lg][0]:.1%} | {lb_null[Lg][1]:,} |")
    L += ["", "## Correlation by clock time between the two games", "", ct.to_markdown(index=False, floatfmt="+.4f"), "",
          stamp(SEED)]
    out = "\n".join(L)
    with open(os.path.join(ROOT, "draft", "residual_acf.md"), "w") as f:
        f.write(out + "\n")
    print(out)


if __name__ == "__main__":
    main()
