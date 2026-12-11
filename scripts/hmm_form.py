"""Batch 4(d), optional: a hidden Markov model for form, compared with the two-kernel model.

States: off, normal, on. Given the state, P(score) = sigmoid(z + delta_state), where z is the logit of a B2 fitted on
April 2017 only (frozen), delta_off = -delta, delta_normal = 0, delta_on = +delta (symmetric, as the data suggest).
Between two games of the same player and pool, the state is kept with probability exp(-gap / tau) and otherwise
redrawn from the stationary distribution (pi_off = pi_on = p, pi_normal = 1 - 2p). So tau is the state's time
constant, directly comparable with the kernel's tau. Draws use the fractional likelihood p^s (1-p)^(1-s).

Fit: maximum likelihood of (delta, p, tau) by the forward algorithm on April-May 2017 (training months).
Test: run the filter forward through June-December with the parameters frozen; the one-step predictive probability
is scored by log-loss on the test months. Players: a random 3,000 cohort players (seed 0) active in April-May, to keep
the run short. EXPLORATORY.

Usage: .venv/bin/python -m scripts.hmm_form
"""
import os

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.bootstrap import player_bootstrap
from src.data import ROOT
from src.form import fit_logit, logloss, predict_logit
from src.provenance import stamp

SEED = 0
N_PLAYERS = 3000
POOLS = ["Blitz", "Bullet", "Classical"]


def prepare():
    rows = pd.read_parquet(os.path.join(ROOT, "data", "rows_cohort.parquet"),
                           columns=["player", "game_id", "pool", "ts", "month", "score", "diff", "is_white"])
    rows = rows[rows["pool"].isin(POOLS)]
    early = rows[rows["month"].isin(["2017-04", "2017-05"])]["player"].unique()
    rng = np.random.default_rng(SEED)
    chosen = set(rng.choice(np.sort(early), min(N_PLAYERS, len(early)), replace=False))
    z = np.zeros(len(rows))
    for pool in POOLS:
        apr = ((rows["month"] == "2017-04") & (rows["pool"] == pool)).values
        sel = (rows["pool"] == pool).values
        X = np.column_stack([rows["diff"].values / 400.0, rows["is_white"].values])
        b = fit_logit(X[apr], rows["score"].values[apr])
        z[sel] = b[0] + X[sel] @ b[1:]
    rows["z"] = z
    r = rows[rows["player"].isin(chosen)].sort_values(["player", "pool", "ts", "game_id"]).reset_index(drop=True)
    r["grp"] = pd.factorize(r["player"] + "|" + r["pool"])[0]
    r["pos"] = r.groupby("grp").cumcount()
    t = r["ts"].values.astype("datetime64[s]").astype(np.int64).astype(float)
    same = r["grp"].values[1:] == r["grp"].values[:-1]
    gap = np.full(len(r), np.nan)
    gap[1:][same] = (t[1:] - t[:-1])[same]
    r["gap"] = gap
    return r


def forward(r, delta, p, tau):
    """One-step predictive P(score) for every row, and the log-likelihood contributions."""
    grp, pos = r["grp"].values, r["pos"].values
    z, s, gap = r["z"].values, r["score"].values, r["gap"].values
    pi = np.array([p, 1 - 2 * p, p])
    d = np.array([-delta, 0.0, delta])
    n_g = grp.max() + 1
    post = np.tile(pi, (n_g, 1))
    pred = np.zeros(len(r))
    order = np.argsort(pos, kind="stable")
    bounds = np.searchsorted(pos[order], np.arange(pos.max() + 2))
    for k in range(pos.max() + 1):
        idx = order[bounds[k]:bounds[k + 1]]
        g = group = grp[idx]
        if k == 0:
            prior = np.tile(pi, (len(idx), 1))
        else:
            stay = np.exp(-gap[idx] / tau)[:, None]
            prior = stay * post[group] + (1 - stay) * pi[None, :]
        pk = 1 / (1 + np.exp(-(z[idx][:, None] + d[None, :])))
        pred[idx] = (prior * pk).sum(1)
        lik = pk ** s[idx][:, None] * (1 - pk) ** (1 - s[idx][:, None])
        w = prior * lik
        post[g] = w / w.sum(1, keepdims=True)
    return pred


def main(max_delta=3.0):
    r = prepare()
    train = r["month"].isin(["2017-04", "2017-05"]).values
    test = (r["month"] >= "2017-06").values
    y = r["score"].values
    rt = r[train].copy()
    rt["pos"] = rt.groupby("grp").cumcount()

    def nll(theta):
        delta, p, logtau = theta
        if not (0 < delta < max_delta and 0 < p < 0.49):
            return 1e9
        pred = forward(rt, delta, p, np.exp(logtau))
        return logloss(rt["score"].values, pred).mean()

    best = None
    for start in ([0.3, 0.1, np.log(1800)], [min(0.6, 0.9 * max_delta), 0.05, np.log(600)], [0.2, 0.2, np.log(86400)]):
        res = minimize(nll, start, method="Nelder-Mead", options={"maxiter": 200, "xatol": 1e-3, "fatol": 1e-7})
        print(start, res.x, res.fun, flush=True)
        if best is None or res.fun < best.fun:
            best = res
    delta, p, logtau = best.x
    tau = np.exp(logtau)
    pred = forward(r, delta, p, tau)
    base = 1 / (1 + np.exp(-r["z"].values))
    ll_h, ll_b = logloss(y, pred), logloss(y, base)
    pt, lo, hi = player_bootstrap(r["player"].values[test], (ll_h - ll_b)[test], seed=SEED)
    # the two-kernel model on the same test rows (its own B2 as the base)
    form = pd.read_parquet(os.path.join(ROOT, "data", "predictions_form.parquet"))
    m = r[test][["player", "game_id"]].merge(form, on=["player", "game_id"])
    d2 = logloss(m["y"], m["p_form2"]) - logloss(m["y"], m["p_B2"])
    pt2, lo2, hi2 = player_bootstrap(m["player"].values, d2.values, seed=SEED)
    L = [f"# Hidden Markov model for form (batch 4d, optional, EXPLORATORY){'' if max_delta >= 3 else f', shift bounded at |delta| < {max_delta}'}", "",
         "Three states (off, normal, on), symmetric shifts ±δ on the logit of an April-only B2, a state kept between games "
         "with probability exp(−gap/τ). Fitted by maximum likelihood on April–May 2017 (3 Nelder–Mead starts), frozen, "
         f"run forward through June–December. Subsample: {r['player'].nunique():,} players (seed 0), {test.sum():,} test rows.", "",
         f"- **Fitted:** δ = {delta:.3f} (logit units; ±{delta / 1.785 * 400 / 1:.0f} rating points on B2's Blitz scale), "
         f"P(off) = P(on) = {p:.3f}, τ = {tau / 60:.1f} min (half-life {tau * np.log(2) / 60:.1f} min). Training log-loss "
         f"{best.fun:.5f}.",
         f"- **Test log-loss minus its base (April-only B2):** {pt[0]:+.5f} [{lo[0]:+.5f}, {hi[0]:+.5f}] nats per game.",
         f"- **Two-kernel model on the same test rows, minus its B2:** {pt2[0]:+.5f} [{lo2[0]:+.5f}, {hi2[0]:+.5f}] "
         f"({len(m):,} rows matched).", "",
         "Reading: the HMM's τ is a second, independent estimate of the form time scale. If its gain is smaller than the "
         "two-kernel model's, the kernel model stays the headline (the HMM has no slow component).", "", stamp(SEED)]
    out = "\n".join(L)
    name = "hmm_form.md" if max_delta >= 3 else "hmm_form_bounded.md"
    with open(os.path.join(ROOT, "draft", name), "w") as f:
        f.write(out + "\n")
    print(out)


if __name__ == "__main__":
    import sys
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 3.0)
