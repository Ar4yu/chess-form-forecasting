"""Batch 5 analysis: move quality in the stratified Stockfish sample (EXPLORATORY, June-December 2017).

Outcome: Lichess accuracy (and ACPL) of the sampled player's own moves, from our Stockfish (one source).
Weights: each evaluated game counts 1 / (its stratum's sampling probability) = eligible games / evaluated games.

(1) Within player: accuracy ~ cell dummies (streak state x idle) + opponent rating + own rating + hour + pool,
    with player fixed effects, weighted; player-bootstrap intervals (500, seed 0). Contrasts: streak minus neutral in
    quick returns, in slow returns, and the difference (quick minus slow) = does it fade?
(2) The decaying-form model with accuracy as the outcome: accuracy ~ w_fast * form(tau_fast) + w_slow * form(tau_slow)
    + controls + player fixed effects, where form is built from earlier SCORE residuals (scripts.form_kernel). tau
    profiled by weighted within-player squared error; player bootstrap of the chosen tau.

Usage: .venv/bin/python -m scripts.move_quality_v2 analyse
"""
import os

import numpy as np
import pandas as pd

from scripts.form_kernel import FAST, SLOW, build
from src.accuracy import game_accuracy_cp, game_acpl_cp
from src.bootstrap import _codes
from src.data import ROOT
from src.form import TAU_GRID_S, tau_label
from src.provenance import stamp

SEED = 0
CELLS = ["3+ losses, quick", "3+ wins, quick", "neutral, quick", "3+ losses, slow", "3+ wins, slow", "neutral, slow"]


def load():
    s = pd.read_parquet(os.path.join(ROOT, "data", "sf2_sample.parquet"))
    e = pd.read_parquet(os.path.join(ROOT, "data", "sf2_evals.parquet"))
    d = s.merge(e, on="game_id")
    acc, acpl = [], []
    for cps, white in zip(d["cps"], d["is_white"]):
        a, c = game_accuracy_cp(list(cps)), game_acpl_cp(list(cps))
        acc.append(np.nan if not a else (a[0] if white == 1 else a[1]))
        acpl.append(np.nan if not c else (c[0] if white == 1 else c[1]))
    d["accuracy"], d["acpl"] = acc, acpl
    d = d.dropna(subset=["accuracy"])
    n_eval = d.groupby("stratum")["game_id"].transform("size")
    d["w"] = d["N_stratum"] / n_eval
    d["hour"] = d["ts"].dt.hour + d["ts"].dt.minute / 60
    return d.reset_index(drop=True)


def controls(d):
    return [(d["opp_elo"].values - 1500) / 400, (d["elo"].values - 1500) / 400,
            np.sin(2 * np.pi * d["hour"].values / 24), np.cos(2 * np.pi * d["hour"].values / 24),
            (d["pool"].values == "Bullet").astype(float), (d["pool"].values == "Classical").astype(float)]


def wfe(d, X, y, w, n_boot=500, demean=True):
    """Weighted least squares with player fixed effects (weighted within-player demeaning), player bootstrap.
    demean=False: no fixed effects, an intercept instead (between-player, controls only); still clustered by player.
    Returns (coef, bootstrap draws)."""
    codes, uniq = _codes(d["player"].values)
    sw = np.bincount(codes, w, len(uniq))
    if demean:
        Xm = X - (np.stack([np.bincount(codes, w * X[:, j], len(uniq)) for j in range(X.shape[1])], 1) / sw[:, None])[codes]
        ym = y - (np.bincount(codes, w * y, len(uniq)) / sw)[codes]
    else:
        X = np.column_stack([X, np.ones(len(y))])
        Xm, ym = X, y
    k = X.shape[1]
    XtX = np.zeros((len(uniq), k, k))
    for i in range(k):
        for j in range(i, k):
            XtX[:, i, j] = XtX[:, j, i] = np.bincount(codes, w * Xm[:, i] * Xm[:, j], len(uniq))
    Xty = np.stack([np.bincount(codes, w * Xm[:, j] * ym, len(uniq)) for j in range(k)], 1)
    ridge = 1e-8 * np.eye(k)
    beta = np.linalg.solve(XtX.sum(0) + ridge, Xty.sum(0))
    rng = np.random.default_rng(SEED)
    draws = np.array([np.linalg.solve(np.tensordot(b, XtX, 1) + ridge, b @ Xty)
                      for b in (np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq)).astype(float)
                                for _ in range(n_boot))])
    return beta, draws, (XtX, Xty, ym, Xm, codes, len(uniq))


def ci(v):
    return f"{np.mean(v[0]):+.2f} [{np.percentile(v[1], 2.5):+.2f}, {np.percentile(v[1], 97.5):+.2f}]"


def main():
    d = load()
    L = ["# Move quality in the stratified Stockfish sample (batch 5, EXPLORATORY)", "",
         "Sample design: `scripts/move_quality_v2.py` (6 strata = streak state × idle time; established players; "
         "June–December 2017; games already analysed on Lichess are included and re-evaluated by our Stockfish, so "
         "there is one evaluation source). Stockfish 19, 50,000 nodes per position, 1 thread, 16 MB hash. Weights = "
         "1/(sampling probability of the stratum).", ""]
    summ = d.groupby("stratum").agg(evaluated=("game_id", "size"), eligible=("N_stratum", "first"),
                                    players=("player", "nunique"),
                                    mean_accuracy=("accuracy", "mean"), mean_acpl=("acpl", "mean"))
    for c in ("evaluated", "eligible", "players"):
        summ[c] = summ[c].map("{:,}".format)
    L += ["## Sample", "", summ.to_markdown(floatfmt=".2f"), ""]

    out_rows = []
    for outcome, demean in (("accuracy", True), ("accuracy", False), ("acpl", True), ("acpl", False)):
        y = d[outcome].values.astype(float)
        cell_cols = [(d["stratum"].values == c).astype(float) for c in CELLS[:-1]]   # reference: neutral, slow
        X = np.column_stack(cell_cols + controls(d))
        beta, draws, _ = wfe(d, X, y, d["w"].values, demean=demean)
        idx = {c: i for i, c in enumerate(CELLS[:-1])}

        def comb(a, b):  # cell a minus cell b
            va = beta[idx[a]] if a in idx else 0.0
            vb = beta[idx[b]] if b in idx else 0.0
            da = draws[:, idx[a]] if a in idx else 0.0
            db = draws[:, idx[b]] if b in idx else 0.0
            return va - vb, da - db
        for kind in ("losses", "wins"):
            q = comb(f"3+ {kind}, quick", "neutral, quick")
            s = comb(f"3+ {kind}, slow", "neutral, slow")
            dd = (q[0] - s[0], q[1] - s[1])
            out_rows.append({"outcome": outcome, "comparison": "within player (fixed effects)" if demean else "between players (rating controls)", "after 3+": kind, "quick returns (<10 min): streak − neutral": ci(q),
                             "slow returns (>1 h): streak − neutral": ci(s), "quick − slow (does it fade?)": ci(dd)})
    per_player = d.groupby("player").size()
    L += ["## (1) Streak games minus neutral games", "",
          "Points of accuracy (0–100) or centipawns of ACPL (lower is better). Controls: opponent rating, own rating, "
          "hour of day, pool; sampling weights; 95% player-bootstrap intervals. Two versions: **within player** (player "
          "fixed effects: compares a player's streak games with their own neutral games) and **between players** "
          "(no fixed effects; own rating stands in for skill). The sample spreads over many players "
          f"({len(per_player):,} players, median {per_player.median():.0f} evaluated games each), so the within-player "
          "version rests on the minority of players with several sampled games and is much noisier.", "",
          pd.DataFrame(out_rows).to_markdown(index=False), ""]

    # (2) decaying-form model with accuracy as the outcome
    rows, F = build()
    key = pd.Series(np.arange(len(rows)), index=pd.MultiIndex.from_arrays([rows["player"], rows["game_id"]]))
    pos = key.reindex(pd.MultiIndex.from_arrays([d["player"], d["game_id"]])).values
    ok = ~np.isnan(pos)
    dd_ = d[ok].reset_index(drop=True)
    Fd = F[pos[ok].astype(int)]
    y = dd_["accuracy"].values.astype(float)
    w = dd_["w"].values
    C = np.column_stack(controls(dd_))
    jf = [list(TAU_GRID_S).index(t) for t in FAST]
    js = [list(TAU_GRID_S).index(t) for t in SLOW]
    # profile: weighted within-player SSE for each (fast, slow) pair, per player sums for the bootstrap
    codes, uniq = _codes(dd_["player"].values)
    sse = np.zeros((len(uniq), len(jf), len(js)))
    coefs = {}
    for a, j1 in enumerate(jf):
        for b, j2 in enumerate(js):
            X = np.column_stack([Fd[:, j1], Fd[:, j2], C])
            beta, _, (XtX, Xty, ym, Xm, cd, n) = wfe(dd_, X, y, w, n_boot=1)
            r = ym - Xm @ beta
            sse[:, a, b] = np.bincount(cd, w * r * r, n)
            coefs[(a, b)] = beta[:2]
    tot = sse.sum(0)
    a0, b0 = np.unravel_index(np.argmin(tot), tot.shape)
    rng = np.random.default_rng(SEED)
    picks = np.array([np.unravel_index(np.argmin(np.tensordot(np.bincount(rng.integers(0, len(uniq), len(uniq)),
                                                                          minlength=len(uniq)), sse, 1)), tot.shape)
                      for _ in range(500)])
    fhl = np.array(FAST)[picks[:, 0]] * np.log(2)
    shl = np.array(SLOW)[picks[:, 1]] * np.log(2)
    X = np.column_stack([Fd[:, jf[a0]], Fd[:, js[b0]], C])
    beta, draws, _ = wfe(dd_, X, y, w)
    L += ["## (2) The decaying-form model with accuracy as the outcome", "",
          "accuracy = w_fast·form(τ_fast) + w_slow·form(τ_slow) + controls + player fixed effects, where form is the "
          "same feature as in the score model (earlier score residuals, decayed in clock time). τ pair chosen by "
          "weighted within-player squared error on this sample (in-sample: the sample is too small to hold out a month).", "",
          f"- Chosen: fast τ = {tau_label(FAST[a0])} (half-life {tau_label(FAST[a0] * np.log(2))}), slow τ = "
          f"{tau_label(SLOW[b0])} (half-life {tau_label(SLOW[b0] * np.log(2))}).",
          f"- Player bootstrap of the choice (500): fast half-life {tau_label(np.percentile(fhl, 2.5))} to "
          f"{tau_label(np.percentile(fhl, 97.5))}; slow half-life {tau_label(np.percentile(shl, 2.5))} to "
          f"{tau_label(np.percentile(shl, 97.5))}.",
          f"- Weights (accuracy points per unit of form): fast {beta[0]:+.2f} [{np.percentile(draws[:, 0], 2.5):+.2f}, "
          f"{np.percentile(draws[:, 0], 97.5):+.2f}], slow {beta[1]:+.2f} [{np.percentile(draws[:, 1], 2.5):+.2f}, "
          f"{np.percentile(draws[:, 1], 97.5):+.2f}].",
          f"- Rows: {len(dd_):,} evaluated games, {len(uniq):,} players.", "", stamp(SEED)]
    out = "\n".join(L)
    with open(os.path.join(ROOT, "draft", "move_quality_v2.md"), "w") as f:
        f.write(out + "\n")
    print(out)


if __name__ == "__main__":
    main()
