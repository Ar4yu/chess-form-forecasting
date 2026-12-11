"""Within-player (fixed-effects) post-streak gap by idle-time class, with player or two-way bootstrap intervals.

Model, on rows with 0 or 2+ of the streak:  resid ~ class dummies + class x (streak >= 2) + one intercept per player.
Classes: quick (idle <= 10 min), medium (10-60 min), slow (> 1 h), the pd.cut bins of scripts/timescale_confounds.py.
Returned: the quick-class post-streak gap minus the slow-class one, its 95% interval and standard error.
The player intercepts are removed by subtracting each player's (weighted) mean, then weighted least squares.
"""
import numpy as np
import pandas as pd


def fe_quick_minus_slow(resid, streak, idle, player, opponent, n_boot=500, seed=0, mode="twoway"):
    resid, streak, idle = np.asarray(resid, float), np.asarray(streak), np.asarray(idle, float)
    m = ((streak == 0) | (streak >= 2)) & ~np.isnan(idle)
    cls = np.where(idle[m] <= 600, 0, np.where(idle[m] <= 3600, 1, 2))
    s = (streak[m] >= 2).astype(float)
    X = np.column_stack([(cls == 1), (cls == 2)] + [(cls == c) * s for c in range(3)]).astype(float)
    y = resid[m]
    codes = pd.factorize(np.asarray(player)[m])[0]
    n_pl = codes.max() + 1
    names, inv = np.unique(np.concatenate([np.asarray(player)[m], np.asarray(opponent)[m]]), return_inverse=True)
    p_id, o_id = inv[:m.sum()], inv[m.sum():]

    def fit(w):
        sw = np.bincount(codes, w, n_pl)
        ok = sw > 0
        den = np.where(ok, sw, 1)
        mean = lambda v: (np.bincount(codes, w * v, n_pl) / den)[codes]
        Xd = X - np.column_stack([mean(X[:, j]) for j in range(X.shape[1])])
        yd = y - mean(y)
        beta = np.linalg.solve((Xd * w[:, None]).T @ Xd, (Xd * w[:, None]).T @ yd)
        return beta[2] - beta[4]

    point = fit(np.ones(len(y)))
    if n_boot == 0:
        return point, np.nan, np.nan, np.nan, int(m.sum())
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        if mode == "player":
            w = np.bincount(rng.integers(0, n_pl, n_pl), minlength=n_pl).astype(float)[codes]
        else:
            u = rng.poisson(1.0, len(names)).astype(float)
            w = u[p_id] * u[o_id]
        draws.append(fit(w))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return point, lo, hi, float(np.std(draws, ddof=1)), int(m.sum())
