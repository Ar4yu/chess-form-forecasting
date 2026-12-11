"""Player-level block bootstrap.

A player's games are not independent of each other, so we resample whole players
(with replacement) and recompute the metric. The 2.5th and 97.5th percentiles give a 95% interval.
"""
import numpy as np


def player_bootstrap(players, values, n_boot=500, seed=0):
    """Mean of `values` (rows x k columns) with players resampled.

    Returns (point estimate, lower, upper), each of length k.
    """
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    codes, uniq = _codes(players)
    n_players = len(uniq)
    sums = np.zeros((n_players, values.shape[1]))
    np.add.at(sums, codes, values)
    counts = np.bincount(codes, minlength=n_players).astype(float)

    rng = np.random.default_rng(seed)
    draws = np.empty((n_boot, values.shape[1]))
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, n_players, n_players), minlength=n_players)
        draws[b] = (w @ sums) / (w @ counts)
    point = sums.sum(0) / counts.sum()
    lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
    return point, lo, hi


def _codes(players):
    uniq, codes = np.unique(np.asarray(players), return_inverse=True)
    return codes, uniq


def player_bootstrap_diff(players, values, in_a, in_b, n_boot=500, seed=0, weights=None):
    """Difference of two group means, mean(values | in_a) - mean(values | in_b), with players resampled.

    Rows outside both groups are ignored. Optional row weights (for IPW or sampling weights).
    Returns (difference, lower, upper, bootstrap standard error).
    """
    values = np.asarray(values, dtype=float)
    a = np.asarray(in_a, dtype=float)
    b = np.asarray(in_b, dtype=float)
    w = np.ones(len(values)) if weights is None else np.asarray(weights, dtype=float)
    cols = np.column_stack([w * a * values, w * a, w * b * values, w * b])
    codes, uniq = _codes(players)
    sums = np.zeros((len(uniq), 4))
    np.add.at(sums, codes, cols)
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot)
    for i in range(n_boot):
        t = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq)) @ sums
        draws[i] = t[0] / t[1] - t[2] / t[3]
    t = sums.sum(0)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return t[0] / t[1] - t[2] / t[3], lo, hi, draws.std(ddof=1)


def twoway_bootstrap(players, opponents, values, n_boot=500, seed=0):
    """Mean of `values` (rows x k) with a two-way ("pigeonhole") bootstrap over usernames (Owen 2007).

    Every username gets a weight u ~ Poisson(1) in each resample, whether it appears as the player or the opponent;
    a row's weight is u(player) * u(opponent). So all games of a player move together, all games against one
    opponent move together, and the two rows of a game between two followed players get the same weights.
    Returns (point, lower, upper, standard error), each of length k.
    """
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    names, inv = np.unique(np.concatenate([np.asarray(players), np.asarray(opponents)]), return_inverse=True)
    p_id, o_id = inv[:len(values)], inv[len(values):]
    rng = np.random.default_rng(seed)
    draws = np.empty((n_boot, values.shape[1]))
    for b in range(n_boot):
        u = rng.poisson(1.0, len(names)).astype(float)
        w = u[p_id] * u[o_id]
        draws[b] = (w @ values) / w.sum()
    point = values.mean(0)
    lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
    return point, lo, hi, draws.std(0, ddof=1)
