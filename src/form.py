"""The decaying-form feature and a small logistic fitter.

form_t(tau) = sum over the player's earlier games k in the same pool of r_k * exp(-(t - t_k) / tau)

where r_k is game k's residual (score minus a B2 fitted on April 2017 only, so it never uses later information) and
t - t_k is clock time between the two games' starts. Computed with the recursion
    form_t = exp(-(t - t_prev) / tau) * (form_prev + r_prev)
which is an AR(1)-type state with a time-varying decay: the course's Ch. 5 state with |A| < 1, sampled irregularly.
"""
import numpy as np

TAU_GRID_S = np.array([60, 120, 300, 600, 1200, 1800, 3600, 2 * 3600, 4 * 3600, 8 * 3600, 16 * 3600,
                       86400, 2 * 86400, 4 * 86400, 7 * 86400, 14 * 86400, 28 * 86400], dtype=float)


def tau_label(s):
    s = float(s)
    if s < 3600:
        return f"{s / 60:.3g} min"
    if s < 86400:
        return f"{s / 3600:.3g} h"
    return f"{s / 86400:.3g} d"


def form_features(group, pos, ts, r, taus):
    """Rows must be sorted by group then time; pos = position within group (0, 1, 2, ...).
    Returns an array (rows x len(taus)) of form values, using only earlier games."""
    n_groups = group.max() + 1
    state = np.zeros((n_groups, len(taus)))
    last_t = np.zeros(n_groups)
    out = np.zeros((len(r), len(taus)), dtype=np.float32)
    order = np.argsort(pos, kind="stable")
    bounds = np.searchsorted(pos[order], np.arange(pos.max() + 2))
    inv_tau = 1.0 / np.asarray(taus, dtype=float)
    for k in range(pos.max() + 1):
        idx = order[bounds[k]:bounds[k + 1]]
        g = group[idx]
        if k == 0:
            f = np.zeros((len(idx), len(taus)))
        else:
            f = state[g] * np.exp(-np.outer(ts[idx] - last_t[g], inv_tau))
        out[idx] = f
        state[g] = f + r[idx][:, None]
        last_t[g] = ts[idx]
    return out


def fit_logit(X, y, iters=25, ridge=1e-4):
    """Logistic regression by Newton steps (IRLS), fractional targets allowed (a draw is y = 0.5).
    Minimises the mean log-loss plus a tiny ridge. Intercept added here; returns coefficients incl. intercept."""
    Xi = np.column_stack([np.ones(len(X)), X])
    b = np.zeros(Xi.shape[1])
    n = len(y)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(Xi @ b)))
        grad = Xi.T @ (y - p) / n - ridge * b
        H = (Xi * (p * (1 - p))[:, None]).T @ Xi / n + ridge * np.eye(len(b))
        step = np.linalg.solve(H, grad)
        b += step
        if np.max(np.abs(step)) < 1e-9:
            break
    return b


def predict_logit(b, X):
    return 1 / (1 + np.exp(-(b[0] + X @ b[1:])))


def logloss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


# ---------------------------------------------------------------------------------------------------------------
# The finished-games-only state (primary since 16 Nov 2026, after Prof. Preciado's 12 Nov feedback).
#
#   state_t(tau) = sum over the player's earlier games k in the pool WITH end_k <= t of r_k * exp(-(t - t_k) / tau)
#
# A game's surprise enters the state only once that game has (by the chosen end-time rule) finished. Decay is still
# measured from the game's start. No game is dropped and every game is scored.
# ---------------------------------------------------------------------------------------------------------------
END_RULES = ("old", "finished", "clockmax")


def end_times(ts, duration_s, base_s=None, inc_s=None, n_ply=None, rule="finished", buffer_s=0.0):
    """Estimated end time of every game (seconds), under an end-time rule.

    'finished' : start + clock time both sides used (+ buffer_s, a conservative margin).
    'clockmax' : start + the most the two clocks could have run: 2*base + increment*plies (+ buffer_s), never less
                 than the 'finished' estimate. A game cannot outlast its clocks, so this is the "certain" rule
                 (up to server lag and the rare +15 s gift, which buffer_s can cover).
    'old'      : -inf, i.e. every earlier game counts at once (the pre-16-Nov state).
    """
    ts = np.asarray(ts, float)
    if rule == "old":
        return np.full(len(ts), -np.inf)
    dur = np.nan_to_num(np.asarray(duration_s, float), nan=0.0)
    if rule == "finished":
        return ts + dur + buffer_s
    if rule == "clockmax":
        cap = 2 * np.nan_to_num(np.asarray(base_s, float)) + np.nan_to_num(np.asarray(inc_s, float)) * np.nan_to_num(
            np.asarray(n_ply, float))
        return ts + np.maximum(dur, cap) + buffer_s
    raise ValueError(rule)


def form_features_finished(group, pos, ts, end, r, taus, max_lag=3000, quiet_lags=40, return_changed=False):
    """Finished-games-only form state. Rows sorted by group then time, as for form_features.

    Computed as the all-earlier-games state minus the terms of earlier games still running at this start
    (end_j > ts_i), looking back lag by lag until `quiet_lags` consecutive lags find nothing (or max_lag).
    scripts.finished_state checks this against a brute-force double loop."""
    F = form_features(group, pos, ts, r, taus)
    if np.all(np.isneginf(end)):
        return (F, np.zeros(len(ts), bool)) if return_changed else F
    inv_tau = (1.0 / np.asarray(taus, dtype=float)).astype(np.float32)
    n = len(ts)
    changed = np.zeros(n, bool)
    quiet = 0
    for lag in range(1, max_lag + 1):
        m = (group[lag:] == group[:-lag]) & (end[:-lag] > ts[lag:])
        if not m.any():
            quiet += 1
            if quiet >= quiet_lags:
                break
            continue
        quiet = 0
        ii = np.flatnonzero(m) + lag
        jj = ii - lag
        dt = (ts[ii] - ts[jj]).astype(np.float32)
        F[ii] -= r[jj].astype(np.float32)[:, None] * np.exp(-np.outer(dt, inv_tau))
        changed[ii] = True
    else:
        raise RuntimeError("form_features_finished: look-back limit reached; raise max_lag")
    return (F, changed) if return_changed else F


def rating_chain(group, elo, rating_change):
    """For each row k: does the NEXT game of the same player and pool show a pre-game rating equal to this game's
    pre-game rating plus this game's rating change (and is that change non-zero)? If so, game k had been rated, hence
    had finished, before the next game started. This uses no end-time estimate at all. Last game of a group: False."""
    ok = np.zeros(len(group), bool)
    e, c = np.asarray(elo, float), np.asarray(rating_change, float)
    same = group[1:] == group[:-1]
    with np.errstate(invalid="ignore"):
        ok[:-1] = same & (np.abs(e[:-1] + c[:-1] - e[1:]) < 0.5) & (np.abs(c[:-1]) > 0.5)
    return ok


def rating_confirmed_end(group, ts, elo, rating_change, fallback_end):
    """The "certain only" end-time rule. A game counts as finished from the next game on if the rating chain confirms
    it (rating_chain); otherwise it counts only after `fallback_end` (the clock-bound end plus a margin)."""
    ok = rating_chain(group, elo, rating_change)
    return np.where(ok, np.asarray(ts, float), np.asarray(fallback_end, float))  # end <= own start: counts at once
