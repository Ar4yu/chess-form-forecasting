"""Conservative end-time sensitivity for the finished-games-only state (Prof. Preciado's 12 Nov feedback, priority 1).
EXPLORATORY, June-December 2017.

A game's end time is an ESTIMATE (start + clock time both sides used). The primary state lets a game's surprise enter
the player's state only once that estimated end has passed. Here the end time is made progressively more conservative
and the whole slow-versus-fast comparison is repeated under each rule:

  old          every earlier game counts at once (the state used before 16 Nov; kept as a sensitivity row)
  +0           estimated end (PRIMARY)
  +2/+5/+10    estimated end plus a buffer of 2, 5 or 10 minutes
  clock-bound  end = start + the most both clocks could have run (2 x base + increment x plies), never earlier than
               the estimate, plus 60 s for the unclocked first moves. A game cannot outlast its clocks.
  rating-confirmed  "certain only", using no end-time estimate where it can be avoided: a game counts from the next
               game on if that next game's pre-game rating already includes this game's rating change (then it had
               certainly finished); otherwise only after the clock-bound end + 60 s.

No game is dropped and every test game is scored under every rule. A buffer does two things at once: it removes any
chance of using an unfinished game, and it also throws away results the player really did know. So the buffered rows
are a floor for the fast state, not an estimate of it.

For each rule:
  (A) tau frozen at 30 min and 2 days (PREREG): B2, slow-only and two-state fits on the rolling origins (fit on all
      months before the test month), scored on all test rows. F2 - B2, fast-vs-slow (the H1 quantity), fast weights.
  (B) the fast tau re-chosen under the rule: per origin, fit on the training months, choose the fast tau (8 values,
      1 min to 2 h; slow fixed at 2 days) on the validation month, refit on train + validation, score the test month.
      Also the pooled-validation choice with a player bootstrap of the pick.
95% intervals: player bootstrap, 500 resamples, seed 0.

Usage: .venv/bin/python -m scripts.endtime_sensitivity
"""
import json
import os

import numpy as np
import pandas as pd

from src.bootstrap import _codes, player_bootstrap
from src.data import ROOT, STUDY_MONTHS
from src.form import (TAU_GRID_S, end_times, fit_logit, form_features_finished, logloss, predict_logit, rating_chain,
                      rating_confirmed_end, tau_label)
from src.provenance import stamp

SEED = 0
POOLS = ["Blitz", "Bullet", "Classical"]
FAST = [t for t in TAU_GRID_S if t <= 2 * 3600]
RULES = [("old state (every earlier game counts at once)", "old", 0.0),
         ("**finished, estimated end + 0 (primary)**", "finished", 0.0),
         ("estimated end + 2 min", "finished", 120.0),
         ("estimated end + 5 min", "finished", 300.0),
         ("estimated end + 10 min", "finished", 600.0),
         ("clock-bound end + 1 min", "clockmax", 60.0),
         ("rating-confirmed, else clock-bound + 1 min (\"certain only\")", "rating", 60.0)]


def main():
    frozen = json.load(open(os.path.join(ROOT, "results", "prereg_frozen.json")))
    tf, tsl = frozen["tau_fast_s"], frozen["tau_slow_s"]
    taus = FAST + [tsl]
    j_frozen = FAST.index(tf)
    rows = pd.read_parquet(os.path.join(ROOT, "data", "rows_cohort.parquet"),
                           columns=["player", "game_id", "ts", "month", "pool", "is_white", "score", "diff", "elo",
                                    "rating_change"])
    ex = pd.read_parquet(os.path.join(ROOT, "data", "rows_extra.parquet"),
                         columns=["player", "game_id", "duration_s", "base_s", "inc_s", "n_ply"])
    rows = rows.merge(ex, on=["player", "game_id"], how="left", validate="one_to_one")
    rows = rows[rows["pool"].isin(POOLS)].sort_values(["player", "pool", "ts", "game_id"]).reset_index(drop=True)
    y = rows["score"].values.astype(float)
    pool, month, players = rows["pool"].values, rows["month"].values, rows["player"].values
    X2 = np.column_stack([rows["diff"].values / 400.0, rows["is_white"].values.astype(float)])
    r = np.zeros(len(rows))
    for pl in POOLS:
        sel = pool == pl
        r[sel] = y[sel] - predict_logit(np.array(frozen["april_b2"][pl]), X2[sel])
    grp = pd.factorize(rows["player"] + "|" + rows["pool"])[0]
    pos = rows.groupby(grp).cumcount().values
    ts = rows["ts"].values.astype("datetime64[s]").astype(np.int64).astype(float)
    origins = STUDY_MONTHS[2:]
    is_test = np.isin(month, origins)
    pl_test = players[is_test]
    valid_all = np.isin(month, STUDY_MONTHS[1:-1])
    vcodes, vuniq = _codes(players[valid_all])
    vcode_row = np.full(len(rows), -1)
    vcode_row[valid_all] = vcodes
    vcnt = np.bincount(vcodes, minlength=len(vuniq)).astype(float)

    def fit_pred(X, fit, pred):
        p, w = np.full(len(rows), np.nan), {}
        for pl in POOLS:
            f, q = fit & (pool == pl), pred & (pool == pl)
            b = fit_logit(X[f], y[f])
            p[q] = predict_logit(b, X[q])
            w[pl] = b
        return p, w

    # B2 never depends on the rule
    p_b2 = np.full(len(rows), np.nan)
    for t_i, test_m in enumerate(origins):
        fit, test = np.isin(month, STUDY_MONTHS[:t_i + 2]), month == test_m
        p_b2[test] = fit_pred(X2, fit, test)[0][test]
    ll_b2 = logloss(y[is_test], p_b2[is_test])

    # the rating-chain check of the end-time estimates
    ok = rating_chain(grp, rows["elo"].values, rows["rating_change"].values)
    same = np.r_[grp[1:] == grp[:-1], False]
    est_end = ts + np.nan_to_num(rows["duration_s"].values)
    ov = np.r_[est_end[:-1] > ts[1:], False] & same
    ch = rows["rating_change"].values
    not_applied = same & np.r_[np.abs(rows["elo"].values[1:] - rows["elo"].values[:-1]) < 0.5, False] & (np.abs(ch) > 0.5)
    n_pairs, chain_ok_share = int(same.sum()), ok[same].mean()
    n_ov, ov_ok = int(ov.sum()), ok[ov].mean()
    n_na, n_na_ov = int(not_applied.sum()), int((not_applied & ov).sum())
    chain_tab = pd.crosstab(pd.Series(np.where(ok[same], "rating confirms the game had finished", "not confirmed"),
                                      name="rating chain"),
                            pd.Series(np.where(ov[same], "clock estimate: still running", "clock estimate: finished"),
                                      name=""), margins=True)
    chain_tab = chain_tab.map("{:,}".format)

    out_rows, wt_rows, month_rows, pick_rows = [], [], [], []
    keep = {}
    for label, rule, buf in RULES:
        if rule == "rating":
            fb = end_times(ts, rows["duration_s"].values, rows["base_s"].values, rows["inc_s"].values,
                           rows["n_ply"].values, rule="clockmax", buffer_s=buf)
            end = rating_confirmed_end(grp, ts, rows["elo"].values, rows["rating_change"].values, fb)
        else:
            end = end_times(ts, rows["duration_s"].values, rows["base_s"].values, rows["inc_s"].values,
                            rows["n_ply"].values, rule=rule, buffer_s=buf)
        F, changed = form_features_finished(grp, pos, ts, end, r, taus, return_changed=True)
        F = F.astype(np.float64)
        slow = F[:, -1]
        p_slow, p_two, p_sel = (np.full(len(rows), np.nan) for _ in range(3))
        wts, picks = [], []
        vsums = np.zeros((len(vuniq), len(FAST)))
        for t_i, test_m in enumerate(origins):
            train = np.isin(month, STUDY_MONTHS[:t_i + 1])
            valid, test = month == STUDY_MONTHS[t_i + 1], month == test_m
            fit = train | valid
            # (A) frozen taus
            p_slow[test] = fit_pred(np.column_stack([X2, slow]), fit, test)[0][test]
            p, w = fit_pred(np.column_stack([X2, F[:, j_frozen], slow]), fit, test)
            p_two[test] = p[test]
            wts.append({pl: (w[pl][3], w[pl][4]) for pl in POOLS})
            # (B) fast tau chosen on the validation month, slow fixed
            curve = []
            for j in range(len(FAST)):
                pv = fit_pred(np.column_stack([X2, F[:, j], slow]), train, valid)[0]
                llv = logloss(y[valid], pv[valid])
                curve.append(llv.mean())
                vsums[:, j] += np.bincount(vcode_row[valid], llv, len(vuniq))
            j_star = int(np.argmin(curve))
            picks.append(FAST[j_star])
            p_sel[test] = fit_pred(np.column_stack([X2, F[:, j_star], slow]), fit, test)[0][test]
        l_slow, l_two, l_sel = (logloss(y[is_test], p[is_test]) for p in (p_slow, p_two, p_sel))
        cols = np.column_stack([l_two - ll_b2, l_two - l_slow, l_sel - ll_b2, l_slow - ll_b2])
        keep[label] = cols
        pt, lo, hi = player_bootstrap(pl_test, cols, seed=SEED)
        f = lambda i: f"{pt[i] * 1e4:+.2f} [{lo[i] * 1e4:+.2f}, {hi[i] * 1e4:+.2f}]"
        # pooled-validation choice of the fast tau, with a player bootstrap of the pick
        pooled = vsums.sum(0) / vcnt.sum()
        rng = np.random.default_rng(SEED)
        bp = []
        for _ in range(500):
            w_ = np.bincount(rng.integers(0, len(vuniq), len(vuniq)), minlength=len(vuniq))
            bp.append(int(np.argmin((w_ @ vsums) / (w_ @ vcnt))))
        bp = np.array(FAST)[np.array(bp)]
        j_pool = int(np.argmin(pooled))
        wm = {pl: np.mean([w[pl][0] for w in wts]) for pl in POOLS}
        ws = {pl: np.mean([w[pl][1] for w in wts]) for pl in POOLS}
        tm = month[is_test]
        neg_months = sum((cols[tm == o, 1].mean() < 0) for o in origins)
        out_rows.append({"end-time rule": label, "rows whose state differs from the old state": f"{changed.mean():.1%}",
                         "F2 − B2 (τ frozen)": f(0), "fast vs slow (τ frozen; H1 quantity)": f(1),
                         "months with fast vs slow < 0": f"{neg_months} of 7",
                         "F2 − B2 (fast τ re-chosen per origin)": f(2),
                         "fast τ chosen on pooled validation": f"{tau_label(FAST[j_pool])} (half-life {tau_label(FAST[j_pool] * np.log(2))})",
                         "bootstrap range of that choice (95%)": f"{tau_label(np.percentile(bp, 2.5))} to {tau_label(np.percentile(bp, 97.5))}"})
        wt_rows.append({"end-time rule": label, **{f"fast weight, {pl}": f"{wm[pl]:+.4f}" for pl in POOLS},
                        **{f"slow weight, {pl}": f"{ws[pl]:+.4f}" for pl in POOLS}})
        pick_rows.append({"end-time rule": label, "fast τ picked per origin (Jun … Dec)": ", ".join(tau_label(t) for t in picks),
                          "pooled validation log-loss by fast τ (×10⁻⁴, minus the best)":
                              ", ".join(f"{tau_label(t)}: {(v - pooled.min()) * 1e4:.2f}" for t, v in zip(FAST, pooled))})
        for o in origins:
            m = tm == o
            p_, lo_, hi_ = player_bootstrap(pl_test[m], cols[m][:, :2], seed=SEED)
            month_rows.append({"end-time rule": label, "test month": o,
                               "F2 − B2": f"{p_[0] * 1e4:+.2f} [{lo_[0] * 1e4:+.2f}, {hi_[0] * 1e4:+.2f}]",
                               "fast vs slow": f"{p_[1] * 1e4:+.2f} [{lo_[1] * 1e4:+.2f}, {hi_[1] * 1e4:+.2f}]"})
        print(out_rows[-1], flush=True)

    # paired differences against the primary rule (same games, same bootstrap draws)
    prim = keep[RULES[1][0]]
    paired = []
    for label, _, _ in RULES:
        if label == RULES[1][0]:
            continue
        pt, lo, hi = player_bootstrap(pl_test, keep[label][:, :2] - prim[:, :2], seed=SEED)
        paired.append({"end-time rule": label,
                       "F2 − B2, this rule minus primary": f"{pt[0] * 1e4:+.2f} [{lo[0] * 1e4:+.2f}, {hi[0] * 1e4:+.2f}]",
                       "fast vs slow, this rule minus primary": f"{pt[1] * 1e4:+.2f} [{lo[1] * 1e4:+.2f}, {hi[1] * 1e4:+.2f}]"})
    dur = rows["duration_s"].values
    cap = 2 * rows["base_s"].values + rows["inc_s"].values * rows["n_ply"].values
    L = ["# End-time sensitivity of the finished-games-only state (EXPLORATORY: June–December 2017)", "",
         "A game's surprise enters the player's state only once the game has ended. The end time is an estimate "
         "(start + clock time both sides used), so each row below makes it more conservative. **No game is dropped and "
         "every one of the " f"{is_test.sum():,} test games is scored under every rule;** time forfeits and resignations "
         "are ordinary results. Log-loss on the expected score (draw = ½), differences ×10⁻⁴ nats per game, negative = "
         "the first model is better, 95% player-bootstrap intervals (500 resamples, seed 0). τ frozen = 30 min and 2 days.", "",
         f"Clock-bound end: start + max(estimated duration, 2 × base + increment × plies) + 60 s. The clock bound is "
         f"longer than the estimated duration in {(cap > dur).mean():.1%} of games (median extra "
         f"{np.median((cap - dur)[cap > dur]):.0f} s); in {(cap < dur).mean():.2%} the estimate is longer (clock "
         "annotations with added time), and the longer of the two is used.", "",
         "## How good are the estimated end times? A check that uses no estimate", "",
         "The rating shown at the start of a player's next game either already includes this game's rating change or "
         "it does not. If it does, this game had finished before the next one started, whatever the clocks say.", "",
         chain_tab.to_markdown(), "",
         f"- Consecutive pairs (same player and pool): {n_pairs:,}. The next game's rating already includes this game's "
         f"change in **{chain_ok_share:.2%}** of them.",
         f"- The clock estimate says the earlier game was still running in {n_ov:,} pairs. In **{ov_ok:.0%}** of those the "
         "rating says it had in fact finished: the estimate assumes a player who lost on time used the whole clock, so it "
         "runs late, which is the safe direction.",
         f"- Pairs where the next rating is unchanged although this game changed the rating (the earlier game really "
         f"was unrated at the next start): {n_na:,} ({n_na / n_pairs:.2%}). The clock estimate catches {n_na_ov:,} of them. "
         f"The other {n_na - n_na_ov:,} ({(n_na - n_na_ov) / n_pairs:.3%} of pairs) are where the primary rule may use a "
         "game slightly early; the rating-confirmed rule below removes them.", "",
         "## Main table", "", pd.DataFrame(out_rows).to_markdown(index=False), "",
         "## Fitted weights at τ frozen (mean over the 7 origins)", "", pd.DataFrame(wt_rows).to_markdown(index=False), "",
         "## The fast time scale under each rule", "", pd.DataFrame(pick_rows).to_markdown(index=False), "",
         "## Paired differences against the primary rule (same games)", "", pd.DataFrame(paired).to_markdown(index=False), "",
         "## By test month (τ frozen)", "", pd.DataFrame(month_rows).to_markdown(index=False), "",
         stamp(SEED)]
    out = "\n".join(L)
    with open(os.path.join(ROOT, "results", "endtime_sensitivity.md"), "w") as fh:
        fh.write(out + "\n")
    pd.DataFrame(out_rows).to_csv(os.path.join(ROOT, "results", "endtime_sensitivity_table.csv"), index=False)
    print(out)


if __name__ == "__main__":
    main()
