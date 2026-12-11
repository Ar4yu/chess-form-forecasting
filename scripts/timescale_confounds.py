"""Batch 3: does the time-scale lead survive its confounds?

The lead: after a streak, the residual (score minus B2) moves in the direction of the streak when the next game starts
soon, and the effect is gone after about an hour. Here time is the IDLE time: this game's start minus the previous
game's estimated end (same player and pool), so a short previous game no longer makes the gap look short.
Contrast in every cell: mean residual after 2+ losses (or wins) minus after 0 losses (or wins).
Primary population: established players (replayed Glicko-2 RD < 110). EXPLORATORY: June-December 2017.

  (a) by pool; (b) by how the previous game ended; (c) rematches; (d) within player (player fixed effects);
  (e) selection into continuing: return hazard by streak, and IPW; (f) wins throughout; (g) Holm and the fork count.

Usage: .venv/bin/python -m scripts.timescale_confounds
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression

from src.bootstrap import _codes
from src.data import ROOT
from src.provenance import stamp
from src.timescale_tools import IDLE_BINS, IDLE_LABELS, by_bins, contrast, load_test_rows, wide

SEED = 0
FORKS = []  # every (analysis, cell) looked at in this batch, for the multiple-comparisons count


def log_forks(name, tab):
    FORKS.extend((name, i) for i in range(len(tab)))


def section(title, col_tabs, note=""):
    out = [f"### {title}", ""]
    if note:
        out += [note, ""]
    for label, w in col_tabs:
        out += [f"**{label}**", "", w.to_markdown(), ""]
    return out


# ---------- (d) within player: player fixed effects by demeaning, bootstrap by player ----------
def fe_streak_by_class(df, col, classes, n_boot=500):
    """resid ~ class dummies + class x (streak >= 2) + player fixed effects, on rows with 0 or 2+ of that streak.
    Returns per-class within-player post-streak gaps, their difference (first class minus last), and bootstrap SEs."""
    d = df[(df[col] == 0) | (df[col] >= 2)]
    d = d[d["cls"].isin(classes)]
    s = (d[col].values >= 2).astype(float)
    cls = d["cls"].values
    cols = [(cls == c).astype(float) for c in classes[1:]] + [(cls == c) * s for c in classes]
    X = np.column_stack(cols)
    y = d["resid"].values
    codes, uniq = _codes(d["player"].values)
    cnt = np.bincount(codes, minlength=len(uniq)).astype(float)
    # demean within player (the fixed effects)
    Xd = X - (np.stack([np.bincount(codes, X[:, j], len(uniq)) for j in range(X.shape[1])], 1) / cnt[:, None])[codes]
    yd = y - (np.bincount(codes, y, len(uniq)) / cnt)[codes]
    k = X.shape[1]
    XtX = np.zeros((len(uniq), k, k))
    for i in range(k):
        for j in range(i, k):
            XtX[:, i, j] = XtX[:, j, i] = np.bincount(codes, Xd[:, i] * Xd[:, j], len(uniq))
    Xty = np.stack([np.bincount(codes, Xd[:, j] * yd, len(uniq)) for j in range(k)], 1)
    beta = np.linalg.solve(XtX.sum(0), Xty.sum(0))
    rng = np.random.default_rng(SEED)
    draws = []
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq)).astype(float)
        draws.append(np.linalg.solve(np.tensordot(w, XtX, 1), w @ Xty))
    draws = np.array(draws)
    g = beta[len(classes) - 1:]
    gd = draws[:, len(classes) - 1:]
    res = {c: (g[i], gd[:, i].std(ddof=1), *np.percentile(gd[:, i], [2.5, 97.5])) for i, c in enumerate(classes)}
    diff = gd[:, 0] - gd[:, -1]
    res["first minus last"] = (g[0] - g[-1], diff.std(ddof=1), *np.percentile(diff, [2.5, 97.5]))
    return res, len(uniq), len(d)


def fe_table(res):
    return pd.DataFrame([{"class": c, "within-player gap": v[0], "lo": v[2], "hi": v[3], "se": v[1]}
                         for c, v in res.items()])


# ---------- (e) selection into continuing ----------
def finished_games():
    """One row per finished game (all months), with the streak after it and whether the same player started another
    game in the same pool within 2 / 10 / 60 minutes of its estimated end."""
    rows = pd.read_parquet(os.path.join(ROOT, "data", "rows_cohort.parquet"),
                           columns=["player", "game_id", "pool", "ts", "month", "score", "elo", "loss_streak",
                                    "win_streak", "n_prev_pool"])
    extra = pd.read_parquet(os.path.join(ROOT, "data", "rows_extra.parquet"),
                            columns=["player", "game_id", "duration_s", "idle_s"])
    rd = pd.read_parquet(os.path.join(ROOT, "data", "rows_glicko.parquet"), columns=["player", "game_id", "rd"])
    f = rows.merge(extra, on=["player", "game_id"]).merge(rd, on=["player", "game_id"])
    f = f.sort_values(["player", "pool", "ts", "game_id"]).reset_index(drop=True)
    same_next = (f["player"] == f["player"].shift(-1)) & (f["pool"] == f["pool"].shift(-1))
    f["next_idle"] = f["idle_s"].shift(-1).where(same_next)
    f["L_after"] = np.where(f["score"] == 0, np.minimum(f["loss_streak"] + 1, 6), 0)
    f["W_after"] = np.where(f["score"] == 1, np.minimum(f["win_streak"] + 1, 6), 0)
    f["signed_after"] = f["W_after"] - f["L_after"]
    for m in (2, 10, 60):
        f[f"back_{m}"] = (f["next_idle"] < 60 * m).astype(float)  # no next game counts as not back
    end = f["ts"] + pd.to_timedelta(f["duration_s"].fillna(0), unit="s")
    f["end_hour"] = end.dt.hour + end.dt.minute / 60
    f = f[end < pd.Timestamp("2017-12-31 23:00")]  # a return within 60 min must be observable
    return f


def ipw_features(df, signed, n_prev, hour, elo, dur):
    """State at the end of the previous game: streak (one-hot -6..6), pool, experience, hour of day, rating, length."""
    cols = [(signed == k).astype(float) for k in range(-6, 7) if k != 0]
    cols += [(df["pool"].values == p).astype(float) for p in ("Bullet", "Classical")]
    cols += [np.log1p(n_prev), np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24),
             (elo - 1500) / 400, np.log1p(np.nan_to_num(dur, nan=300.0)) - 5.7]
    return np.column_stack(cols)


def main():
    pred = load_test_rows()
    est = pred[pred["established"]].copy()
    L = ["# Time scale against its confounds (batch 3, EXPLORATORY: June–December 2017)", "",
         "Every cell: mean residual (score − B2) after 2+ losses minus after 0 losses (or 2+ wins minus 0 wins), with a "
         "95% player-bootstrap interval (500 resamples, seed 0). **Time = idle time**: this game's start minus the "
         "previous game's estimated end, same player and pool (`scripts/build_extra.py`). **Population: established "
         "players** (replayed Glicko-2 RD < 110) unless a table says otherwise.", ""]

    # main table, both populations, plus the old start-to-start definition with the corrected baseline
    tabs = []
    for label, df in (("established", est), ("all rows", pred)):
        for col, nm in (("loss_streak", "after 2+ losses"), ("win_streak", "after 2+ wins")):
            t = by_bins(df, col)
            log_forks(f"main {label} {nm}", t)
            t.insert(0, "population", label)
            t.insert(1, "after", nm)
            tabs.append(t)
    main_tab = pd.concat(tabs)
    main_tab.to_csv(os.path.join(ROOT, "draft", "timescale_v2_cells.csv"), index=False)
    L += ["## The lead, restated with idle time and the corrected baseline", ""]
    for label in ("established", "all rows"):
        sub = main_tab[main_tab["population"] == label]
        w = pd.concat([wide(sub[sub["after"] == a]).rename(index={"all": a}) for a in sub["after"].unique()])
        L += [f"**{label}**", "", w.to_markdown(), ""]

    # figure
    fig, ax = plt.subplots(figsize=(8, 4.4))
    x = np.arange(len(IDLE_LABELS))
    for (label, alpha, style), (col, nm, colour) in [((l, a, s), c) for l, a, s in (("established", 1.0, "o-"), ("all rows", 0.35, "s--"))
                                                       for c in (("loss_streak", "after 2+ losses", "tab:red"), ("win_streak", "after 2+ wins", "tab:green"))]:
        t = main_tab[(main_tab["population"] == label) & (main_tab["after"] == nm)]
        off = -0.07 if "loss" in col else 0.07
        ax.errorbar(x + off, t["diff"], yerr=[t["diff"] - t["lo"], t["hi"] - t["diff"]], fmt=style, color=colour,
                    alpha=alpha, capsize=3, label=f"{nm}, {label}")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(IDLE_LABELS, fontsize=8)
    ax.set_xlabel("Idle time: from the end of the previous game to the start of this one (same pool)")
    ax.set_ylabel("Residual after the streak minus after none of that kind")
    ax.set_title("Streak residual by idle time, June–December 2017 (exploratory; 95% player-bootstrap)", fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "draft", "timescale_v2.png"), dpi=150)
    plt.close(fig)

    # (a) pools
    L += ["## (a) By pool", ""]
    for col, nm in (("loss_streak", "after 2+ losses"), ("win_streak", "after 2+ wins")):
        t = by_bins(est[est["pool"].isin(["Bullet", "Blitz", "Classical"])], col, group="pool")
        log_forks(f"pool {nm}", t)
        L += [f"**{nm}**", "", wide(t, "pool").to_markdown(), ""]
    print("a", flush=True)

    # (b) previous game: how it ended, how long it was
    est["prev_end"] = est["prev_termination"].map({"Normal": "mate, resignation or draw", "Time forfeit": "flag (time forfeit)"})
    est["prev_len"] = pd.cut(est["prev_duration_s"], [-np.inf, 120, 300, np.inf], labels=["under 2 min", "2-5 min", "over 5 min"])
    est["prev_moves"] = pd.cut(est["prev_n_ply"], [-np.inf, 40, 80, np.inf], labels=["under 40 plies", "40-79 plies", "80+ plies"])
    L += ["## (b) By how the previous game ended and how long it was", "",
          "The dumps' Termination header only separates 'Normal' (checkmate, resignation, draw) from 'Time forfeit'; "
          "checkmate and resignation can't be told apart without the moves (kept for 5% of games). Abandoned games all "
          "have 0–1 plies and are not rows. Length is the clock-estimated duration.", ""]
    for grp in ("prev_end", "prev_len", "prev_moves"):
        for col, nm in (("loss_streak", "after 2+ losses"), ("win_streak", "after 2+ wins")):
            t = by_bins(est, col, group=grp)
            log_forks(f"{grp} {nm}", t)
            L += [f"**{nm}, by {grp.replace('_', ' ')}**", "", wide(t, grp).to_markdown(), ""]
    # start-to-start gap, for continuity with last night (corrected baseline)
    S2S = [0, 120, 600, 3600, 12 * 3600, 3 * 86400, np.inf]
    S2S_L = ["<2 min", "2-10 min", "10-60 min", "1-12 h", "12 h-3 d", ">3 d"]
    est["s2s_bin"] = pd.cut(est["gap_prev_s"], S2S, labels=S2S_L, right=False)
    L += ["**For comparison: last night's start-to-start gap, with the corrected baseline**", ""]
    for col, nm in (("loss_streak", "after 2+ losses"), ("win_streak", "after 2+ wins")):
        t = by_bins(est, col, bin_col="s2s_bin", labels=S2S_L)
        log_forks(f"s2s {nm}", t)
        t["cell"] = t.apply(lambda r: f"{r['diff']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]", axis=1)
        L += [f"- {nm}: " + "; ".join(f"{a} {c}" for a, c in zip(t["time"], t["cell"]))]
    L += [""]
    print("b", flush=True)

    # (c) rematches
    est["opponent_kind"] = np.where(est["rematch"], "same opponent as the previous game", "new opponent")
    L += ["## (c) Instant rematches", "", f"Rematches (same opponent as the previous game in the pool) are "
          f"{est['rematch'].mean():.1%} of established rows, and {est.loc[est['idle_bin'].isin(IDLE_LABELS[:2]), 'rematch'].mean():.1%} "
          "of games started within 2 minutes.", ""]
    for col, nm in (("loss_streak", "after 2+ losses"), ("win_streak", "after 2+ wins")):
        t = by_bins(est, col, group="opponent_kind")
        log_forks(f"rematch {nm}", t)
        L += [f"**{nm}**", "", wide(t, "opponent_kind").to_markdown(), ""]
    print("c", flush=True)

    # (d) within player
    est["cls"] = pd.cut(est["idle_s"], [-np.inf, 600, 3600, np.inf], labels=["quick (<10 min)", "medium (10-60 min)", "slow (>1 h)"]).astype(str)
    classes = ["quick (<10 min)", "medium (10-60 min)", "slow (>1 h)"]
    L += ["## (d) Within player (player fixed effects)", "",
          "Regression of the residual on idle-time class, class × (streak of 2+), and a separate intercept for every "
          "player (fitted by subtracting each player's own mean). So each coefficient compares a player's games after a "
          "streak with *the same player's* games after no streak of that kind, in the same idle class. Rows: 0 or 2+ of "
          "that streak. Intervals: 500 player-bootstrap refits, seed 0.", ""]
    fe = {}
    for col, nm in (("loss_streak", "after 2+ losses"), ("win_streak", "after 2+ wins")):
        res, n_pl, n_rows = fe_streak_by_class(est, col, classes)
        fe[col] = res
        tab = fe_table(res)
        log_forks(f"fe {nm}", tab)
        L += [f"**{nm}** ({n_rows:,} rows, {n_pl:,} players)", "", tab.to_markdown(index=False, floatfmt="+.4f"), ""]
    # also without rematches
    res_nr, _, n_nr = fe_streak_by_class(est[~est["rematch"]], "loss_streak", classes)
    log_forks("fe losses no rematch", fe_table(res_nr))
    L += [f"**after 2+ losses, rematches dropped** ({n_nr:,} rows)", "", fe_table(res_nr).to_markdown(index=False, floatfmt="+.4f"), ""]
    print("d", flush=True)

    # (e) selection into continuing
    f = finished_games()
    fe_ = f[f["rd"] < 110]
    test_f = fe_[fe_["month"] >= "2017-06"]
    haz = test_f.groupby("signed_after")[["back_2", "back_10", "back_60"]].mean()
    haz["games"] = test_f.groupby("signed_after").size()
    L += ["## (e) Selection into continuing", "",
          "Who plays again soon after losing is a choice, and a fast re-queue after losses is itself a candidate tilt "
          "behaviour. For every finished game of an established player (June–December), the chance that the same player "
          "starts another game in the same pool within 2 / 10 / 60 minutes of its end, by the streak *after* that game "
          "(negative = losses). A player who never returns counts as not back.", "",
          haz.rename(columns={"back_2": "within 2 min", "back_10": "within 10 min", "back_60": "within 60 min"}).to_markdown(floatfmt=".3f"), ""]
    fig, ax = plt.subplots(figsize=(7, 4))
    for m, colour in ((2, "tab:blue"), (10, "tab:purple"), (60, "tab:gray")):
        ax.plot(haz.index, haz[f"back_{m}"], "o-", color=colour, label=f"plays again within {m} min")
    ax.axvline(0, color="k", lw=0.6)
    ax.set_xticks(range(-6, 7))
    ax.set_xticklabels(["6+ L"] + [f"{k} L" for k in range(5, 0, -1)] + ["draw"] + [f"{k} W" for k in range(1, 6)] + ["6+ W"], fontsize=7)
    ax.set_xlabel("Streak after the game just finished")
    ax.set_ylabel("Share who start another game in the pool")
    ax.set_title("Stop or continue? Return within 2 / 10 / 60 minutes by streak (established, Jun–Dec 2017)", fontsize=9)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "draft", "return_hazard.png"), dpi=150)
    plt.close(fig)

    # IPW: P(back within 10 min | state at the end of the previous game), fitted on April-May only
    train = fe_[fe_["month"] < "2017-06"]
    Xtr = ipw_features(train, train["signed_after"].values, train["n_prev_pool"].values + 1, train["end_hour"].values,
                       train["elo"].values, train["duration_s"].values)
    ipw = LogisticRegression(C=1.0, max_iter=1000).fit(Xtr, train["back_10"].values)
    q = est[est["prev_duration_s"].notna()].copy()
    prev_end_hour = ((q["ts"] - pd.to_timedelta(q["idle_s"], unit="s")).dt.hour
                     + (q["ts"] - pd.to_timedelta(q["idle_s"], unit="s")).dt.minute / 60).values
    Xq = ipw_features(q, q["signed_streak"].values, q["n_prev_pool"].values, prev_end_hour, q["elo"].values,
                      q["prev_duration_s"].values)
    q["p_quick"] = ipw.predict_proba(Xq)[:, 1]
    q["w_ipw"] = 1 / q["p_quick"].clip(0.02, 1)
    quick = q[q["idle_s"] < 600]
    L += ["**IPW.** A logistic model for P(plays again within 10 min | state at the end of the previous game: streak, "
          "pool, experience, hour of day, rating, game length), fitted on **April–May only** (training months). Each "
          "quick return (idle under 10 min) in June–December is weighted by 1/P (P clipped at 0.02). This makes the "
          "quick returners in each streak state stand in for everyone in that state, *assuming selection depends only "
          "on these observed variables*.", "",
          f"- IPW model check on June–December finished games: mean predicted {ipw.predict_proba(ipw_features(test_f, test_f['signed_after'].values, test_f['n_prev_pool'].values + 1, test_f['end_hour'].values, test_f['elo'].values, test_f['duration_s'].values))[:, 1].mean():.3f}, actual {test_f['back_10'].mean():.3f}.", ""]
    ipw_rows = []
    for col, nm in (("loss_streak", "after 2+ losses"), ("win_streak", "after 2+ wins")):
        raw = contrast(quick, col)
        wtd = contrast(quick, col, weights="w_ipw")
        ipw_rows += [{"quick returns (<10 min)": nm, "version": "raw", **raw}, {"quick returns (<10 min)": nm, "version": "IPW", **wtd}]
    ipw_tab = pd.DataFrame(ipw_rows)
    log_forks("ipw", ipw_tab)
    L += [ipw_tab.to_markdown(index=False, floatfmt="+.4f"), ""]
    print("e", flush=True)

    # (g) Holm on the main comparisons
    fams = [("H1: within-player post-loss gap, quick returns (<10 min)", *fe["loss_streak"]["quick (<10 min)"][:2]),
            ("H2: within-player post-loss gap, quick minus slow (>1 h)", *fe["loss_streak"]["first minus last"][:2]),
            ("H3: within-player post-win gap, quick minus slow (>1 h)", *fe["win_streak"]["first minus last"][:2])]
    h = pd.DataFrame(fams, columns=["comparison", "estimate", "se"])
    h["z"] = h["estimate"] / h["se"]
    h["p (two-sided)"] = 2 * norm.sf(h["z"].abs())
    order = np.argsort(h["p (two-sided)"].values)
    m = len(h)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * h["p (two-sided)"].values[i])
        adj[i] = min(1.0, running)
    h["Holm-adjusted p"] = adj
    L += ["## (g) Multiple comparisons", "",
          f"**Forks.** This batch computed {len(FORKS)} cells (every bin of every split and population above). Last "
          "night's time-scale and move-quality tables add about 50 more, and the key figure 28. None of these is "
          "confirmatory. The three comparisons below are the ones the paper would lean on; Holm adjusts them as a "
          "family (z from the bootstrap SE, normal approximation).", "",
          h.to_markdown(index=False, floatfmt=".4g"), "", stamp(SEED)]

    out = "\n".join(L)
    with open(os.path.join(ROOT, "draft", "timescale_confounds.md"), "w") as fo:
        fo.write(out + "\n")
    print(out)


if __name__ == "__main__":
    main()
