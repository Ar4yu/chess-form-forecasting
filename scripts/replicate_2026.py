"""Batch 7: replicate in a full, never-examined recent month (September 2026), and grow the BOT sample.

Design (all chronological inside the month):
  - Histories (streaks, form, idle time) start on 1 September; 1-10 September is warm-up and the B2 training period.
  - Test period: 11-30 September. B2 and the form model are fitted on 1-10 September only (per pool), then scored.
  - Pools: Bullet, Blitz, Rapid, Classical (2026 has a Rapid pool; 2017's "Classical" was mostly 10-15 minute games,
    so Rapid is the closest analogue; Classical is reported but thin).
  - Humans = cohort hash players; bots = every BOT-titled account (all of their games are kept by the filter).
Questions:
  (1) Key figure in 2026 for humans and bots, with the corrected baseline and for established humans
      (>= 20 earlier games in the pool, a within-month stand-in for Lichess's provisional rule).
  (2) Was October's bigger 2026 human effect (-0.032 after 6+ losses) real or a small-window artefact? Rerun the
      October-window recipe (first ~2.5 days, B2 on its first quarter, streaks only inside the window) on 1-3
      September and compare with the full-month estimate.
  (3) Bots: is the bot streak pattern there in bot-vs-bot games (no human opponent)? Does bot accuracy (dump evals)
      move after bot streaks?
  (4) The time-scale result in 2026: idle-time table, and the two-kernel form model with taus frozen from 2017.
EXPLORATORY (it is a replication, but its design was fixed tonight after seeing 2017, not pre-registered).

Usage: .venv/bin/python -m scripts.replicate_2026
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.build_extra import game_extras
from scripts.move_quality import own_baseline
from src.accuracy import from_pawn_evals, game_accuracy_cp
from src.bootstrap import player_bootstrap, player_bootstrap_diff
from src.data import GAME_COLS, ROOT, STREAK_CAP, player_rows
from src.form import fit_logit, form_features, logloss, predict_logit
from src.provenance import stamp
from src.timescale_tools import IDLE_BINS, IDLE_LABELS, by_bins, wide

SEED = 0
MONTH = "2026-09"
POOLS = ["Bullet", "Blitz", "Rapid", "Classical"]
TRAIN_END = pd.Timestamp("2026-09-11")
TAU_FAST, TAU_SLOW = 1800.0, 172800.0


def load(kind):
    g = pd.read_parquet(os.path.join(ROOT, "data", "months", f"month={MONTH}", f"{kind}.parquet"),
                        columns=GAME_COLS + (["clk", "eval"] if kind == "bots" else ["clk"]))
    g["month"] = MONTH
    return g


def with_extras(rows, games):
    ex = game_extras(games).drop_duplicates("game_id").set_index("game_id")
    r = rows.sort_values(["player", "pool", "ts", "game_id"]).reset_index(drop=True)
    r["duration_s"] = ex.loc[r["game_id"].values, "duration_s"].values
    end = r["ts"] + pd.to_timedelta(r["duration_s"].fillna(0), unit="s")
    same = (r["player"] == r["player"].shift()) & (r["pool"] == r["pool"].shift())
    r["idle_s"] = (r["ts"] - end.shift()).dt.total_seconds().where(same)
    r["idle_bin"] = pd.cut(r["idle_s"], IDLE_BINS, labels=IDLE_LABELS, right=False)
    return r


def fit_b2_and_form(r):
    """Per pool: B2 and the two-kernel form model fitted on 1-10 September, predictions for every row.
    Form residuals use a B2 fitted on the same training days (frozen before the test period)."""
    r = r.sort_values(["player", "pool", "ts", "game_id"]).reset_index(drop=True)
    X2 = np.column_stack([r["diff"].values / 400.0, r["is_white"].values])
    y = r["score"].values
    train = (r["ts"] < TRAIN_END).values
    res = np.zeros(len(r))
    pB2 = np.full(len(r), np.nan)
    for pool in POOLS:
        sel = (r["pool"] == pool).values
        if (sel & train).sum() < 1000:
            continue
        b = fit_logit(X2[sel & train], y[sel & train])
        pB2[sel] = predict_logit(b, X2[sel])
        res[sel] = y[sel] - pB2[sel]
    grp = pd.factorize(r["player"] + "|" + r["pool"])[0]
    pos = r.groupby(grp).cumcount().values
    ts = r["ts"].values.astype("datetime64[s]").astype(np.int64).astype(float)
    F = form_features(grp, pos, ts, res, [TAU_FAST, TAU_SLOW])
    pF = np.full(len(r), np.nan)
    w = {}
    for pool in POOLS:
        sel = (r["pool"] == pool).values
        if (sel & train).sum() < 1000:
            continue
        Xf = np.column_stack([X2, F])
        b = fit_logit(Xf[sel & train], y[sel & train])
        pF[sel] = predict_logit(b, Xf[sel])
        w[pool] = b[-2:]
    r["p_B2"], r["p_form"], r["resid"] = pB2, pF, y - pB2
    return r, w


def curve(df, col):
    out = []
    for k in range(STREAK_CAP + 1):
        sel = df[col].values == k
        if sel.sum() < 50:
            out.append((k, np.nan, np.nan, np.nan, int(sel.sum())))
            continue
        pt, lo, hi = player_bootstrap(df["player"].values[sel], df["resid"].values[sel], seed=SEED)
        out.append((k, pt[0], lo[0], hi[0], int(sel.sum())))
    return pd.DataFrame(out, columns=["k", "mean", "lo", "hi", "n"])


def fmt(c, k):
    r = c.set_index("k").loc[k]
    return "–" if np.isnan(r["mean"]) else f"{r['mean']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}] (n={int(r['n']):,})"


def contrast2(df, col):
    d, lo, hi, _ = player_bootstrap_diff(df["player"].values, df["resid"].values, df[col].values >= 2, df[col].values == 0, seed=SEED)
    return f"{d:+.4f} [{lo:+.4f}, {hi:+.4f}]"


def october_recipe(rows):
    """The October-window recipe on 1-3 September: streaks only inside the window, B2 on its first quarter."""
    w = rows[rows["ts"] < pd.Timestamp("2026-09-03 12:00")].drop(columns=["loss_streak", "win_streak"])
    from src.data import add_history
    w = add_history(w.drop(columns=["signed_streak", "last5_resid", "n_prev_pool", "gap_prev_s"], errors="ignore"))
    cut = w["ts"].quantile(0.25)
    X2 = np.column_stack([w["diff"].values / 400.0, w["is_white"].values])
    w["resid"] = np.nan
    for pool in POOLS:
        sel = (w["pool"] == pool).values
        tr = sel & (w["ts"] <= cut).values
        if tr.sum() < 500:
            continue
        b = fit_logit(X2[tr], w["score"].values[tr])
        w.loc[sel, "resid"] = w["score"].values[sel] - predict_logit(b, X2[sel])
    return w[(w["ts"] > cut) & w["resid"].notna()]


def main():
    hg = load("games")
    bg = load("bots")
    humans = player_rows(hg.drop(columns=["clk"]))
    bots = player_rows(bg.drop(columns=["clk", "eval"]), who="bot")
    humans = with_extras(humans[humans["pool"].isin(POOLS)], hg)
    bots = with_extras(bots[bots["pool"].isin(POOLS)], bg)
    humans, w_h = fit_b2_and_form(humans)
    bots, _ = fit_b2_and_form(bots)
    print("built", len(humans), len(bots), flush=True)
    th = humans[(humans["ts"] >= TRAIN_END) & humans["p_B2"].notna()]
    tb = bots[(bots["ts"] >= TRAIN_END) & bots["p_B2"].notna()]
    th_est = th[th["n_prev_pool"] >= 20]
    bb = tb[tb["opp_is_bot"]]
    bh = tb[~tb["opp_is_bot"]]

    L = ["# Replication in September 2026 (batch 7, EXPLORATORY)", "",
         f"Full September 2026 dump (never examined before), same filter: cohort hash players and every BOT account. "
         f"1–10 September = warm-up and training; 11–30 September = test. Humans: {th['player'].nunique():,} players, "
         f"{len(th):,} test rows. Bots: {tb['player'].nunique():,} accounts, {len(tb):,} test rows "
         f"({len(bb):,} bot-vs-bot, {len(bh):,} against humans). Pool rows (humans, test): "
         + ", ".join(f"{p} {n:,}" for p, n in th["pool"].value_counts().items()) + ".", ""]

    curves = {}
    for name, df in (("humans, all", th), ("humans, 20+ earlier games", th_est), ("bots, all games", tb),
                     ("bots, bot-vs-bot only", bb), ("bots, against humans", bh)):
        curves[name] = {col: curve(df, col) for col in ("loss_streak", "win_streak")}
    tab = pd.DataFrame([{"group": n, "after 6+ losses": fmt(c["loss_streak"], 6), "after 6+ wins": fmt(c["win_streak"], 6),
                         "2+ losses − 0": contrast2(df, "loss_streak"), "2+ wins − 0": contrast2(df, "win_streak")}
                        for (n, c), df in zip(curves.items(), (th, th_est, tb, bb, bh))])
    L += ["## (1) Key figure numbers, test period 11–30 September 2026", "",
          "Residual = score − B2 (B2 per pool, fitted on 1–10 September). 95% player-bootstrap intervals.", "",
          tab.to_markdown(index=False), "",
          "For comparison, 2017 test months: after 6+ losses −0.0097, after 6+ wins +0.0117; established players "
          "−0.0070 / +0.0102; 2+ losses − 0: −0.0070; 2+ wins − 0: +0.0086 (`results/audit.md`).", ""]

    oc = october_recipe(humans)
    ob = october_recipe(bots)
    L += ["## (2) Was October 2026's bigger human effect a small-window artefact?", "",
          "The October placebo window was the first ~2.5 days of a month, with streaks counted only inside the window and "
          "B2 fitted on its first quarter. The same recipe on 1–3 September 2026:", "",
          f"- humans: after 6+ losses {fmt(curve(oc, 'loss_streak'), 6)}; after 6+ wins {fmt(curve(oc, 'win_streak'), 6)}",
          f"- bots: after 6+ losses {fmt(curve(ob, 'loss_streak'), 6)}; after 6+ wins {fmt(curve(ob, 'win_streak'), 6)}",
          "- full-month design (table above): humans " + tab.loc[0, "after 6+ losses"] + " after 6+ losses.", ""]

    # (3) bot accuracy after streaks, from the dump's own evals
    ev = bg[["game_id", "eval"]].dropna(subset=["eval"])
    acc = []
    for gid, e in zip(ev["game_id"], ev["eval"]):
        a = game_accuracy_cp(from_pawn_evals(list(e)))
        if a:
            acc.append((gid, *a))
    acc = pd.DataFrame(acc, columns=["game_id", "acc_white", "acc_black"])
    ba = bots.merge(acc, on="game_id")
    ba["accuracy"] = np.where(ba["is_white"] == 1, ba["acc_white"], ba["acc_black"])
    ba = ba.sort_values(["player", "pool", "ts"]).reset_index(drop=True)
    base = np.full(len(ba), np.nan)
    for _, idx in ba.groupby(["player", "pool"]).indices.items():
        base[idx] = own_baseline(ba["n_prev_pool"].values[idx], ba["accuracy"].values[idx])
    ba["acc_rel"] = ba["accuracy"] - base
    ba = ba[ba["acc_rel"].notna()]
    rows3 = []
    for col, nm in (("loss_streak", "losses"), ("win_streak", "wins")):
        for k in (0, 1, 2, 3, 6):
            sel = (ba[col].values == k) if k < 3 else (ba[col].values >= k)
            if sel.sum() < 30:
                continue
            pt, lo, hi = player_bootstrap(ba["player"].values[sel], ba["acc_rel"].values[sel], seed=SEED)
            rows3.append({"after": nm, "streak": f"{k}" if k < 3 else f"{k}+", "accuracy − own baseline": f"{pt[0]:+.2f} [{lo[0]:+.2f}, {hi[0]:+.2f}]", "games": int(sel.sum())})
    L += ["## (3) Bots", "",
          f"- Bot games with evaluations in the dump: {len(acc):,} (last night: 1,558).",
          "- Bot accuracy relative to the bot's own earlier level (games 7+ back, same pool), all of September:", "",
          pd.DataFrame(rows3).to_markdown(index=False), "",
          "If a bot's *play* does not change after its streaks while its *results* do, the bot residual comes from its "
          "rating or its opponents, not from how it plays. The bot-vs-bot row of table (1) removes human opponents.", ""]

    # (3b) does the bots' streak effect fade with idle time? If it is lag (a strength change the rating trails), it
    # should not.
    L += ["**Bots by idle time** (all bot test rows; if the bot effect is lag it should not fade with idle time):", ""]
    cells = []
    for col, nm in (("loss_streak", "after 2+ losses"), ("win_streak", "after 2+ wins")):
        t = by_bins(tb, col)
        cells.append(t.assign(group="bots 2026", after=nm))
        L += [f"*{nm}*", "", wide(t).to_markdown(), ""]

    # (4) time scale in 2026
    L += ["## (4) The time-scale result in 2026", "", "Established humans (20+ earlier games in the pool), idle time:", ""]
    for col, nm in (("loss_streak", "after 2+ losses"), ("win_streak", "after 2+ wins")):
        t = by_bins(th_est, col)
        cells.append(t.assign(group="humans 2026, 20+ earlier games", after=nm))
        L += [f"**{nm}**", "", wide(t).to_markdown(), ""]
    pd.concat(cells).to_csv(os.path.join(ROOT, "draft", "replication_2026_timescale.csv"), index=False)
    L += ["**By pool** (established humans; is the fast effect weakest in Bullet, as in 2017?):", ""]
    for col, nm in (("loss_streak", "after 2+ losses"), ("win_streak", "after 2+ wins")):
        t = by_bins(th_est[th_est["pool"].isin(["Bullet", "Blitz", "Rapid"])], col, group="pool")
        L += [f"*{nm}*", "", wide(t, "pool").to_markdown(), ""]
    ll_b2 = logloss(th["score"].values, th["p_B2"].values)
    ll_f = logloss(th["score"].values, th["p_form"].values)
    ok = ~np.isnan(ll_f)
    pt, lo, hi = player_bootstrap(th["player"].values[ok], (ll_f - ll_b2)[ok], seed=SEED)
    L += [f"**Two-kernel form model with the 2017 taus frozen** (30 min and 2 days), weights fitted on 1–10 September: "
          f"log-loss minus B2 on 11–30 September = {pt[0]:+.5f} [{lo[0]:+.5f}, {hi[0]:+.5f}] nats per game. Weights "
          f"(fast, slow) per pool: " + "; ".join(f"{p} {v[0]:+.3f}, {v[1]:+.3f}" for p, v in w_h.items()) + ".", ""]

    pd.concat([c[col].assign(curve=n, after=a) for n, c in curves.items()
               for col, a in (("loss_streak", "losses"), ("win_streak", "wins"))]).to_csv(
        os.path.join(ROOT, "draft", "replication_2026_curves.csv"), index=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    x = np.arange(STREAK_CAP + 1)
    for ax, col, label in ((axes[0], "loss_streak", "losses"), (axes[1], "win_streak", "wins")):
        for name, colour in (("humans, all", "tab:green"), ("bots, bot-vs-bot only", "tab:red"), ("bots, against humans", "tab:orange")):
            c = curves[name][col]
            ax.fill_between(x, c["lo"], c["hi"], color=colour, alpha=0.15)
            ax.plot(x, c["mean"], "o-", color=colour, label=name)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([str(k) for k in x[:-1]] + ["6+"])
        ax.set_xlabel(f"Consecutive {label} before the game (same pool)")
        ax.set_title(f"After {label}")
    axes[0].set_ylabel("Actual minus expected score (B2), points per game")
    axes[1].legend(fontsize=8)
    fig.suptitle("September 2026 replication (11–30 Sep test period; 95% player-bootstrap bands)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "draft", "replication_2026.png"), dpi=150)
    out = "\n".join(L + [stamp(SEED)])
    with open(os.path.join(ROOT, "draft", "replication_2026.md"), "w") as f:
        f.write(out + "\n")
    print(out)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:  # code check on another month folder, e.g. 2026-10-part; training = first third in time
        MONTH = sys.argv[1]
        g = pd.read_parquet(os.path.join(ROOT, "data", "months", f"month={MONTH}", "games.parquet"), columns=["utc"])
        TRAIN_END = pd.to_datetime(g["utc"], format="%Y.%m.%d %H:%M:%S").quantile(1 / 3)
    main()
