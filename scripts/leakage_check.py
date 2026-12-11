"""Leakage checks: does any forecast use information that was not available at the game's start?

Five checks, each a plain test that would fail loudly if something leaked:

  1. Ratings are pre-game. For a player's consecutive games in one pool, the rating at game k+1 should equal the
     rating at game k plus game k's rating change. If the dump's rating were post-game, this would fail.
  2. The form state only looks backwards ("time-travel test"). For each player, scramble the results of every game
     from a random cut time onwards and recompute the state. States at games up to the cut must not change at all.
  3. Games still running at the start. Count rows whose state already contains an earlier game that, by our clock
     estimate, had not ended yet when this game started.
  4. Model fitting uses earlier months only. Print the train / validation / test months of every rolling origin.
  5. Baseline B4's opponent RD. For opponents outside the cohort, RD is inferred from the opponent's rating change
     in this same game, and when that inversion fails a pool median is used. Whether it fails depends on the result,
     so B4 is refitted with an RD that uses nothing from this game (the pool median for every such opponent).

EXPLORATORY. Usage: .venv/bin/python -m scripts.leakage_check
"""
import math
import os

import numpy as np
import pandas as pd

from src import glicko2 as G
from src.bootstrap import twoway_bootstrap
from src.data import ROOT
from src.form import TAU_GRID_S, form_features_finished, logloss
from src.models import select_and_fit
from src.provenance import stamp

SEED = 0


def pre_game_ratings(rows):
    r = rows.sort_values(["player", "pool", "ts", "game_id"])
    same = (r["player"].values[1:] == r["player"].values[:-1]) & (r["pool"].values[1:] == r["pool"].values[:-1])
    predicted_next = (r["elo"].values[:-1] + r["rating_change"].values[:-1])[same]
    actual_next = r["elo"].values[1:][same]
    ok = ~np.isnan(predicted_next) & ~np.isnan(actual_next)
    exact = (np.abs(predicted_next[ok] - actual_next[ok]) < 0.5).mean()
    # the opposite hypothesis: the rating already includes this game's change
    post = (np.abs(r["elo"].values[1:][same][ok] - r["elo"].values[:-1][same][ok]) < 0.5).mean()
    return ok.sum(), exact, post


def time_travel(rows, n_players=3000):
    rng = np.random.default_rng(SEED)
    players = rng.choice(rows["player"].unique(), n_players, replace=False)
    r = rows[rows["player"].isin(players)].sort_values(["player", "pool", "ts", "game_id"]).reset_index(drop=True)
    grp = pd.factorize(r["player"] + "|" + r["pool"])[0]
    pos = r.groupby(grp).cumcount().values
    resid = (r["score"] - r["p_elo"]).values
    # the finished-games-only state (primary since 16 Nov 2026): estimated end = start + clock time used
    ex = pd.read_parquet(os.path.join(ROOT, "data", "rows_extra.parquet"), columns=["player", "game_id", "duration_s"])
    dur = r[["player", "game_id"]].merge(ex, on=["player", "game_id"], how="left")["duration_s"].fillna(0).values
    t_s = r["ts"].values.astype("datetime64[s]").astype(np.int64).astype(float)
    end = t_s + dur
    base = form_features_finished(grp, pos, t_s, end, resid, TAU_GRID_S)
    # a random cut time per group: one of the group's own start times
    first = np.r_[0, np.flatnonzero(np.diff(grp)) + 1]
    sizes = np.diff(np.r_[first, len(grp)])
    cut_pos = (rng.random(len(first)) * sizes).astype(int)
    cut_ts = r["ts"].values[first + cut_pos][grp]
    after = r["ts"].values >= cut_ts
    scrambled = resid.copy()
    scrambled[after] = rng.uniform(-1, 1, after.sum())
    new = form_features_finished(grp, pos, t_s, end, scrambled, TAU_GRID_S)
    upto = r["ts"].values <= cut_ts
    diff_upto = np.abs(new[upto] - base[upto]).max()
    changed_later = (np.abs(new[~upto] - base[~upto]).max(axis=1) > 0).mean()
    return len(r), upto.sum(), diff_upto, changed_later


def splits(months):
    out = []
    for t in range(2, len(months)):
        test_m, valid_m, train_ms = months[t], months[t - 1], months[:t - 1]
        assert max(train_ms) < valid_m < test_m
        out.append((test_m, valid_m, f"{train_ms[0]} to {train_ms[-1]}"))
    return out


def b4_features_rd(df, opp_rd_col):
    rd = np.sqrt(df["rd"].values ** 2 + df[opp_rd_col].values ** 2)
    gg = 1.0 / np.sqrt(1.0 + 3.0 * G.Q ** 2 * rd ** 2 / math.pi ** 2)
    return np.column_stack([gg * df["diff"].values / 400.0, df["is_white"].values])


def b4_check(lines, safe=False):
    """safe=True (23 Nov 2026): use data/rows_glicko_safe.parquet (own starting RD fixed at 350, pre-game opponent
    snapshots) and the forecasts already saved by `scripts.b4safe_by_month --safe`, instead of refitting."""
    g = pd.read_parquet(os.path.join(ROOT, "data", "rows_glicko_safe.parquet" if safe else "rows_glicko.parquet"))
    # fallback RD per pool: exactly as scripts/glicko_replay.py computes it (April, warm-up only)
    fallback = {}
    april = g[g["month"] == "2017-04"]
    for pool, part in april.groupby("pool"):
        vals = [G.implied_rd(c, 1 - s, -d) for c, s, d in zip(part["opp_rating_change"], part["score"], part["diff"])]
        vals = [v for v in vals if v is not None]
        fallback[pool] = float(np.median(vals)) if vals else 100.0
    g["opp_rd_safe"] = np.where(g["opp_rd_source"] == "replayed", g["opp_rd"], g["pool"].map(fallback))

    # outcome dependence of the RD source (rows whose opponent is outside the cohort)
    out = g[g["opp_rd_source"] != "replayed"].copy()
    p_fav = 1 / (1 + 10 ** (-out["diff"] / 400))
    kind = np.where(out["score"] == 0.5, "draw",
                    np.where((out["score"] > 0.5) == (p_fav > 0.5), "expected result", "upset"))
    tab = (out.assign(kind=kind, median=(out["opp_rd_source"] == "pool median"))
           .groupby("kind")["median"].agg(["mean", "size"]))
    lines += ["### 5a. When does B4 fall back to the pool median for the opponent's RD?", "",
              "| result of this game | share of rows using the fallback | rows |", "|---|---|---|"]
    lines += [f"| {k} | {v['mean']:.2%} | {int(v['size']):,} |" for k, v in tab.iterrows()]
    lines += ["", "The inversion needs a large enough surprise in this game, so it fails mostly when the expected "
              "result happened. The RD value therefore depends on the result of the game being forecast.", ""]

    # refit B4 with the safe RD on the same rolling origins, same rows as the paper's tables
    pred = pd.read_parquet(os.path.join(ROOT, "data", "predictions_b4.parquet"),
                           columns=["player", "opponent", "game_id", "origin", "score", "p_B2", "p_B4"])
    keyed = g.set_index(["player", "game_id"])[["opp_rd_safe"]]
    form = pd.read_parquet(os.path.join(ROOT, "data", "predictions_form.parquet"),
                           columns=["player", "game_id", "p_form2"])
    months = sorted(g["month"].unique())
    preds = []
    for t in (range(0) if safe else range(2, len(months))):
        test_m, valid_m, train_ms = months[t], months[t - 1], months[:t - 1]
        tr, va = g[g["month"].isin(train_ms)], g[g["month"] == valid_m]
        te = g[g["month"] == test_m]
        m, _ = select_and_fit(lambda df: b4_features_rd(df, "opp_rd_safe"), tr, va)
        preds.append(pd.DataFrame({"player": te["player"].values, "game_id": te["game_id"].values,
                                   "p_B4safe": m.predict(te)}))
    if safe:
        sp = pd.read_parquet(os.path.join(ROOT, "data", "predictions_b4safe_v2.parquet"))
        v1 = pd.read_parquet(os.path.join(ROOT, "data", "predictions_b4safe.parquet")).rename(columns={"p_B4safe": "p_B4safev1"})
        sp = sp.merge(v1, on=["player", "game_id"])
    else:
        sp = pd.concat(preds)
    d = pred.merge(sp, on=["player", "game_id"]).merge(form, on=["player", "game_id"])
    y = d["score"].values
    ll = {k: logloss(y, d[f"p_{k}"].values) for k in ("B2", "B4", "B4safe", "form2")}
    rows = [("B4 − B2 (as in the checkpoint)", ll["B4"] - ll["B2"]),
            ("B4-safe − B2", ll["B4safe"] - ll["B2"]),
            ("B4 − B4-safe (the leak, if any)", ll["B4"] - ll["B4safe"]),
            ("F2 − B4 (as in the checkpoint)", ll["form2"] - ll["B4"]),
            ("F2 − B4-safe", ll["form2"] - ll["B4safe"])]
    if safe:
        ll["B4safev1"] = logloss(y, d["p_B4safev1"].values)
        rows.append(("B4-safe of 16 Nov − B4-safe v2 (the own-RD leak)", ll["B4safev1"] - ll["B4safe"]))
    lines += ["### 5b. B4 refitted with an opponent RD that uses nothing from this game", "",
              f"Same {len(d):,} test rows (June–December 2017) and rolling origins. Log-loss differences ×10⁻⁴, "
              "two-way (player × opponent) bootstrap, 500 resamples, seed 0. Pooled log-loss: "
              + ", ".join(f"{k} {v.mean():.5f}" for k, v in ll.items()) + ".", "",
              "| comparison | ×10⁻⁴ | 95% interval |", "|---|---|---|"]
    for name, v in rows:
        p, lo, hi, _ = (float(np.ravel(x)[0]) for x in twoway_bootstrap(d["player"].values, d["opponent"].values, v, seed=SEED))
        lines.append(f"| {name} | {p * 1e4:+.2f} | [{lo * 1e4:+.2f}, {hi * 1e4:+.2f}] |")
    lines.append("")


def main():
    rows = pd.read_parquet(os.path.join(ROOT, "data", "rows_cohort.parquet"))
    L = ["# Leakage checks (EXPLORATORY; 2017 data only)", ""]

    n, exact, post = pre_game_ratings(rows)
    L += ["### 1. Ratings are pre-game", "",
          f"Consecutive games of one player in one pool: {n:,} pairs. Rating at game k+1 = rating at game k + game "
          f"k's rating change in **{exact:.2%}** of pairs. Rating at game k+1 = rating at game k (what we would see "
          f"if the stored rating already included game k's change): {post:.2%}. The stored rating is the rating "
          "before the game.", ""]

    n_rows, n_upto, d_upto, frac_later = time_travel(rows)
    L += ["### 2. Time-travel test of the form state", "",
          f"3,000 random players ({n_rows:,} rows, all pools, all 17 time scales). Results from a random cut time "
          f"onwards were replaced by random numbers. Largest change in the state at the {n_upto:,} games up to the "
          f"cut: **{d_upto:.1e}**. Share of later games whose state changed: {frac_later:.1%} (as it should: they "
          "can see the scrambled games).", ""]

    ov = pd.read_parquet(os.path.join(ROOT, "data", "overlap_flag.parquet"))
    flagged = (ov["overlap_s"] > 0).mean()
    L += ["### 3. Earlier games still running at the start", "",
          f"Rows for which an earlier game in the same pool had not ended at this game's start (end "
          f"= start + clock time used by both sides): **{flagged:.2%}** ({(ov['overlap_s'] > 0).sum():,} rows). This "
          "was a real, if small, look-ahead in the state used up to 15 Nov. **Since 16 Nov 2026 the primary state is "
          "finished-games-only:** a game enters the state only once its estimated end has passed, and every game is "
          "still scored. The time-travel test above and every F2 number below use that state. Sensitivity to the "
          "end-time estimate: `results/endtime_sensitivity.md`.", ""]

    months = sorted(rows["month"].unique())
    L += ["### 4. Model fitting uses earlier months only", "",
          "| test month | settings chosen on | fitted on |", "|---|---|---|"]
    L += [f"| {a} | {b} | {c} (then refitted with {b} added) |" for a, b, c in splits(months)]
    L += ["", "The form residuals come from a B2 fitted on April 2017 only, which precedes every test month.", ""]

    L += ["### 5. Baseline B4: the opponent's rating deviation", ""]
    b4_check(L)
    L += [stamp(SEED)]
    out = "\n".join(L)
    with open(os.path.join(ROOT, "results", "leakage_check.md"), "w") as f:
        f.write(out + "\n")
    print(out)


def main_b4_safe():
    """23 Nov 2026: only check 5b, on the fixed replay. Writes results/leakage_check_b4_v2.md."""
    L = ["# Leakage check 5b on the fixed Glicko replay (EXPLORATORY; 2017 data only)", "",
         "Own starting RD fixed at 350 (not inferred from the game), pre-game opponent snapshots. "
         "Forecasts from `scripts.b4safe_by_month --safe`.", ""]
    b4_check(L, safe=True)
    L += [stamp(SEED)]
    out = "\n".join(L)
    with open(os.path.join(ROOT, "results", "leakage_check_b4_v2.md"), "w") as f:
        f.write(out + "\n")
    print(out)


if __name__ == "__main__":
    import sys
    main_b4_safe() if "--b4-safe" in sys.argv else main()
