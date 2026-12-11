"""Checkpoint v3: a small chronological game audit, and the information-at-game-start counts.

(1) One cohort player's 10 consecutive December 2017 Blitz games (player drawn at random, seed 0, among established
    players with 10+ December Blitz games): start, estimated end, opponent, result, both pre-game ratings, streaks,
    gaps, the two form features, the predictions of B1/B2/B4 and the two-kernel filter, and the time each prediction
    is made at. The form features are recomputed here by a plain sum over the player's earlier games and compared
    with the pipeline's recursion (src/form.py).
(2) For every row: is any game the features use still running at this game's start? End time = start + the clock
    time both sides used (scripts/build_extra.py). Counted for the same pool (what the features use) and across pools.

Usage: .venv/bin/python -m scripts.game_audit_v3
"""
import hashlib
import os

import numpy as np
import pandas as pd

from src.data import ROOT
from src.form import fit_logit, form_features_finished, predict_logit
from src.provenance import stamp

SEED = 0
FAST, SLOW = 1800.0, 172800.0


def hashed(name):
    return hashlib.sha1(name.lower().encode()).hexdigest()[:6]


def main():
    rows = pd.read_parquet(os.path.join(ROOT, "data", "rows_cohort.parquet"),
                           columns=["player", "opponent", "game_id", "ts", "month", "pool", "is_white", "elo",
                                    "opp_elo", "score", "diff", "loss_streak", "win_streak", "gap_prev_s"])
    extra = pd.read_parquet(os.path.join(ROOT, "data", "rows_extra.parquet"),
                            columns=["player", "game_id", "duration_s", "idle_s"])
    rows = rows.merge(extra, on=["player", "game_id"], how="left")
    rows = rows.sort_values(["player", "pool", "ts", "game_id"]).reset_index(drop=True)
    t = rows["ts"].values.astype("datetime64[s]").astype(np.int64).astype(float)
    rows["t"] = t
    rows["t_end"] = t + rows["duration_s"].values
    L = ["# Chronological game audit and information at game start (checkpoint v3)", ""]

    # ---- (2) information at game start, all rows ---------------------------------------------------------------
    grp = pd.factorize(rows["player"] + "|" + rows["pool"])[0]
    rows["grp"] = grp
    end_filled = rows["t_end"].fillna(rows["t"])  # no clock data: treat the end as the start (cannot be checked)
    prev_max_end = end_filled.groupby(grp).transform(lambda s: s.cummax().shift(1)).values
    overlap = prev_max_end - t
    has_prev = ~np.isnan(prev_max_end)
    n_prev = has_prev.sum()
    by_player = rows.sort_values(["player", "ts", "game_id"])
    tp = by_player["t"].values
    pe = by_player["t_end"].fillna(by_player["t"]).groupby(by_player["player"].values).transform(
        lambda s: s.cummax().shift(1)).values
    any_pool_overlap = pe - tp
    pd.DataFrame({"player": rows["player"], "game_id": rows["game_id"], "overlap_s": overlap}).to_parquet(
        os.path.join(ROOT, "data", "overlap_flag.parquet"))  # used by scripts.scores_v3 to drop leaked rows
    ex = pd.read_parquet(os.path.join(ROOT, "data", "rows_extra.parquet"),
                         columns=["player", "game_id", "prev_termination", "prev_score"])
    ov = pd.DataFrame({"player": rows["player"], "game_id": rows["game_id"], "overlap_s": overlap}).merge(
        ex, on=["player", "game_id"])
    ov = ov[ov["overlap_s"] > 0]
    tf = (ov["prev_termination"] == "Time forfeit").mean()
    won = (ov["prev_score"] == 1.0).mean()
    med_ov = ov["overlap_s"].median()
    ties = rows.duplicated(["grp", "ts"], keep=False).sum()
    no_clock = (rows["duration_s"].fillna(0) == 0).sum()
    cohort = set(rows["player"].unique())
    both = rows["opponent"].isin(cohort)
    info = pd.DataFrame([
        {"check": "rows (cohort player-games, Blitz, Bullet, Classical)", "count": f"{len(rows):,}", "share": ""},
        {"check": "rows with an earlier game in the same pool", "count": f"{n_prev:,}", "share": "100%"},
        {"check": "an earlier same-pool game was still running at this start (estimated end > start)",
         "count": f"{(overlap > 0).sum():,}", "share": f"{(overlap > 0).sum() / n_prev:.3%}"},
        {"check": "... by more than 30 seconds", "count": f"{(overlap > 30).sum():,}",
         "share": f"{(overlap > 30).sum() / n_prev:.3%}"},
        {"check": "an earlier game in ANY pool still running at this start",
         "count": f"{(any_pool_overlap > 0).sum():,}", "share": f"{(any_pool_overlap > 0).sum() / len(rows):.3%}"},
        {"check": "two games of a player in one pool starting in the same second (ordered by game ID)",
         "count": f"{ties:,}", "share": f"{ties / len(rows):.3%}"},
        {"check": "rows with no clock time used (no clock lines or no moves; end taken as the start)", "count": f"{no_clock:,}",
         "share": f"{no_clock / len(rows):.3%}"},
        {"check": "rows whose opponent is also a cohort player (the game appears twice)",
         "count": f"{both.sum():,}", "share": f"{both.mean():.2%}"},
    ])
    L += ["## Information at game start, all rows", "",
          "Games without a final result (result `*`, 575 cohort games in April–December 2017) and games under 2 plies "
          "are excluded before any feature is built (`src/data.player_rows`), so no unfinished game enters a feature "
          "or a score.", "",
          "End time = start + the clock time the two sides used (first minus last clock plus increments; a side that "
          "lost on time used all of it). Resignations miss the last think, so those ends are slightly early.", "",
          info.to_markdown(index=False), "",
          f"Of the overlapping earlier games, {tf:.0%} ended by time forfeit and the cohort player won {won:.0%} of "
          f"them (median overlap {med_ov:.0f} s). The usual case is an opponent who left: the player started a new "
          "game while the opponent's clock ran down (or claimed the win early). Our end time assumes the loser's "
          "whole clock ran out, so for these games it is an upper bound, and the player usually knew the result. "
          "Since 16 Nov 2026 the state is finished-games-only: such a game is left out of the state until its "
          "estimated end has passed, and every row is still scored (`results/endtime_sensitivity.md`).", ""]

    # ---- (1) one player's 10 consecutive games ------------------------------------------------------------------
    b4 = pd.read_parquet(os.path.join(ROOT, "data", "predictions_b4.parquet"),
                         columns=["player", "game_id", "rd", "p_B1", "p_B2", "p_B4"])
    form = pd.read_parquet(os.path.join(ROOT, "data", "predictions_form.parquet"),
                           columns=["player", "game_id", "p_form2"])
    dec = rows[(rows["month"] == "2017-12") & (rows["pool"] == "Blitz")].merge(b4, on=["player", "game_id"])
    def session_start(g):
        """Index of the first 10-game window with at least 5 games started within 10 minutes of the previous end."""
        quick = (g["idle_s"].values < 600).astype(int)
        for i in range(len(g) - 9):
            if quick[i + 1:i + 10].sum() >= 5:
                return i
        return -1

    est = [p for p, g in dec.groupby("player") if (g["rd"] < 110).all() and len(g) >= 10 and session_start(g) >= 0]
    rng = np.random.default_rng(SEED)
    who = rng.choice(np.sort(est))

    hist = rows[(rows["player"] == who) & (rows["pool"] == "Blitz")].reset_index(drop=True)
    # residuals from a B2 fitted on April 2017 Blitz only (as in scripts/form_kernel.py)
    apr = rows[(rows["month"] == "2017-04") & (rows["pool"] == "Blitz")]
    b = fit_logit(np.column_stack([apr["diff"] / 400.0, apr["is_white"]]), apr["score"].values)
    r = hist["score"].values - predict_logit(b, np.column_stack([hist["diff"] / 400.0, hist["is_white"]]))
    # pipeline recursion vs a plain sum over earlier games
    # finished-games-only state (primary since 16 Nov 2026): game k counts at game i only if it had ended by i's start
    h_end = hist["t_end"].fillna(hist["t"]).values
    F = form_features_finished(np.zeros(len(hist), int), np.arange(len(hist)), hist["t"].values, h_end, r, [FAST, SLOW])
    plain = np.zeros((len(hist), 2))
    for i in range(len(hist)):
        for k in range(i):
            if h_end[k] > hist["t"].iloc[i]:
                continue
            dt = hist["t"].iloc[i] - hist["t"].iloc[k]
            plain[i] += r[k] * np.exp(-dt / np.array([FAST, SLOW]))
    gap_form = np.abs(F - plain).max()

    first = hist.index[hist["month"] == "2017-12"][0]
    first += session_start(hist.iloc[first:].reset_index(drop=True))
    w = hist.iloc[first:first + 10].copy()
    w["form30"], w["form2d"] = F[first:first + 10, 0], F[first:first + 10, 1]
    w = w.merge(b4, on=["player", "game_id"]).merge(form, on=["player", "game_id"])
    prev_end = hist["t_end"].fillna(hist["t"]).cummax().shift(1).iloc[first:first + 10].values
    fmt = lambda s: pd.to_datetime(s, unit="s").strftime("%d %H:%M:%S")
    tab = pd.DataFrame({
        "start (Dec, UTC)": [fmt(x) for x in w["t"]],
        "est. end": [fmt(x) if np.isfinite(x) else "?" for x in w["t_end"]],
        "opp.": [hashed(o) for o in w["opponent"]],
        "col.": np.where(w["is_white"] == 1, "W", "B"),
        "score": w["score"],
        "rating": w["elo"], "opp. rating": w["opp_elo"],
        "L/W streak": [f"{a}/{c}" for a, c in zip(w["loss_streak"], w["win_streak"])],
        "idle (s)": w["idle_s"].round(0),
        "form 30 min": w["form30"].round(3), "form 2 d": w["form2d"].round(3),
        "B1": w["p_B1"].round(3), "B2": w["p_B2"].round(3), "B4": w["p_B4"].round(3),
        "filter": w["p_form2"].round(3),
        "latest end used ≤ start?": np.where(prev_end <= w["t"].values, "yes", "NO"),
    })
    L += [f"## Ten consecutive games of one cohort player (Blitz, December 2017)", "",
          f"Player drawn at random (seed 0) among {len(est):,} established players (replayed RD < 110) with a "
          "December Blitz window of 10 games in which at least 5 start within 10 minutes of the previous game's end "
          "(so the fast feature is visible); the first such window is shown. Usernames are shown as 6-character hashes. Every prediction is made at the game's "
          "start time (the `UTCDate`/`UTCTime` header, 1-second resolution), from: both pre-game ratings (the "
          "`WhiteElo`/`BlackElo` headers, which Lichess records before the game), the colour, and the player's "
          "earlier games in the pool. 'filter' is the two-kernel adaptive filter (December origin, fitted on "
          "April–November). The last column checks that every earlier game the features use had ended (estimated) "
          "before this start. The form columns are the finished-games-only state.", "", tab.to_markdown(index=False), "",
          f"- Form features recomputed by a plain double loop over the player's {len(hist)} Blitz games vs the "
          f"pipeline's recursion: largest absolute difference {gap_form:.1e}.",
          f"- Residuals for the form features come from a B2 fitted on April 2017 Blitz only "
          f"(p = 1/(1+exp(−({b[0]:+.4f} {b[1]:+.4f}·gap/400 {b[2]:+.4f}·white)))).", "", stamp(SEED)]
    out = "\n".join(L)
    with open(os.path.join(ROOT, "results", "game_audit_v3.md"), "w") as f:
        f.write(out + "\n")
    print(out)


if __name__ == "__main__":
    main()
