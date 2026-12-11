"""Batch 5: move quality (Lichess game accuracy and ACPL) as a second outcome.

Sources of evaluations:
  (a) [%eval] annotations already in the dumps (games someone asked Lichess to analyse).
  (b) Stockfish via python-chess at a fixed node budget, on a random sample of unannotated cohort games
      from the 5% move-text subsample.

Usage:
  .venv/bin/python -m scripts.move_quality time            # time 100 games, print the extrapolation
  .venv/bin/python -m scripts.move_quality engine N        # evaluate N random unannotated games (resumable)
  .venv/bin/python -m scripts.move_quality analyse         # accuracy tables, bias check, figure
"""
import os
import sys
import time
from multiprocessing import Pool

import chess
import chess.engine
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.accuracy import from_pawn_evals, game_accuracy_cp, game_acpl_cp
from src.bootstrap import player_bootstrap
from src.data import ROOT, STREAK_CAP, STUDY_MONTHS, available_months

NODES = 50_000
N_PLAYERS = 200          # active players followed with Stockfish
MIN_EARLY_GAMES = 100    # games in April-May 2017 needed to be eligible (chosen without looking ahead)
WORKERS = 10
SEED = 0
SF_PATH = os.path.join(ROOT, "data", "sf_evals.parquet")
ROLL_N, ROLL_MIN = 20, 3   # baseline: up to 20 earlier measured games, at least 3
# Stockfish sample months: June-October 2017, where the rating pools are unchanged (Nov-Dec relabel the
# 8-25 minute pool; see src/data.py). April-May are the warm-up used to pick the followed players.
SF_MONTHS = ["2017-06", "2017-07", "2017-08", "2017-09", "2017-10"]


def months():
    return [m for m in STUDY_MONTHS if m in available_months()]


def load_month_table(m, kind, cols=None):
    return pd.read_parquet(os.path.join(ROOT, "data", "months", f"month={m}", f"{kind}.parquet"), columns=cols)


def followed_players():
    """N_PLAYERS cohort players with at least MIN_EARLY_GAMES games in April-May 2017 (warm-up months only),
    picked at random with a fixed seed. Their later games are the ones Stockfish evaluates."""
    rows = pd.read_parquet(os.path.join(ROOT, "data", "rows_cohort.parquet"), columns=["player", "month"])
    early = rows[rows["month"].isin(["2017-04", "2017-05"])].groupby("player").size()
    eligible = early[early >= MIN_EARLY_GAMES].index.to_series()
    return set(eligible.sample(n=min(N_PLAYERS, len(eligible)), random_state=SEED))


def sample_candidates():
    """Unannotated games (June-October, from the 5% move-text subsample) of the followed players, random order."""
    players = followed_players()
    frames = []
    for m in SF_MONTHS:
        san = load_month_table(m, "san")
        games = load_month_table(m, "games", ["game_id", "white", "black", "has_eval", "pool", "n_ply"])
        g = san.merge(games, on="game_id")
        frames.append(g[(~g["has_eval"]) & (g["n_ply"] >= 2) & (g["white"].isin(players) | g["black"].isin(players))])
    cand = pd.concat(frames, ignore_index=True)
    return cand.sample(frac=1.0, random_state=SEED).reset_index(drop=True)


_engine = None


def _start_engine():
    global _engine
    _engine = chess.engine.SimpleEngine.popen_uci("stockfish")
    _engine.configure({"Threads": 1, "Hash": 16})


def evaluate_game(args):
    """White-view centipawn eval of the start position and after every ply (mate capped at +/-1000)."""
    game_id, san = args
    board = chess.Board()
    cps = []
    try:
        for i, mv in enumerate([None] + san.split()):
            if mv is not None:
                board.push_san(mv)
            if board.is_game_over():
                outcome = board.outcome()
                if outcome.winner is None:
                    cps.append(0)
                else:
                    cps.append(1000 if outcome.winner == chess.WHITE else -1000)
                continue
            info = _engine.analyse(board, chess.engine.Limit(nodes=NODES))
            cps.append(info["score"].white().score(mate_score=100000))
    except ValueError:
        cps = None  # an illegal or unparsable move; skip the game
    return game_id, cps


def run_engine(n, timing=False):
    cand = sample_candidates()
    done = pd.read_parquet(SF_PATH) if os.path.exists(SF_PATH) and not timing else None
    todo = cand.head(n)
    if done is not None:
        todo = todo[~todo["game_id"].isin(done["game_id"])]
    print(f"candidates {len(cand):,}; evaluating {len(todo):,} games at {NODES:,} nodes, {WORKERS} workers", flush=True)
    start = time.time()
    results = []
    with Pool(WORKERS, initializer=_start_engine) as pool:
        for k, (gid, cps) in enumerate(pool.imap_unordered(evaluate_game, zip(todo["game_id"], todo["san"]))):
            if cps is not None:
                results.append({"game_id": gid, "cps": cps})
            if (k + 1) % 500 == 0 and not timing:
                _save(results, done)
                print(f"  {k + 1:,} games, {time.time() - start:.0f} s", flush=True)
    elapsed = time.time() - start
    plies = todo["n_ply"].sum()
    print(f"{len(todo):,} games ({plies:,} positions) in {elapsed:.0f} s: "
          f"{len(todo) / elapsed * 3600:,.0f} games per hour", flush=True)
    if not timing:
        _save(results, done)
    return elapsed, len(todo)


def _save(results, done):
    new = pd.DataFrame(results)
    out = pd.concat([done, new], ignore_index=True) if done is not None else new
    out.drop_duplicates("game_id").to_parquet(SF_PATH)


def accuracy_rows():
    """Per (game, side): accuracy, ACPL, eval source."""
    rows = []
    for m in months():
        g = load_month_table(m, "games", ["game_id", "eval"]).dropna(subset=["eval"])
        for gid, ev in zip(g["game_id"], g["eval"]):
            cps = from_pawn_evals(list(ev))
            acc, acpl = game_accuracy_cp(cps), game_acpl_cp(cps)
            if acc and acpl:
                rows.append((gid, "dump", *acc, *acpl))
    if os.path.exists(SF_PATH):
        sf = pd.read_parquet(SF_PATH)
        for gid, cps in zip(sf["game_id"], sf["cps"]):
            cps = list(cps)
            acc, acpl = game_accuracy_cp(cps), game_acpl_cp(cps)
            if acc and acpl:
                rows.append((gid, "stockfish", *acc, *acpl))
    df = pd.DataFrame(rows, columns=["game_id", "source", "acc_white", "acc_black", "acpl_white", "acpl_black"])
    return df


def own_baseline(n_prev, acc):
    """For each game: mean accuracy over the player's last ROLL_N measured games that were played at least
    STREAK_CAP + 1 games earlier (same pool and source), so the games of the current streak (up to 6) are never
    in the baseline. NaN if fewer than ROLL_MIN such games. Inputs are one player's rows in time order."""
    csum = np.concatenate([[0.0], np.cumsum(acc)])
    k = np.searchsorted(n_prev, n_prev - STREAK_CAP, side="right")   # rows 0..k-1 are 7+ games earlier
    start = np.maximum(0, k - ROLL_N)
    cnt = k - start
    with np.errstate(invalid="ignore", divide="ignore"):
        base = (csum[k] - csum[start]) / cnt
    return np.where(cnt >= ROLL_MIN, base, np.nan)


def per_player(acc, rows):
    """Attach accuracy to the followed player's row (their own side of the board), and accuracy relative to
    their own earlier baseline (see own_baseline)."""
    r = rows.merge(acc, on="game_id", how="inner")
    r["accuracy"] = np.where(r["is_white"] == 1, r["acc_white"], r["acc_black"])
    r["acpl"] = np.where(r["is_white"] == 1, r["acpl_white"], r["acpl_black"])
    r = r.sort_values(["player", "pool", "source", "ts"]).reset_index(drop=True)
    base = np.full(len(r), np.nan)
    for _, idx in r.groupby(["player", "pool", "source"]).indices.items():
        base[idx] = own_baseline(r["n_prev_pool"].values[idx], r["accuracy"].values[idx])
    r["acc_rel"] = r["accuracy"] - base
    return r


def placebo_accuracy_rows():
    """2026 window: humans (cohort) and BOT accounts, accuracy from the dump's own evaluations."""
    from scripts.key_figure import PLACEBO_MONTH, placebo_rows
    humans, bots, _ = placebo_rows()
    out = []
    for kind, rows in (("games", humans), ("bots", bots)):
        g = load_month_table(PLACEBO_MONTH, kind, ["game_id", "eval"]).dropna(subset=["eval"])
        acc = []
        for gid, ev in zip(g["game_id"], g["eval"]):
            cps = from_pawn_evals(list(ev))
            a, c = game_accuracy_cp(cps), game_acpl_cp(cps)
            if a and c:
                acc.append((gid, "dump", *a, *c))
        acc = pd.DataFrame(acc, columns=["game_id", "source", "acc_white", "acc_black", "acpl_white", "acpl_black"])
        out.append(per_player(acc, rows.drop(columns=["p_B2"], errors="ignore")))
    return out[0], out[1]


def analyse():
    rows = pd.read_parquet(os.path.join(ROOT, "data", "rows_cohort.parquet"))
    acc = accuracy_rows()
    acc.to_parquet(os.path.join(ROOT, "data", "accuracy.parquet"))
    r = per_player(acc, rows)
    r.to_parquet(os.path.join(ROOT, "data", "accuracy_rows.parquet"))
    out = ["# Move quality (batch 5, for the 16 Nov draft)", ""]

    # (a) who gets analysed? compare annotated vs unannotated cohort rows
    rows["annotated"] = rows["has_eval"]
    comp = rows.groupby("annotated").agg(rows=("score", "size"), mean_rating=("elo", "mean"),
                                         mean_score=("score", "mean"),
                                         share_bullet=("pool", lambda p: (p == "Bullet").mean()),
                                         share_classical=("pool", lambda p: (p == "Classical").mean()))
    out += ["## (a) Evaluations already in the dumps", "",
            f"Share of cohort player-game rows with `[%eval]`: {rows['annotated'].mean():.1%}.", "",
            comp.to_markdown(floatfmt=".3f"), "",
            "Annotated games are those someone asked Lichess to analyse, so they are a selected subset.", "",
            "Is the request to analyse driven by the result or by a losing streak? Share of rows with evals:", "",
            "- by this game's score: " + ", ".join(f"{k:g}: {v:.1%}" for k, v in rows.groupby("score")["has_eval"].mean().items()),
            "- by losses immediately before: " + ", ".join(f"{k}: {v:.1%}" for k, v in
                                                          rows.groupby("loss_streak")["has_eval"].mean().items()), ""]

    sf_n = (acc["source"] == "stockfish").sum()
    out += ["## (b) Stockfish sample", "",
            f"Stockfish 19 via python-chess, {NODES:,} nodes per position, 1 thread, 16 MB hash, "
            f"{WORKERS} parallel workers (timed at about 2,300 games per hour on 100 games; the full run did 2,300 "
            f"games in 2,543 s, about 3,250 per hour). Games: the unannotated "
            f"June-October games, from the 5% move-text subsample, of {N_PLAYERS} cohort players picked at random "
            f"(seed {SEED}) among those with at least {MIN_EARLY_GAMES} games in April-May (so the choice uses no "
            f"later information), in random order. Games evaluated: {sf_n:,}.", ""]

    # the test: accuracy relative to own earlier baseline, by consecutive losses / wins
    h26, b26 = placebo_accuracy_rows()
    curves = [("2017 players, dump evals (analysed games)", r[r["source"] == "dump"], "tab:blue", "o-"),
              ("2017 followed players, Stockfish sample", r[r["source"] == "stockfish"], "tab:red", "s-"),
              ("Oct 2026 players, dump evals", h26, "tab:green", "^--"),
              ("Oct 2026 BOT accounts, dump evals (placebo)", b26, "tab:orange", "v-")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, col, label in ((axes[0], "loss_streak", "losses"), (axes[1], "win_streak", "wins")):
        lines = []
        for name, d, colour, style in curves:
            d = d[d["acc_rel"].notna()]
            pts = []
            for k in range(STREAK_CAP + 1):
                sel = d[col].values == k
                if sel.sum() < 30:
                    pts.append((k, np.nan, np.nan, np.nan, int(sel.sum())))
                    continue
                p, lo, hi = player_bootstrap(d["player"].values[sel], d["acc_rel"].values[sel], 500, SEED)
                pts.append((k, p[0], lo[0], hi[0], int(sel.sum())))
            pts = pd.DataFrame(pts, columns=["k", "mean", "lo", "hi", "n"])
            ax.fill_between(pts["k"], pts["lo"], pts["hi"], color=colour, alpha=0.15)
            ax.plot(pts["k"], pts["mean"], style, color=colour, label=name)
            pts.insert(0, "curve", name)
            lines.append(pts)
        tab = pd.concat(lines)
        out += [f"### Accuracy minus own earlier baseline, after consecutive {label}", "",
                "Cells with fewer than 30 games are left empty.", "",
                tab.to_markdown(index=False, floatfmt=".2f"), ""]
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(range(STREAK_CAP + 1))
        ax.set_xlabel(f"Consecutive {label} before the game (same pool)")
        ax.set_title(f"After {label}")
    # persistence: does the accuracy change after a streak fade with time since the previous game?
    from scripts.timescale import BINS, LABELS, diff_by_gap
    d = r[(r["source"] == "dump") & r["acc_rel"].notna() & r["gap_prev_s"].notna()].copy()
    d["gap_bin"] = pd.cut(d["gap_prev_s"], BINS, labels=LABELS, right=False)
    out += ["### Persistence (2017 dump evals): accuracy change after 2+ losses / 2+ wins minus after no streak, "
            "by time since the previous game in the pool", "",
            "If the change fades within hours it behaves like form; if it persists for days it behaves like a "
            "real change in skill (which is what rating lag follows).", ""]
    for col, label in (("loss_streak", "after 2+ losses"), ("win_streak", "after 2+ wins")):
        out += [f"#### {label}", "", diff_by_gap(d, col, "acc_rel").to_markdown(index=False, floatfmt=".2f"), ""]

    axes[0].set_ylabel("Game accuracy minus player's own baseline\n(earlier measured games, 7+ games back; points)")
    axes[1].legend(fontsize=8)
    fig.suptitle("Move quality after streaks (95% player-bootstrap bands)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "draft", "accuracy_vs_streak.png"), dpi=150)
    with open(os.path.join(ROOT, "draft", "move_quality.md"), "w") as f:
        f.write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "time":
        elapsed, n = run_engine(100, timing=True)
    elif cmd == "engine":
        run_engine(int(sys.argv[2]))
    elif cmd == "analyse":
        analyse()
