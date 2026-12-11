"""Audit, part 1: re-derive three random players end to end, from the raw PGN text to B2's prediction.

Reads decompressed PGN on stdin (the first 50 MB of the June 2017 dump, streamed, never saved):
  curl -sS -r 0-49999999 https://database.lichess.org/standard/lichess_db_standard_rated_2017-06.pgn.zst \
    | zstdcat 2>/dev/null | .venv/bin/python -m scripts.audit_raw

Everything here is written independently of src/pgn_stream.py and src/data.py (plain loops, python-chess for the
moves), so agreement is a real check, not the same code run twice.
"""
import hashlib
import io
import os
import sys

import chess.pgn
import numpy as np
import pandas as pd

from src.data import ROOT, STUDY_MONTHS, harmonise_pool
from src.provenance import stamp

SEED = 0


def cohort(name):
    return int(hashlib.sha1(name.lower().encode()).hexdigest()[:8], 16) % 40 == 0


def read_blocks(stream):
    """Yield one game's text at a time: headers, blank line, movetext, blank line."""
    lines, seen_moves = [], False
    for raw in stream:
        line = raw.decode("utf-8", "replace").rstrip("\n")
        if line.startswith("[") and seen_moves:
            yield "\n".join(lines)
            lines, seen_moves = [], False
        if line and not line.startswith("["):
            seen_moves = True
        lines.append(line)
    # the last block may be cut off by the byte range, so it is dropped


def headers_of(block):
    h = {}
    for line in block.split("\n"):
        if line.startswith("[") and '"' in line:
            key = line[1:line.index(" ")]
            h[key] = line[line.index('"') + 1:line.rindex('"')]
    return h


def main():
    raw_cohort = {}      # game_id -> block
    raw_other = set()    # kept-pool games with no cohort player
    for block in read_blocks(sys.stdin.buffer):
        h = headers_of(block)
        pool = h.get("Event", "").split()[1] if len(h.get("Event", "").split()) > 1 else ""
        if pool not in {"Bullet", "Blitz", "Classical", "Rapid", "Standard"}:
            continue
        gid = h["Site"].rsplit("/", 1)[-1]
        if cohort(h["White"]) or cohort(h["Black"]):
            raw_cohort[gid] = block
        else:
            raw_other.add(gid)

    games = pd.read_parquet(os.path.join(ROOT, "data", "months", "month=2017-06", "games.parquet"))
    ids = set(games["game_id"])
    lines = ["## Part 1. Raw PGN → filter (first 50 MB of the June 2017 dump)", "",
             f"- Games in the window in the kept pools: {len(raw_cohort) + len(raw_other):,}; with a cohort player: {len(raw_cohort):,}.",
             f"- Raw cohort games missing from the June Parquet: {len(set(raw_cohort) - ids)}.",
             f"- Non-cohort games wrongly present in the June Parquet: {len(raw_other & ids)}.", ""]

    # three random cohort players with at least 5 games in the window (seed 0)
    count = {}
    for gid, block in raw_cohort.items():
        h = headers_of(block)
        for side in ("White", "Black"):
            if cohort(h[side]):
                count[h[side]] = count.get(h[side], 0) + 1
    eligible = sorted(p for p, c in count.items() if c >= 5)
    rng = np.random.default_rng(SEED)
    chosen = list(rng.choice(eligible, 3, replace=False))
    lines += [f"Three players drawn at random (seed {SEED}) from the {len(eligible):,} cohort players with 5+ games "
              f"in the window: {', '.join(chosen)}.", ""]

    # 1a. raw headers and moves vs the Parquet row
    gtab = games.set_index("game_id")
    fields_checked = mism = 0
    for gid, block in raw_cohort.items():
        h = headers_of(block)
        if h["White"] not in chosen and h["Black"] not in chosen:
            continue
        g = chess.pgn.read_game(io.StringIO(block))
        nodes = list(g.mainline())
        clks = [round(n.clock()) for n in nodes if n.clock() is not None]
        row = gtab.loc[gid]
        pairs = [(h["UTCDate"] + " " + h["UTCTime"], row["utc"]), (int(h["WhiteElo"]), row["white_elo"]),
                 (int(h["BlackElo"]), row["black_elo"]), (h["Result"], row["result"]),
                 (h.get("Termination"), row["termination"]), (len(nodes), row["n_ply"]),
                 (clks, list(row["clk"]) if row["clk"] is not None else [])]
        for a, b in pairs:
            fields_checked += 1
            mism += a != b
    lines += [f"- **1a. Headers and moves.** For every window game of the three players, python-chess was run on the raw text "
              f"and compared with the Parquet row on start time, both ratings, result, termination, ply count and the full "
              f"clock list: {fields_checked} fields checked, {mism} mismatches.", ""]

    # 1b. full history, hand loop over the filter's output for all months
    allg = []
    for m in STUDY_MONTHS:
        d = pd.read_parquet(os.path.join(ROOT, "data", "months", f"month={m}", "games.parquet"),
                            columns=["game_id", "utc", "white", "black", "white_elo", "black_elo", "result", "pool", "n_ply"])
        d["pool"] = harmonise_pool(d["pool"], m)
        d = d[d["white"].isin(chosen) | d["black"].isin(chosen)]
        allg.append(d)
    allg = pd.concat(allg)
    rows = pd.read_parquet(os.path.join(ROOT, "data", "rows_cohort.parquet"))
    rows = rows[rows["player"].isin(chosen)].set_index(["player", "game_id"])
    feat_checked = feat_mism = 0
    examples = []
    for p in chosen:
        mine = []
        for r in allg.itertuples():
            if p not in (r.white, r.black) or r.pool not in ("Bullet", "Blitz", "Rapid", "Classical"):
                continue
            if r.result not in ("1-0", "0-1", "1/2-1/2") or r.n_ply < 2 or pd.isna(r.white_elo) or pd.isna(r.black_elo):
                continue
            white = r.white == p
            s = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}[r.result]
            s = s if white else 1 - s
            me, opp = (r.white_elo, r.black_elo) if white else (r.black_elo, r.white_elo)
            mine.append((r.utc, r.game_id, r.pool, s, me - opp, white))
        mine.sort(key=lambda x: (x[2], x[0], x[1]))
        state = {}
        for utc, gid, pool, s, diff, white in mine:
            st = state.setdefault(pool, {"L": 0, "W": 0, "last": None, "recent": [], "n": 0})
            t = pd.Timestamp(utc.replace(".", "-"))
            gap = (t - st["last"]).total_seconds() if st["last"] is not None else np.nan
            mine_feats = (min(st["L"], 6), min(st["W"], 6), st["n"], gap,
                          np.mean(st["recent"]) if st["recent"] else 0.0)
            row = rows.loc[(p, gid)]
            pipe = (row["loss_streak"], row["win_streak"], row["n_prev_pool"], row["gap_prev_s"], row["last5_resid"])
            for a, b in zip(mine_feats, pipe):
                feat_checked += 1
                feat_mism += not ((np.isnan(a) and np.isnan(b)) or abs(a - b) < 1e-9)
            if p == chosen[0] and len(examples) < 12:
                examples.append((utc, pool, f"{s:g}", int(diff), *mine_feats[:3],
                                 "" if np.isnan(gap) else int(gap), *pipe[:3]))
            p_elo = 1 / (1 + 10 ** (-diff / 400))
            st["recent"] = (st["recent"] + [s - p_elo])[-5:]
            st["L"], st["W"] = (st["L"] + 1, 0) if s == 0 else ((0, st["W"] + 1) if s == 1 else (0, 0))
            st["last"], st["n"] = t, st["n"] + 1
    lines += [f"- **1b. History features.** For each player's complete April–December history, streaks, game count, "
              f"start-to-start gap and last-5 residual were recomputed in a plain loop (per pool, sorted by start time "
              f"then game ID) and compared with `data/rows_cohort.parquet`: {feat_checked:,} values, {feat_mism} mismatches.", "",
              f"First 12 games of {chosen[0]} (hand loop | pipeline):", "",
              "| start (UTC) | pool | score | gap in rating | losses | wins | prior games | seconds since previous | pipe losses | pipe wins | pipe prior |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    lines += ["| " + " | ".join(str(x) for x in e) + " |" for e in examples]

    # 1c. B2's prediction by hand from the fitted coefficients
    from src.models import PoolLogit, b2_features
    settings = pd.read_csv(os.path.join(ROOT, "results", "origin_settings.csv")).set_index("test_month")
    pred = pd.read_parquet(os.path.join(ROOT, "data", "predictions.parquet"))
    allrows = pd.read_parquet(os.path.join(ROOT, "data", "rows_cohort.parquet"))
    worst = 0.0
    n_checked = 0
    coef_lines = []
    for origin in ("2017-06", "2017-12"):
        s = settings.loc[origin]
        fit_months = s["train_months"].split(",") + [s["valid_month"]]
        model = PoolLogit(b2_features, C=float(s["B2_C"]), per_pool=bool(s["B2_per_pool"])).fit(
            allrows[allrows["month"].isin(fit_months)])
        mine = pred[(pred["origin"] == origin) & pred["player"].isin(chosen)]
        for r in mine.itertuples():
            m = model.models[r.pool] if model.per_pool else model.models["all"]
            z = m.intercept_[0] + m.coef_[0][0] * r.diff / 400 + m.coef_[0][1] * r.is_white
            p_hand = 1 / (1 + np.exp(-z))
            worst = max(worst, abs(p_hand - r.p_B2))
            n_checked += 1
        for name, m in model.models.items():
            coef_lines.append(f"  - origin {origin}, {name}: p = 1/(1+exp(−({m.intercept_[0]:.4f} + {m.coef_[0][0]:.4f}·diff/400 + {m.coef_[0][1]:.4f}·white)))")
    lines += ["", f"- **1c. B2 by hand.** B2 refit for the June and December origins with the settings chosen on their "
              f"validation months; for the three players' {n_checked} test rows in those months, p computed by hand from "
              f"the coefficients vs the stored prediction: largest absolute difference {worst:.2e}.", *coef_lines, "", stamp(SEED)]
    out = "\n".join(lines)
    with open(os.path.join(ROOT, "results", "audit_parts", "part1_raw.md"), "w") as f:
        f.write(out + "\n")
    print(out)


if __name__ == "__main__":
    main()
