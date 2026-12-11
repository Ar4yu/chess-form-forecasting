"""REP overnight (EXPLORATORY, 2017 dev only): stream one raw Lichess 2017 month from stdin and keep, for EVERY game
in the study pools (Bullet, Blitz, Rapid, Classical, Standard), a compact row with the opening headers ([ECO],
[Opening]), the first plies, per-side clock use and how the game ended. For cohort games (either player in the
project's sha1 hash bucket, src.pgn_stream.in_cohort) it also keeps the full SAN move list, for Stockfish later.

Speed: the project's parse_movetext runs three regexes over every move list (~0.5 ms a game, which made the 2 Dec
streams take 2 h a month). Here only cohort games get the full parse; for the rest the clocks are read from the first
two and last two "%clk" comments with str.find / str.rfind (enough for the project's duration rule, which only uses
each side's first and last clock), and the ply count is the number of "%clk" comments (every 2017 move has one; a game
without clocks falls back to the full parse). The validate step checks n_ply and duration against the 2 Dec streams.

Usage: curl ... | zstdcat | python -m scripts.rep_stream OUT_DIR
"""
import os
import re
import sys

import pyarrow as pa
import pyarrow.parquet as pq

from src.pgn_stream import HEADER_RE, KEEP_POOLS, in_cohort, parse_movetext, pool_of, to_int

SCHEMA = pa.schema([
    ("game_id", pa.string()), ("utc", pa.string()), ("white", pa.string()), ("black", pa.string()),
    ("white_elo", pa.int64()), ("black_elo", pa.int64()), ("result", pa.string()), ("pool", pa.string()),
    ("tournament", pa.bool_()), ("termination", pa.string()), ("white_title", pa.string()),
    ("black_title", pa.string()), ("eco", pa.string()), ("opening", pa.string()), ("first4", pa.string()),
    ("n_ply", pa.int64()), ("base_s", pa.float64()), ("inc_s", pa.float64()),
    ("w_used_s", pa.float64()), ("b_used_s", pa.float64()), ("w_last_clk", pa.float64()), ("b_last_clk", pa.float64()),
    ("duration_s", pa.float64()), ("mate", pa.bool_()), ("has_eval", pa.bool_())])
SAN_SCHEMA = pa.schema([("game_id", pa.string()), ("san", pa.string())])
CHUNK = 250_000
COMMENT_RE = re.compile(r"\{[^}]*\}")
MOVENUM_RE = re.compile(r"\d+\.(\.\.)?")
RESULTS = {"1-0", "0-1", "1/2-1/2", "*"}


def clk_at(text, i):
    """'%clk H:MM:SS' starting at index i -> seconds."""
    j = i + 5
    k = text.find(" ", j)
    if k < 0 or text[k - 1] == "]":
        k = text.find("]", j)
    h, m, s = text[j:k].split(":")
    return int(h) * 3600 + int(m) * 60 + int(s)


def first_plies(text, n=4):
    head = text[:400]
    bare = MOVENUM_RE.sub(" ", COMMENT_RE.sub(" ", head))
    toks = [t for t in bare.split() if t not in RESULTS]
    return " ".join(toks[:n])


def last_san(text):
    tail = text[-200:]
    bare = MOVENUM_RE.sub(" ", COMMENT_RE.sub(" ", tail))
    toks = [t for t in bare.split() if t not in RESULTS and not t.startswith("{") and "}" not in t]
    return toks[-1] if toks else ""


def clock_summary(text, n_ply, tc, result, termination):
    """(base, inc, w_used, b_used, w_last, b_last, duration) with the project's duration rule
    (scripts.opp_stream.duration / scripts.build_extra.game_extras)."""
    nan = float("nan")
    try:
        base_s, inc_s = tc.split("+")
        base, inc = float(base_s), float(inc_s)
    except (AttributeError, ValueError):
        return nan, nan, nan, nan, nan, nan, nan
    if n_ply < 2:
        return base, inc, nan, nan, nan, nan, nan
    i0 = text.find("%clk ")
    i1 = text.find("%clk ", i0 + 5)
    iL = text.rfind("%clk ")
    iL1 = text.rfind("%clk ", 0, iL)
    c0, c1, cL, cL1 = clk_at(text, i0), clk_at(text, i1), clk_at(text, iL), clk_at(text, iL1)
    # last ply index n_ply-1: even = White moved last
    if (n_ply - 1) % 2 == 0:
        w_last, b_last = cL, cL1
    else:
        w_last, b_last = cL1, cL
    nw, nb = (n_ply + 1) // 2, n_ply // 2
    bw, bb = c0 < 0.75 * base, c1 < 0.75 * base
    used_w = c0 - w_last + (0 if bw else inc) * (nw - 1)
    used_b = c1 - b_last + (0 if bb else inc) * (nb - 1)
    if termination == "Time forfeit":
        if result == "0-1":
            used_w += w_last
        elif result == "1-0":
            used_b += b_last
    return base, inc, float(used_w), float(used_b), float(w_last), float(b_last), float(max(used_w, 0) + max(used_b, 0))


def main(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    writers = {}
    bufs = {"games": [], "san": []}
    counts = {"all": 0, "kept_pool": 0, "cohort_san": 0, "noclk_fallback": 0}
    headers, moves = {}, []

    nsan = [0]

    def flush(kind, schema):
        if not bufs[kind]:
            return
        if kind == "san":  # one closed file per chunk, so the engine can start on a month before it finishes
            os.makedirs(os.path.join(out_dir, "san"), exist_ok=True)
            fn = os.path.join(out_dir, "san", f"chunk-{nsan[0]:04d}.parquet")
            pq.write_table(pa.Table.from_pylist(bufs[kind], schema=schema), fn + ".part", compression="zstd")
            os.replace(fn + ".part", fn)
            nsan[0] += 1
            bufs[kind] = []
            return
        if kind not in writers:
            writers[kind] = pq.ParquetWriter(os.path.join(out_dir, f"{kind}.parquet"), schema, compression="zstd")
        writers[kind].write_table(pa.Table.from_pylist(bufs[kind], schema=schema))
        bufs[kind] = []

    def finish():
        counts["all"] += 1
        ev = headers.get("Event", "")
        pool = pool_of(ev)
        if pool not in KEEP_POOLS:
            return
        counts["kept_pool"] += 1
        w, b = headers.get("White", ""), headers.get("Black", "")
        text = " ".join(moves)
        res, term, tc = headers.get("Result"), headers.get("Termination"), headers.get("TimeControl")
        gid = headers.get("Site", "").rsplit("/", 1)[-1]
        coh = in_cohort(w) or in_cohort(b)
        n_clk = text.count("%clk ")
        sans = None
        if coh or n_clk == 0:
            clks, evals, sans = parse_movetext(text)
            n_ply = len(sans)
            if n_clk == 0:
                counts["noclk_fallback"] += 1
        else:
            n_ply = n_clk
        if n_clk == n_ply and n_ply >= 2:
            base, inc, wu, bu, wl, bl, dur = clock_summary(text, n_ply, tc, res, term)
        else:
            nan = float("nan")
            try:
                base, inc = (float(x) for x in tc.split("+"))
            except (AttributeError, ValueError):
                base, inc = nan, nan
            wu = bu = wl = bl = dur = nan
        ls = last_san(text) if n_ply else ""
        bufs["games"].append({
            "game_id": gid, "utc": headers.get("UTCDate", "") + " " + headers.get("UTCTime", ""),
            "white": w, "black": b, "white_elo": to_int(headers.get("WhiteElo")),
            "black_elo": to_int(headers.get("BlackElo")), "result": res, "pool": pool,
            "tournament": "tournament" in ev, "termination": term, "white_title": headers.get("WhiteTitle"),
            "black_title": headers.get("BlackTitle"), "eco": headers.get("ECO"), "opening": headers.get("Opening"),
            "first4": first_plies(text), "n_ply": n_ply, "base_s": base, "inc_s": inc, "w_used_s": wu, "b_used_s": bu,
            "w_last_clk": wl, "b_last_clk": bl, "duration_s": dur, "mate": ls.endswith("#"),
            "has_eval": "%eval" in text})
        if coh:
            counts["cohort_san"] += 1
            bufs["san"].append({"game_id": gid, "san": " ".join(sans)})
        if len(bufs["games"]) >= CHUNK:
            flush("games", SCHEMA)
            flush("san", SAN_SCHEMA)

    for raw in sys.stdin.buffer:
        line = raw.decode("utf-8", "replace").rstrip("\n")
        if line.startswith("["):
            if moves:
                finish()
                headers, moves = {}, []
            m = HEADER_RE.match(line)
            if m:
                headers[m.group(1)] = m.group(2)
        elif line.strip():
            moves.append(line)
    if headers:
        finish()
    flush("games", SCHEMA)
    flush("san", SAN_SCHEMA)
    for w_ in writers.values():
        w_.close()
    with open(os.path.join(out_dir, "counts.txt"), "w") as f:
        f.write(repr(counts) + "\n")
    print(counts, file=sys.stderr)


if __name__ == "__main__":
    main(sys.argv[1])
