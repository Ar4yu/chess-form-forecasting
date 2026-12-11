"""OPP overnight (EXPLORATORY, 2017 dev): stream one raw Lichess month from stdin and keep every game in the study
pools that involves a player in a keep list (all opponents of cohort players in June-July 2017, plus the cohort).

Same parsing and the same game-length estimate as the project (src.pgn_stream, scripts.build_extra.game_extras),
but the clocks are reduced to a duration on the fly, so nothing large is stored and the raw dump never touches disk.

Usage: curl -sS URL | zstdcat | python -m scripts.opp_stream KEEP_FILE OUT_DIR
"""
import math
import os
import sys

import pyarrow as pa
import pyarrow.parquet as pq

from src.pgn_stream import HEADER_RE, KEEP_POOLS, in_cohort, parse_movetext, pool_of, to_int

SCHEMA = pa.schema([
    ("game_id", pa.string()), ("utc", pa.string()), ("white", pa.string()), ("black", pa.string()),
    ("white_elo", pa.int64()), ("black_elo", pa.int64()), ("white_diff", pa.int64()), ("black_diff", pa.int64()),
    ("result", pa.string()), ("pool", pa.string()), ("tournament", pa.bool_()), ("termination", pa.string()),
    ("white_title", pa.string()), ("black_title", pa.string()), ("n_ply", pa.int64()),
    ("base_s", pa.float64()), ("inc_s", pa.float64()), ("duration_s", pa.float64())])
CHUNK = 200_000


def duration(clks, tc, result, termination):
    """scripts.build_extra.game_extras for one game: (base, inc, duration or nan)."""
    try:
        base_s, inc_s = tc.split("+")
        base, inc = float(base_s), float(inc_s)
    except (AttributeError, ValueError):
        return math.nan, math.nan, math.nan
    if len(clks) < 2:
        return base, inc, math.nan
    w, b = clks[0::2], clks[1::2]
    bw, bb = w[0] < 0.75 * base, b[0] < 0.75 * base
    used_w = w[0] - w[-1] + (0 if bw else inc) * (len(w) - 1)
    used_b = b[0] - b[-1] + (0 if bb else inc) * (len(b) - 1)
    if termination == "Time forfeit":
        if result == "0-1":
            used_w += w[-1]
        elif result == "1-0":
            used_b += b[-1]
    return base, inc, float(max(used_w, 0) + max(used_b, 0))


def main(keep_file, out_dir):
    keep = set(x.strip().lower() for x in open(keep_file) if x.strip())
    os.makedirs(out_dir, exist_ok=True)
    writer, buf = None, []
    counts = {"all": 0, "kept_pool": 0, "kept": 0}
    headers, moves = {}, []

    def flush():
        nonlocal writer, buf
        if not buf:
            return
        if writer is None:
            writer = pq.ParquetWriter(os.path.join(out_dir, "games.parquet"), SCHEMA, compression="zstd")
        writer.write_table(pa.Table.from_pylist(buf, schema=SCHEMA))
        buf = []

    def finish():
        counts["all"] += 1
        ev = headers.get("Event", "")
        pool = pool_of(ev)
        if pool not in KEEP_POOLS:
            return
        counts["kept_pool"] += 1
        w, b = headers.get("White", ""), headers.get("Black", "")
        if not (w.lower() in keep or b.lower() in keep or in_cohort(w) or in_cohort(b)):
            return
        clks, _, sans = parse_movetext(" ".join(moves))
        res, term = headers.get("Result"), headers.get("Termination")
        base, inc, dur = duration(clks, headers.get("TimeControl"), res, term)
        buf.append({"game_id": headers.get("Site", "").rsplit("/", 1)[-1],
                    "utc": headers.get("UTCDate", "") + " " + headers.get("UTCTime", ""),
                    "white": w, "black": b, "white_elo": to_int(headers.get("WhiteElo")),
                    "black_elo": to_int(headers.get("BlackElo")), "white_diff": to_int(headers.get("WhiteRatingDiff")),
                    "black_diff": to_int(headers.get("BlackRatingDiff")), "result": res, "pool": pool,
                    "tournament": "tournament" in ev, "termination": term, "white_title": headers.get("WhiteTitle"),
                    "black_title": headers.get("BlackTitle"), "n_ply": len(sans), "base_s": base, "inc_s": inc,
                    "duration_s": dur})
        counts["kept"] += 1
        if len(buf) >= CHUNK:
            flush()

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
    flush()
    if writer is not None:
        writer.close()
    with open(os.path.join(out_dir, "counts.txt"), "w") as f:
        f.write(repr(counts) + "\n")
    print(counts, file=sys.stderr)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
