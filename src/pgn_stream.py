"""Stream-filter a Lichess PGN dump read from stdin.

Reads decompressed PGN text line by line, keeps only the games we need,
and writes them to Parquet. It never holds the whole month in memory or on disk.

Kept:
  games  - cohort games: either player's username hash falls in the cohort bucket
  bots   - every game with a BOT-titled player (placebo)
  san    - the move text for a deterministic 5% subsample of cohort games (for Stockfish later)
"""
import hashlib
import re
import sys

import pyarrow as pa
import pyarrow.parquet as pq

# Cohort rule: a player is in the cohort if sha1(lowercase username) mod K == 0.
# Deterministic, uses no information about the future.
COHORT_K = 40
# Movetext subsample for engine analysis: sha1(game id) mod SAN_K == 0.
SAN_K = 20
# "Standard" appears from Nov 2017: Lichess's 8-25 minute pool, labelled "Standard" in those dumps
# (src/data.py maps it; see DECISIONS.md).
KEEP_POOLS = {"Bullet", "Blitz", "Rapid", "Classical", "Standard"}

HEADER_RE = re.compile(r'^\[(\w+) "(.*)"\]$')
CLK_RE = re.compile(r"%clk (\d+):(\d+):(\d+)")
EVAL_RE = re.compile(r"%eval (#?-?\d+(?:\.\d+)?)")
# Strip comments, move numbers and the result to count plies and keep plain SAN.
COMMENT_RE = re.compile(r"\{[^}]*\}")
MOVENUM_RE = re.compile(r"\d+\.(\.\.)?")
RESULT_TOKENS = {"1-0", "0-1", "1/2-1/2", "*"}

_bucket_cache = {}


def in_cohort(name):
    """True if this username is in the fixed hash bucket."""
    hit = _bucket_cache.get(name)
    if hit is None:
        h = int(hashlib.sha1(name.lower().encode()).hexdigest()[:8], 16)
        hit = (h % COHORT_K) == 0
        _bucket_cache[name] = hit
    return hit


def san_sampled(game_id):
    h = int(hashlib.sha1(game_id.encode()).hexdigest()[:8], 16)
    return (h % SAN_K) == 0


def pool_of(event):
    """'Rated Blitz game' / 'Rated Blitz tournament https://...' -> 'Blitz'."""
    parts = event.split()
    return parts[1] if len(parts) > 1 else ""


def eval_to_float(tok):
    """Engine eval in pawns from White's view. Mate is stored as +/-100 so it stays numeric."""
    if tok.startswith("#"):
        return 100.0 if not tok.startswith("#-") else -100.0
    return float(tok)


def parse_movetext(text):
    clks = [int(h) * 3600 + int(m) * 60 + int(s) for h, m, s in CLK_RE.findall(text)]
    evals = [eval_to_float(t) for t in EVAL_RE.findall(text)]
    bare = MOVENUM_RE.sub(" ", COMMENT_RE.sub(" ", text))
    sans = [t for t in bare.split() if t not in RESULT_TOKENS]
    return clks, evals, sans


def to_int(x):
    try:
        return int(x)
    except (TypeError, ValueError):
        return None


def game_row(h, clks, evals, n_ply):
    return {
        "game_id": h.get("Site", "").rsplit("/", 1)[-1],
        "utc": h.get("UTCDate", "") + " " + h.get("UTCTime", ""),
        "white": h.get("White"),
        "black": h.get("Black"),
        "white_elo": to_int(h.get("WhiteElo")),
        "black_elo": to_int(h.get("BlackElo")),
        "white_diff": to_int(h.get("WhiteRatingDiff")),
        "black_diff": to_int(h.get("BlackRatingDiff")),
        "result": h.get("Result"),
        "pool": pool_of(h.get("Event", "")),
        "tournament": "tournament" in h.get("Event", ""),
        "time_control": h.get("TimeControl"),
        "termination": h.get("Termination"),
        "white_title": h.get("WhiteTitle"),
        "black_title": h.get("BlackTitle"),
        "n_ply": n_ply,
        "has_clk": len(clks) > 0,
        "has_eval": len(evals) > 0,
        "clk": clks if clks else None,
        "eval": evals if evals else None,
    }


GAME_SCHEMA = pa.schema([
    ("game_id", pa.string()), ("utc", pa.string()), ("white", pa.string()), ("black", pa.string()),
    ("white_elo", pa.int64()), ("black_elo", pa.int64()), ("white_diff", pa.int64()), ("black_diff", pa.int64()),
    ("result", pa.string()), ("pool", pa.string()), ("tournament", pa.bool_()), ("time_control", pa.string()),
    ("termination", pa.string()), ("white_title", pa.string()), ("black_title", pa.string()), ("n_ply", pa.int64()),
    ("has_clk", pa.bool_()), ("has_eval", pa.bool_()), ("clk", pa.list_(pa.int64())), ("eval", pa.list_(pa.float64()))])
SAN_SCHEMA = pa.schema([("game_id", pa.string()), ("san", pa.string())])
CHUNK = 100_000


class ChunkWriter:
    """Collects rows and writes them to Parquet every CHUNK rows, so memory stays small even for a 2026 month
    (millions of kept games). The file is only created if at least one row arrives."""

    def __init__(self, path, schema):
        self.path, self.schema, self.rows, self.writer, self.n = path, schema, [], None, 0

    def append(self, row):
        self.rows.append(row)
        if len(self.rows) >= CHUNK:
            self.flush()

    def flush(self):
        if not self.rows:
            return
        if self.writer is None:
            self.writer = pq.ParquetWriter(self.path, self.schema, compression="zstd")
        self.writer.write_table(pa.Table.from_pylist(self.rows, schema=self.schema))
        self.n += len(self.rows)
        self.rows = []

    def close(self):
        self.flush()
        if self.writer is not None:
            self.writer.close()

    def __len__(self):
        return self.n + len(self.rows)


def main(out_prefix):
    games = ChunkWriter(out_prefix + "games.parquet", GAME_SCHEMA)
    bots = ChunkWriter(out_prefix + "bots.parquet", GAME_SCHEMA)
    san = ChunkWriter(out_prefix + "san.parquet", SAN_SCHEMA)
    counts = {"all": 0, "kept_pool": 0}
    pool_counts = {}
    headers, moves = {}, []

    def finish():
        counts["all"] += 1
        pool = pool_of(headers.get("Event", ""))
        pool_counts[pool] = pool_counts.get(pool, 0) + 1
        if pool not in KEEP_POOLS:
            return
        counts["kept_pool"] += 1
        w, b = headers.get("White", ""), headers.get("Black", "")
        is_bot = headers.get("WhiteTitle") == "BOT" or headers.get("BlackTitle") == "BOT"
        cohort = in_cohort(w) or in_cohort(b)
        if not (is_bot or cohort):
            return
        clks, evals, sans = parse_movetext(" ".join(moves))
        row = game_row(headers, clks, evals, len(sans))
        if is_bot:
            bots.append(row)
        if cohort:
            games.append(row)
            if san_sampled(row["game_id"]):
                san.append({"game_id": row["game_id"], "san": " ".join(sans)})

    for raw in sys.stdin.buffer:
        line = raw.decode("utf-8", "replace").rstrip("\n")
        if line.startswith("["):
            if moves:  # a header after movetext means the previous game ended
                finish()
                headers, moves = {}, []
            m = HEADER_RE.match(line)
            if m:
                headers[m.group(1)] = m.group(2)
        elif line.strip():
            moves.append(line)
    if headers:
        finish()

    for w in (games, bots, san):
        w.close()
    distinct_players = len(_bucket_cache)
    cohort_players = sum(_bucket_cache.values())
    summary = {**counts, "distinct_players": distinct_players, "cohort_players": cohort_players,
               "cohort_games": len(games), "bot_games": len(bots), "san_games": len(san),
               "pools": pool_counts}
    with open(out_prefix + "counts.txt", "w") as f:
        f.write(repr(summary) + "\n")
    print(summary, file=sys.stderr)


if __name__ == "__main__":
    main(sys.argv[1])
