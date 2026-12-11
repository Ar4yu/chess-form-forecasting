"""Cross-check the fast regex parser against python-chess on the first 1,000 games of a PGN file.

Usage: zstdcat SAMPLE.zst | head -c 5000000 > /tmp/sample.pgn
       .venv/bin/python -m scripts.crosscheck_parser /tmp/sample.pgn
"""
import io
import sys

import chess.pgn

from src.pgn_stream import HEADER_RE, parse_movetext


def fast_games(text):
    """Yield (headers, movetext) using the same line logic as the stream filter."""
    headers, moves = {}, []
    for line in text.splitlines():
        if line.startswith("["):
            if moves:
                yield headers, " ".join(moves)
                headers, moves = {}, []
            m = HEADER_RE.match(line)
            if m:
                headers[m.group(1)] = m.group(2)
        elif line.strip():
            moves.append(line)
    if headers and moves:
        yield headers, " ".join(moves)


def main(path, n=1000):
    text = open(path, encoding="utf-8", errors="replace").read()
    fast = list(fast_games(text))[:n]
    stream = io.StringIO(text)
    mismatches = {"headers": 0, "n_ply": 0, "clk": 0, "eval": 0}
    for i in range(len(fast)):
        game = chess.pgn.read_game(stream)
        h, movetext = fast[i]
        clks, evals, sans = parse_movetext(movetext)
        if dict(game.headers) != {k: v for k, v in h.items()}:
            # python-chess adds no extra keys for Lichess files; compare the ones we use
            keys = ["White", "Black", "WhiteElo", "BlackElo", "Result", "UTCDate", "UTCTime", "TimeControl"]
            if any(game.headers.get(k) != h.get(k) for k in keys):
                mismatches["headers"] += 1
        nodes = list(game.mainline())
        if len(nodes) != len(sans):
            mismatches["n_ply"] += 1
        ref_clk = [int(nd.clock()) for nd in nodes if nd.clock() is not None]
        if ref_clk != clks:
            mismatches["clk"] += 1
        ref_eval = []
        for nd in nodes:
            ev = nd.eval()
            if ev is None:
                continue
            w = ev.white()
            if w.is_mate():
                # Mate(0) is the final mated position: the side that just delivered mate is winning.
                white_wins = w.mate() > 0 or (w.mate() == 0 and game.headers.get("Result") == "1-0")
                ref_eval.append(100.0 if white_wins else -100.0)
            else:
                ref_eval.append(w.score() / 100)
        if ref_eval != evals:
            mismatches["eval"] += 1
    print(f"games compared: {len(fast)}; mismatches: {mismatches}")


if __name__ == "__main__":
    main(sys.argv[1])
