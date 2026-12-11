"""REP overnight, part B (EXPLORATORY, 2017 dev): Stockfish accuracy for every game of a sample of cohort players.

Every position of every game is evaluated by our own Stockfish (one evaluation source, even where the dump carries
Lichess's %eval), single thread, 16 MB hash, a fixed node budget per position (NODES). The engine is driven over raw
UCI ("position startpos moves ..." + "go nodes N"), which is several times faster than python-chess's analyse().
Each game's per-side accuracy and ACPL use src.accuracy (Lichess's formulas, ported in November).

Work list: data/rep/engine/todo.parquet (game_id, san), in the order to evaluate (player by player, so a partial run
gives complete histories for the players it reached). Results are appended in chunks to
data/rep/engine/out/part-*.parquet, and a restart skips games already done.

Usage: python -m scripts.rep_engine bench N            # time N games with 1 worker
       python -m scripts.rep_engine run WORKERS        # evaluate the todo list
       python -m scripts.rep_engine live WORKERS       # evaluate data/rep/engine/select.parquet games as the month
                                                       # streams write their SAN chunks (tier 1 first)
"""
import glob
import os
import subprocess
import sys
import time
from multiprocessing import Pool

import chess
import pandas as pd

from src.accuracy import CEILING_CP, INITIAL_CP, game_accuracy_cp, game_acpl_cp

NODES = int(os.environ.get("REP_NODES", "10000"))
SF = "/opt/homebrew/bin/stockfish"
WT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ED = os.path.join(WT, "data", "rep", "engine")
MATE_CP = CEILING_CP  # mate scores are capped at the accuracy formula's ceiling (+/-1000 cp)

_p = None


def _start():
    global _p
    _p = subprocess.Popen([SF], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    _send("uci")
    _wait("uciok")
    _send("setoption name Threads value 1")
    _send("setoption name Hash value 16")
    _send("isready")
    _wait("readyok")


def _send(s):
    _p.stdin.write(s + "\n")


def _wait(token):
    while True:
        line = _p.stdout.readline()
        if line.startswith(token):
            return line


def _eval(moves_uci):
    """Centipawns from White's view of the position after moves_uci."""
    _send("position startpos moves " + " ".join(moves_uci) if moves_uci else "position startpos")
    _send(f"go nodes {NODES}")
    score = None
    while True:
        line = _p.stdout.readline()
        if line.startswith("info") and " score " in line:
            score = line
        elif line.startswith("bestmove"):
            break
    toks = score.split()
    i = toks.index("score")
    kind, val = toks[i + 1], int(toks[i + 2])
    cp = val if kind == "cp" else (MATE_CP if val > 0 else -MATE_CP)
    stm_white = len(moves_uci) % 2 == 0
    return cp if stm_white else -cp


def evaluate(args):
    gid, san = args
    board = chess.Board()
    ucis, cps = [], [INITIAL_CP]
    try:
        for s in san.split():
            s = s.rstrip("?!")  # annotation glyphs in games already analysed on Lichess ("Nf3?!", "Qb2??")
            mv = board.parse_san(s)
            board.push(mv)
            ucis.append(mv.uci())
            if board.is_checkmate():
                cps.append(-MATE_CP if board.turn == chess.WHITE else MATE_CP)
            elif board.is_stalemate() or board.is_insufficient_material():
                cps.append(0)
            else:
                cps.append(_eval(ucis))
    except Exception as e:  # illegal SAN etc.: record and move on
        return {"game_id": gid, "n_eval": len(cps) - 1, "acc_w": None, "acc_b": None, "acpl_w": None,
                "acpl_b": None, "err": str(e)[:80]}
    acc = game_accuracy_cp(cps) if len(cps) >= 3 else None
    acpl = game_acpl_cp(cps) if len(cps) >= 3 else None
    return {"game_id": gid, "n_eval": len(cps) - 1, "acc_w": acc[0] if acc else None, "acc_b": acc[1] if acc else None,
            "acpl_w": acpl[0] if acpl else None, "acpl_b": acpl[1] if acpl else None, "err": None}


def done_ids():
    fs = sorted(glob.glob(os.path.join(ED, "out", "part-*.parquet")))
    if not fs:
        return set(), 0
    d = pd.concat([pd.read_parquet(f, columns=["game_id", "err"]) for f in fs])
    return set(d.loc[d["err"].isna(), "game_id"]), len(fs)  # games that failed are redone


def run(workers):
    os.makedirs(os.path.join(ED, "out"), exist_ok=True)
    todo = pd.read_parquet(os.path.join(ED, "todo.parquet"))
    done, nparts = done_ids()
    todo = todo[~todo["game_id"].isin(done)]
    print(f"{time.strftime('%H:%M:%S')} todo {len(todo):,} games (already done {len(done):,}), {NODES:,} nodes, "
          f"{workers} workers", flush=True)
    t0, buf, n = time.time(), [], 0
    with Pool(workers, initializer=_start) as pool:
        for r in pool.imap(evaluate, zip(todo["game_id"], todo["san"]), chunksize=8):
            buf.append(r)
            n += 1
            if len(buf) >= 2000:
                pd.DataFrame(buf).to_parquet(os.path.join(ED, "out", f"part-{nparts:05d}.parquet"), index=False)
                nparts += 1
                buf = []
                el = time.time() - t0
                print(f"{time.strftime('%H:%M:%S')} {n:,} games, {el:.0f} s, {n / el * 3600:,.0f} games/h", flush=True)
    if buf:
        pd.DataFrame(buf).to_parquet(os.path.join(ED, "out", f"part-{nparts:05d}.parquet"), index=False)
    print(f"{time.strftime('%H:%M:%S')} finished {n:,} games in {time.time() - t0:.0f} s", flush=True)


def _san_chunks():
    base = os.path.join(WT, "data", "rep", "stream")
    out = []
    for m in ["2017-08", "2017-09", "2017-10", "2017-11", "2017-12"]:
        for d in (f"month={m}", f"month={m}.tmp"):
            out += [(m, f) for f in sorted(glob.glob(os.path.join(base, d, "san", "chunk-*.parquet")))]
    return out


def live(workers, batch=3000):
    """Feed the pool from SAN chunk files as they appear. Order: lowest tier first, then month. A chunk file is
    identified by (month, chunk number) so the .tmp -> final rename does not re-read it."""
    os.makedirs(os.path.join(ED, "out"), exist_ok=True)
    sel = pd.read_parquet(os.path.join(ED, "select.parquet")).set_index("game_id")["tier"]
    done, nparts = done_ids()
    seen, pending = set(), {}  # pending: game_id -> (tier, month, san)
    t0, n = time.time(), 0
    idle_since = None
    print(f"{time.strftime('%H:%M:%S')} live: {len(sel):,} selected, {len(done):,} already done, {NODES:,} nodes, "
          f"{workers} workers", flush=True)
    with Pool(workers, initializer=_start) as pool:
        while True:
            for m, f in _san_chunks():
                key = (m, os.path.basename(f))
                if key in seen:
                    continue
                try:
                    c = pd.read_parquet(f)
                except Exception:
                    continue  # renamed under us; next pass finds it in the final folder
                seen.add(key)
                c = c[c["game_id"].isin(sel.index) & ~c["game_id"].isin(done)]
                for g, x in zip(c["game_id"], c["san"]):
                    pending[g] = (int(sel[g]), m, x)
            streams_done = all(os.path.exists(os.path.join(WT, "data", "rep", "stream", f"month={m}", "DONE"))
                               for m in ["2017-08", "2017-09", "2017-10", "2017-11", "2017-12"])
            if not pending:
                if streams_done:
                    break
                if idle_since is None:
                    idle_since = time.time()
                time.sleep(20)
                continue
            idle_since = None
            order = sorted(pending, key=lambda g: (pending[g][0], pending[g][1]))[:batch]
            res = pool.map(evaluate, [(g, pending[g][2]) for g in order], chunksize=4)
            pd.DataFrame(res).assign(tier=[pending[g][0] for g in order], month=[pending[g][1] for g in order]) \
                .to_parquet(os.path.join(ED, "out", f"part-{nparts:05d}.parquet"), index=False)
            nparts += 1
            for g in order:
                done.add(g)
                del pending[g]
            n += len(order)
            el = time.time() - t0
            print(f"{time.strftime('%H:%M:%S')} {n:,} games ({len(done):,} total), pending {len(pending):,}, "
                  f"{n / el * 3600:,.0f} games/h", flush=True)
    print(f"{time.strftime('%H:%M:%S')} live finished: {len(done):,} games", flush=True)


def bench(n):
    data_root = os.environ.get("ML4TS_DATA_ROOT", os.path.join(WT, "data"))
    s = pd.read_parquet(os.path.join(data_root, "months", "month=2017-06", "san.parquet"))
    s = s.head(n)
    _start()
    t0 = time.time()
    out = [evaluate((g, x)) for g, x in zip(s["game_id"], s["san"])]
    el = time.time() - t0
    plies = sum(o["n_eval"] for o in out)
    print(f"{n} games, {plies} plies, {el:.1f} s: {n / el * 3600:,.0f} games/h/worker, {plies / el:.0f} plies/s; "
          f"nodes {NODES}")
    print(pd.DataFrame(out).describe().to_string())


if __name__ == "__main__":
    if sys.argv[1] == "bench":
        bench(int(sys.argv[2]))
    elif sys.argv[1] == "run":
        run(int(sys.argv[2]))
    elif sys.argv[1] == "live":
        live(int(sys.argv[2]))
