"""Lichess game accuracy and average centipawn loss (ACPL), ported line by line from Lichess's open-source code.

Sources (copies in references/):
  - lila, modules/analyse/src/main/AccuracyPercent.scala (commit 7245313a): per-move accuracy from the drop in
    win percent, and game accuracy = mean of a volatility-weighted mean and a harmonic mean.
  - scalachess, core/src/main/scala/eval.scala (commit 69dfc60f): WinPercent.fromCentiPawns,
    winningChances with MULTIPLIER = -0.00368208, evaluations capped at +/-1000 centipawns.
  - lila, modules/tree/src/main/eval.scala: the starting position is scored +15 centipawns (legacyInitial).
  - scalalib, lila/src/main/scala/Maths.scala: population standard deviation; harmonic mean uses max(1, v).
  - lila, modules/analyse/src/main/AccuracyCP.scala: ACPL = mean of max(0, eval drop) from the mover's side.

Evaluations here are in pawns from White's point of view (as stored by the stream filter).
"""
import math

INITIAL_CP = 15
CEILING_CP = 1000
MULTIPLIER = -0.00368208


def ceil_cp(cp):
    return max(-CEILING_CP, min(CEILING_CP, cp))


def win_percent(cp):
    """Win chance for White in [0, 100] from a centipawn evaluation."""
    chances = 2 / (1 + math.exp(MULTIPLIER * ceil_cp(cp))) - 1
    return 50 + 50 * max(-1.0, min(1.0, chances))


def move_accuracy(before, after):
    """Accuracy of one move from the mover's win percent before and after it."""
    if after >= before:
        return 100.0
    raw = 103.1668100711649 * math.exp(-0.04354415386753951 * (before - after)) - 3.166924740191411
    return max(0.0, min(100.0, raw + 1))  # +1 is Lichess's "uncertainty bonus"


def _std(xs):
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))


def game_accuracy_cp(cps):
    """cps: centipawn evals (White's view) starting with the initial position, White to move first.

    Returns (white_accuracy, black_accuracy), or None if either side has no scored move.
    """
    wps = [win_percent(c) for c in cps]
    window = max(2, min(8, (len(cps) - 1) // 10))
    windows = [wps[:window]] * max(0, min(window, len(wps)) - 2)
    windows += [wps[i:i + window] for i in range(len(wps) - window + 1)]
    weights = [max(0.5, min(12.0, _std(w))) for w in windows]

    scored = {"white": [], "black": []}
    for i in range(len(wps) - 1):
        prev, nxt = wps[i], wps[i + 1]
        if i % 2 == 0:  # White moved
            scored["white"].append((move_accuracy(prev, nxt), weights[i]))
        else:           # Black moved: White's win percent going up is Black's going down
            scored["black"].append((move_accuracy(nxt, prev), weights[i]))

    result = []
    for side in ("white", "black"):
        pairs = scored[side]
        if not pairs:
            return None
        weighted = sum(a * w for a, w in pairs) / sum(w for _, w in pairs)
        harmonic = len(pairs) / sum(1 / max(1.0, a) for a, _ in pairs)
        result.append((weighted + harmonic) / 2)
    return tuple(result)


def game_acpl_cp(cps):
    """Average centipawn loss per side (White first), from the same eval list. None if a side has no move."""
    losses = {"white": [], "black": []}
    for i in range(len(cps) - 1):
        a, b = ceil_cp(cps[i]), ceil_cp(cps[i + 1])
        if i % 2 == 0:
            losses["white"].append(max(0, a - b))
        else:
            losses["black"].append(max(0, b - a))
    if not losses["white"] or not losses["black"]:
        return None
    return tuple(sum(v) / len(v) for v in (losses["white"], losses["black"]))


def from_pawn_evals(evals):
    """Evals in pawns after each ply (as in the dumps) -> centipawns with the +15 initial position prepended."""
    return [INITIAL_CP] + [round(e * 100) for e in evals]
