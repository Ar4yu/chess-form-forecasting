"""Check src/accuracy.py against the expected values in Lichess's own unit tests
(lila modules/analyse/src/test/AccuracyPercentTest.scala, copy in references/).

Usage: .venv/bin/python -m scripts.test_accuracy
"""
from src.accuracy import INITIAL_CP, game_accuracy_cp

CASES = [  # (name, cps after each ply, expected white, tol, expected black, tol)
    ("two good moves", [15, 15], 100, 1, 100, 1),
    ("white blunders on first move", [-900, -900], 10, 5, 100, 1),
    ("black blunders on first move", [15, 900], 100, 1, 10, 5),
    ("both blunder on first move", [-900, 0], 10, 5, 10, 5),
    ("20 perfect moves", [15] * 20, 100, 1, 100, 1),
    ("20 perfect moves and a white blunder", [15] * 20 + [-900], 50, 5, 100, 1),
    ("21 perfect moves and a black blunder", [15] * 21 + [900], 100, 1, 50, 5),
    ("5 average moves (65 cpl) each", [-50, 15] * 5, 76, 8, 76, 8),
    ("50 average moves (65 cpl) each", [-50, 15] * 50, 76, 8, 76, 8),
    ("50 mediocre moves (150 cpl) each", [-135, 15] * 50, 54, 8, 54, 8),
    ("50 terrible moves (500 cpl) each", [-435, 15] * 50, 20, 8, 20, 8),
]


def main():
    assert game_accuracy_cp([INITIAL_CP]) is None, "empty game"
    assert game_accuracy_cp([INITIAL_CP, 15]) is None, "single move"
    failures = 0
    for name, cps, ew, tw, eb, tb in CASES:
        w, b = game_accuracy_cp([INITIAL_CP] + cps)
        ok = abs(w - ew) <= tw and abs(b - eb) <= tb
        failures += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {name}: white {w:.1f} (want {ew}±{tw}), black {b:.1f} (want {eb}±{tb})")
    print(f"{len(CASES) + 2 - failures}/{len(CASES) + 2} Lichess test cases pass")


if __name__ == "__main__":
    main()
