"""One line of provenance for every table and figure: the command, the seed and the git commit it ran at."""
import os
import subprocess
import sys
from datetime import datetime


def git_hash():
    try:
        h = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True).stdout.strip()
        return h + ("+uncommitted" if dirty else "")
    except OSError:
        return "unknown"


def stamp(seed=0):
    cmd = f"python -m {sys.argv[0].replace(os.sep, '.').removesuffix('.py')}"
    args = " ".join(sys.argv[1:])
    return (f"_Provenance: `{cmd}{' ' + args if args else ''}`, seed {seed}, git {git_hash()}, "
            f"run {datetime.now():%Y-%m-%d %H:%M}._")
