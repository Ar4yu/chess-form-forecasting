#!/bin/bash
# Stream one Lichess month (or a byte range of it), filter it, and write Parquet.
# Never saves the .zst or the PGN. Skips a month that is already done.
# Usage: scripts/fetch_month.sh 2017-04            (whole month)
#        scripts/fetch_month.sh 2026-10 0-2999999999  (byte range; used for the bot placebo)
set -e
# pipefail: a failed curl or zstdcat fails the month instead of writing a truncated one.
set -o pipefail
cd "$(dirname "$0")/.."
MONTH="$1"
RANGE="$2"
TAG="$MONTH"
[ -n "$RANGE" ] && TAG="$MONTH-part"
OUT="data/months/month=$TAG"
[ -f "$OUT/DONE" ] && { echo "$TAG already done"; exit 0; }

# Disk guard: stop if free space is under 10 GB (overnight rule, 9 Nov).
FREE_GB=$(df -g ~ | awk 'NR==2 {print $4}')
[ "$FREE_GB" -lt 10 ] && { echo "Only ${FREE_GB} GB free; stopping"; exit 1; }

rm -rf "$OUT.tmp" && mkdir -p "$OUT.tmp"
URL="https://database.lichess.org/standard/lichess_db_standard_rated_$MONTH.pgn.zst"
if [ -n "$RANGE" ]; then
  curl -sS --retry 5 -r "$RANGE" "$URL" | zstdcat 2>/dev/null | .venv/bin/python -m src.pgn_stream "$OUT.tmp/" || true
else
  # no --retry here: a retried download would restart the body mid-stream and corrupt the parse
  curl -sS "$URL" | zstdcat | .venv/bin/python -m src.pgn_stream "$OUT.tmp/"
fi
rm -rf "$OUT" && mv "$OUT.tmp" "$OUT" && date > "$OUT/DONE"
echo "$TAG done"
