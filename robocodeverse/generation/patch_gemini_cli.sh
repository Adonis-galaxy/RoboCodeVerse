#!/usr/bin/env bash
# Make a copy of an installed @google/gemini-cli 0.57.0 whose response-header and body timeouts are 10 minutes instead
# of 60 s / 300 s, as used for every generation run in the paper.
#
#   bash robocodeverse/generation/patch_gemini_cli.sh <installed gemini-cli package dir> <copy dir>
#   export RCV_GEMINI_CLI=<copy dir>/bundle/gemini.js      # generate_pool.sh passes it to the harness
#
# Why: the Gemini API sends response headers only when the first chunk is ready, i.e. after the model has finished
# thinking (measured 77-232 s for Gemini 4 Argon and 3.8 Flash on coding requests).  gemini-cli's global undici
# dispatcher gives up after 60 s ("fetch failed sending request"), retries, and after ~10 failures ends the turn.
set -euo pipefail
[ $# -eq 2 ] || { sed -n '2,6p' "$0"; exit 2; }
SRC=$(realpath "$1"); DST=$(realpath -m "$2")
grep -q '"version": "0.57.0"' "$SRC/package.json" || echo "warning: patch written for gemini-cli 0.57.0" >&2
cp -a "$SRC" "$DST"
n=0
while IFS= read -r f; do
  sed -i -e 's/var defaultHeadersTimeout = 6e4;/var defaultHeadersTimeout = 6e5;/' \
         -e 's/var defaultBodyTimeout = 3e5;/var defaultBodyTimeout = 6e5;/' "$f"
  n=$((n + 1))
done < <(grep -rl 'var defaultHeadersTimeout = 6e4;' "$DST/bundle")
echo "patched $n bundle chunk(s) in $DST"
