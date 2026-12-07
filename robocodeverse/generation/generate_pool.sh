#!/usr/bin/env bash
# Generate one description battery with the simulator in the loop (the settings of every pool run in the paper).
#
#   bash robocodeverse/generation/generate_pool.sh <battery.yaml> <arm> <out dir> [parallel] [planner]
#     arm      harness:gemini-cli:gemini-4-argon | harness:gemini-cli:gemini-3.8-flash | harness:gemini-cli:gemini-3.7-flash
#     planner  kitchen pool: gemini:gemini-3.7-flash (the default); general pool + controlled campaign: gemini:gemini-3.8-flash
#
# Paper settings: in-loop judge and final judge gemini-4-argon, at most 6 rounds / 180 minutes, the seven C3D_SIM_*
# switches below.  Kitchen pool: each description of robocodeverse/prompts/kitchen/*_b<k>_<coder>.yaml is coded by the
# model named in the file (sha1(id) mod 4 assigns the coder).  General pool: robocodeverse/prompts/general/*.yaml with
# gemini-4-argon (b4e/b4g were coded by gemini-4-hydrogen and b4f/b4h by gemini-4-carbon; see the asset manifest).
#
# Output: <out>/results.jsonl (one row per description) and <out>/cells/<prompt>/<arm>/run/ (one run per asset: a git
# commit of the program per round, plan.json, physics.json, record.json, rounds/r*.json, deliverable/).
# Resumable: re-running retries only provider failures.  Needs GEMINI_API_KEYS (or GEMINI_API_KEY) in the environment;
# keys are never read from this repository.
#
# Overrides (environment; unset = the paper's settings): RCV_JUDGE (in-loop and final judge, default
# gemini:gemini-4-argon), RCV_ROUNDS (6), RCV_MAX_MINUTES (180).  The harness's own role defaults also apply here:
# C3D_DEFAULT_PLANNER (planner and physics declaration when no [planner] is given) and C3D_DEFAULT_JUDGE (the in-loop
# structure guard of C3D_SIM_REALISM, default gemini:gemini-3.1-pro-preview), e.g. to run every call on one model.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
[ $# -ge 3 ] || { sed -n '2,6p' "$0"; exit 2; }
BAT=$(realpath "$1"); ARM=$2; OUT=$(realpath -m "$3"); PAR=${4:-8}; PLANNER=${5:-}
[ -n "${GEMINI_API_KEYS:-${GEMINI_API_KEY:-}}" ] || { echo "set GEMINI_API_KEYS or GEMINI_API_KEY" >&2; exit 2; }
export C3D_RENDER_GPU=${C3D_RENDER_GPU:-off} C3D_SIM_GATE=1 C3D_SIM_GRIPPER=1 C3D_SIM_PICK_MARGIN=0.1 C3D_SIM_UNTIL_PASS=1 \
       C3D_SIM_PHYSICS=1 C3D_SIM_REALISM=1 C3D_SIM_COVERAGE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
# gemini-cli 0.57.0 gives up on a response after 60 s of waiting for headers; Gemini 4 often thinks longer.  The paper's
# runs used a copy with a 10-minute timeout (patch_gemini_cli.sh); point the harness at it if you made one.
[ -n "${RCV_GEMINI_CLI:-}" ] && export C3D_BINARIES__GEMINI_CLI=$RCV_GEMINI_CLI
mkdir -p "$OUT"
total=$(grep -c '^- id:' "$BAT")
JUDGE=${RCV_JUDGE:-gemini:gemini-4-argon}
args=(--prompts "$BAT" --arms "$ARM" --loop-judge "$JUDGE" --judge "$JUDGE"
      --rounds "${RCV_ROUNDS:-6}" --max-minutes "${RCV_MAX_MINUTES:-180}" --parallel "$PAR" --wait-for-provider 60
      --out "$OUT")
[ -n "$PLANNER" ] && args+=(--planner "$PLANNER")
missing() {
  python3 - "$OUT/results.jsonl" "$total" <<'PY'
import json, sys
rows = {}
try:
    for l in open(sys.argv[1]):
        if l.strip():
            r = json.loads(l); rows[r["prompt_id"]] = r["status"]
except FileNotFoundError:
    pass
print(sum(s in ("infra_failed", "error") for s in rows.values()) + (int(sys.argv[2]) - len(rows)))
PY
}
cd "$ROOT/eval"
python bench/compare_backends.py "${args[@]}"
for pass in 1 2 3 4 5 6 7 8; do
  n=$(missing); echo "provider failures / missing: $n"
  [ "$n" = 0 ] && break
  sleep 1800
  python bench/compare_backends.py "${args[@]}" --redo-status infra_failed,error
done
