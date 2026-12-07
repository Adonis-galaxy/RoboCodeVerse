#!/usr/bin/env bash
# Evaluator v6 on one generated battery: which delivered assets are operable, structurally plausible, verified.
#
#   bash robocodeverse/evaluator/evaluate_pool.sh <generation out dir> <arm> [workers]
#
# Steps (the paper's order, Sec. 3.4 and supp. "Evaluator"):
#   1. eval/bench/sim_audit.py   export every run's delivered package to MuJoCo and audit it
#   2. eval/bench/op_spec.py     an LLM (gemini-4-argon) writes, per asset, how a person operates each joint and which
#                                part must be opened first; the generator's own declarations are not used
#   3. rounds_v6.py              every round of every run: simulator checks, the strict parallel-jaw suite and the
#                                portfolio of interaction strategies (spec order first), and the structure guard against
#                                round 0 (one LLM call decides which collision-geometry edits a real product would not have)
#   4. analysis_v6.py            delivered-round and any-round rates
# verified = operable (simready_any: every task completed by at least one strategy) AND plausible (no edit judged
# unrealistic) AND no evaluator error.
#
# Output in <generation out dir>/eval/: list/, spec/, rounds/rounds.jsonl (one row per round), rounds/rounds_runs.json,
# rounds/pkgs/<label>_<prompt>_<runkey>_r<NN>/ (MuJoCo packages), rounds/analysis.json, delivered.jsonl (one row per
# delivered asset with its verified flag) and pkgs.txt (delivered packages, the input of policy/prepare_data.sh).
#
# Bit-exact v6: the paper's evaluator ran on a harness whose sim/ differs from harness/ in three small places (a mimic
# follower unload, a degenerate-collision fallback, a mesh-dir cleanup).  To reproduce its verdicts exactly, evaluate
# from a second checkout with `git apply robocodeverse/evaluator/eval_v6_exact.patch`.
#
# Model overrides (environment; unset = the paper's): RCV_OP_SPEC_MODEL (step 2, default gemini:gemini-4-argon),
# RCV_OP_SPEC_FALLBACK (step 2 when that call fails, default gemini:gemini-3.7-flash), RCV_STRUCTURE_JUDGES (step 3,
# comma list tried in order, default gemini:gemini-3.1-pro-preview,gemini:gemini-3.7-flash).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
[ $# -ge 2 ] || { sed -n '2,4p' "$0"; exit 2; }
G=$(realpath "$1"); ARM=$2; WK=${3:-12}
D=$G/eval; NAME=$(basename "$G")
mkdir -p "$D/rounds"
export C3D_RENDER_GPU=${C3D_RENDER_GPU:-off} OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH=$ROOT/harness${PYTHONPATH:+:$PYTHONPATH}
cd "$ROOT/eval"
python bench/sim_audit.py "$G" --modes adjacent --out "$D/list" --workers "$WK"
python -m bench.op_spec "$D/list" --out "$D/spec" --model "${RCV_OP_SPEC_MODEL:-gemini:gemini-4-argon}" \
  --fallback-model "${RCV_OP_SPEC_FALLBACK:-gemini:gemini-3.7-flash}" --workers 8
cd "$ROOT"
python robocodeverse/evaluator/rounds_v6.py --out "$D/rounds/rounds.jsonl" --spec-dir "$D/spec" --workers "$WK" \
  "$NAME|$G/results.jsonl|^$ARM|$ROOT/eval"
python robocodeverse/evaluator/analysis_v6.py "$D/rounds/rounds.jsonl" --out "$D/rounds/analysis.json"
python - "$D" <<'PY'
import hashlib, json, sys
from pathlib import Path
D = Path(sys.argv[1]); K = D / "rounds"
key = lambda run: hashlib.sha1(str(Path(run).resolve()).encode()).hexdigest()[:16]   # = rounds_v6.key
rows = {(r["run"], r["round"]): r for r in map(json.loads, open(K / "rounds.jsonl"))}
out, pk = [], []
for m in json.loads((K / "rounds_runs.json").read_text()):
    d = m.get("delivered")
    r = rows.get((m["run"], d)) if d is not None else None
    if r is None:
        continue
    pkg = K / "pkgs" / f"{m['label']}_{m['prompt']}_{key(m['run'])}_r{d:02d}"
    ok = not r.get("error")
    operable = bool(ok and r.get("simready_any"))
    plausible = bool(ok and not (r.get("structure") or {}).get("unrealistic"))
    out.append({"prompt": m["prompt"], "run": m["run"], "round": d, "pkg": str(pkg), "operable": operable,
                "plausible": plausible, "verified": operable and plausible})
    if (pkg / "model.xml").is_file():
        pk.append(str(pkg))
(D / "delivered.jsonl").write_text("".join(json.dumps(x) + "\n" for x in out))
(D / "pkgs.txt").write_text("\n".join(pk) + "\n")
n = len(out)
print(f"{n} delivered, {sum(x['verified'] for x in out)} verified ({100 * sum(x['verified'] for x in out) / max(n, 1):.1f} %)")
PY
