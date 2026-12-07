#!/usr/bin/env bash
# Simulator supervision for the point-cloud policy (paper Sec. 3.5, supp. "Policy"): grasp labels, the side that faces
# the camera, self-opening joints left out, nested parts pre-opened, rendered partial point clouds with flow / grasp /
# pose targets.  CPU only.
#
#   bash robocodeverse/policy/prepare_data.sh <pkgs.txt> <work dir> [workers]
#     pkgs.txt   one MuJoCo package dir per line (model.xml, robot_sim.urdf, meshes/): evaluator/evaluate_pool.sh writes
#                it, or list the sim/ folders of the released assets.  Every delivered asset is used, verified or not.
#
# Output in <work dir>: train.npz.txt (the training list: assets that yield data), jaw_data/ (one npz per asset),
# jaw_pose/ (grasp-pose targets), and the intermediate grasp_labels*/, fronts.jsonl, exclude.jsonl, preopen.jsonl.
# Asset ids are sha1(absolute package path)[:16]: keep the packages where they are between this step and training.
# Resumable per step (a step whose output exists is skipped).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
PD=$ROOT/robocodeverse/policy
[ $# -ge 2 ] || { sed -n '6,8p' "$0"; exit 2; }
PK=$(realpath "$1"); W=$(realpath -m "$2"); WK=${3:-16}
mkdir -p "$W"; cd "$W"
export C3D_RENDER_GPU=off OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
export PYTHONPATH=$ROOT/harness${PYTHONPATH:+:$PYTHONPATH}
PY=${PY:-python}

[ -d grasp_labels ] || $PY "$PD/grasp_labels.py" "$PK" --out grasp_labels --workers "$WK"
[ -s fronts.jsonl ] || $PY "$PD/asset_front_vis.py" "$PK" --out fronts.jsonl --workers "$WK"
[ -s joints.jsonl ] || $PY - "$PK" <<'PY'
import hashlib, json, sys
from pathlib import Path
aid = lambda p: hashlib.sha1(str(Path(p).resolve()).encode()).hexdigest()[:16]
rows = []
for p in Path(sys.argv[1]).read_text().split():
    f = Path("grasp_labels") / f"{aid(p)}.json"
    if f.is_file():
        rows += [{"pkg": p, "joint": t["joint"], "group": "pool", "kind": "?"} for t in json.load(open(f))["tasks"]]
Path("joints.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
print(len(rows), "joints")
PY
[ -s free_open.jsonl ] || $PY "$PD/free_open.py" joints.jsonl free_open.jsonl
# a joint that opens by itself under gravity within 5 s is left out of the data (same rule as the test sets)
[ -s exclude.jsonl ] || $PY -c "
import json
rows = [r for r in map(json.loads, open('free_open.jsonl')) if r.get('frac_5.0s', 0.0) >= 0.5]
open('exclude.jsonl', 'w').write(''.join(json.dumps({'pkg': r['pkg'], 'joint': r['joint']}) + '\n' for r in rows))
print(len(rows), 'self-opening joints excluded')"
[ -s preopen.jsonl ] || $PY "$PD/asset_preopen.py" joints.jsonl --out preopen.jsonl --workers "$WK"
$PY -c "
import json
pk = sorted({r['pkg'] for r in map(json.loads, open('preopen.jsonl')) if r.get('preopen')})
open('relabel.txt', 'w').write('\n'.join(pk) + '\n')
print(len(pk), 'packages re-labelled with nested parts open')"
if grep -q . relabel.txt && [ ! -d grasp_labels_preopen ]; then
  GRASP_PREOPEN_FILE=preopen.jsonl $PY "$PD/grasp_labels.py" relabel.txt --out grasp_labels_preopen --workers "$WK"
fi
$PY - "$PK" <<'PY'
import hashlib, os, sys
from pathlib import Path
aid = lambda p: hashlib.sha1(str(Path(p).resolve()).encode()).hexdigest()[:16]
rel = set(Path("relabel.txt").read_text().split())
Path("grasp_labels_po").mkdir(exist_ok=True)
for p in Path(sys.argv[1]).read_text().split():
    n = f"{aid(p)}.json"
    src = Path("grasp_labels_preopen" if p in rel else "grasp_labels") / n
    dst = Path("grasp_labels_po") / n
    if src.is_file() and not dst.exists():
        os.link(src, dst)
PY
JAW_PREOPEN_FILE=preopen.jsonl JAW_FRONT_FILE=fronts.jsonl JAW_LABEL_R=0.04 JAW_EXCLUDE_JOINTS=exclude.jsonl \
  $PY "$PD/jaw.py" data "$PK" --labels grasp_labels_po --out jaw_data --workers "$WK"
$PY - "$PK" <<'PY'
import hashlib, sys
from pathlib import Path
aid = lambda p: hashlib.sha1(str(Path(p).resolve()).encode()).hexdigest()[:16]
fs = [f"jaw_data/{aid(p)}.npz" for p in Path(sys.argv[1]).read_text().split()]
Path("train.npz.txt").write_text("\n".join(f for f in fs if Path(f).is_file()) + "\n")
print(sum(Path(f).is_file() for f in fs), "of", len(fs), "assets yield training data")
PY
JAW_FRONT_FILE=fronts.jsonl $PY "$PD/pose_labels.py" train.npz.txt --labels grasp_labels_po --out jaw_pose --workers 8
