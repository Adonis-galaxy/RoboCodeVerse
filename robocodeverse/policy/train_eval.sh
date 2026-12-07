#!/usr/bin/env bash
# Train the flow / grasp policy with the paper's recipe and roll it on a held-out test (one GPU for training, CPU rolls).
#
#   bash robocodeverse/policy/train_eval.sh <work dir> <seed> <test tasks.jsonl | -> [steps]
#     work dir   the output of prepare_data.sh (train.npz.txt, jaw_data/, jaw_pose/)
#     tasks      '-' trains only (no held-out test at hand)
#     steps      156300 for every arm of the scaling curve and the library comparison; 625200 for the 10k* points
#
# Recipe: width 4 (5.3 M parameters), grasp-pose head, point-prompt (target) channel, positive weight cap 200, a fixed
# step budget so a larger asset set gets no more optimization.  Roll: the default scripted executor, one shot, seed 0;
# success = the joint opens at least 50 % of its stroke.  The test task files are built by robocodeverse/testsets/ from
# the RoboCasa / PartNet-Mobility downloads; their ids match results/policy_rolls/.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
PD=$ROOT/robocodeverse/policy
[ $# -ge 3 ] || { sed -n '4,7p' "$0"; exit 2; }
W=$(realpath "$1"); SEED=$2; TASKS=$3; STEPS=${4:-156300}
if [ "$TASKS" != - ]; then   # fail before hours of training, not at the roll
  [ -f "$TASKS" ] || { echo "no test task file $TASKS (give - to train only)" >&2; exit 2; }
  TASKS=$(realpath "$TASKS")
fi
cd "$W"
export PYTHONPATH=$ROOT/harness${PYTHONPATH:+:$PYTHONPATH} C3D_RENDER_GPU=off
PY=${PY:-python}
CK=ckpt_s$SEED.pt
[ -s "$CK" ] || JAW_POS_W_MAX=200 JAW_TRAIN_STEPS=$STEPS JAW_POSE_DIR=jaw_pose JAW_WIDTH=4 OMP_NUM_THREADS=4 \
  $PY "$PD/jaw.py" train train.npz.txt --out "$CK" --epochs 100 --seed "$SEED" --target-channel
# check the loss lines of the training output before trusting a checkpoint: a NaN run still writes one
[ "$TASKS" = - ] && { echo "trained $W/$CK; no test tasks given, roll skipped"; exit 0; }
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  $PY "$PD/jaw.py" roll "$TASKS" --ckpt "$CK" --one-shot --seed 0 --workers "${WORKERS:-8}" --out "test_s$SEED.jsonl"
$PY -c "
import json; r = [json.loads(l) for l in open('test_s$SEED.jsonl')]
print(f'{sum(x[\"ok\"] for x in r)} / {len(r)} tasks opened ({100 * sum(x[\"ok\"] for x in r) / len(r):.1f} %)')"
