"""Grasp-pose targets for the learned pose head (2026-10-31): the planner grasp that opened the part, at every positive
point of the cached training data.  No new simulation and no new rendering: the cached samples (jaw.py data) already
mark the points within JAW_LABEL_R of a successful grasp (grasp == 1, rest pose only); the label files
(grasp_labels.py) hold each successful grasp's approach and closing axis.  Each positive point takes those of the
nearest successful grasp of its asset, turned like the samples (JAW_FRONT_FILE).

    JAW_FRONT_FILE=front/fronts_vis.jsonl python pose_labels.py <npz list>... --labels grasp_labels_po --out jaw_pose_po
writes <out>/<asset id>.npz {"pose": [samples, points, 6] float16: approach (3) + closing (3), zero where grasp != 1}

Why: measure/PLATEAU_DIAG.md and GRASP_GEOM.md.  The policy learns WHERE to grasp, but its approach (-normal) and
closing (local PCA) are a fixed rule; with the planner's grasps the same checkpoints reach 60 % instead of 33 %.  A
head that predicts the pose itself makes that part learned, so more assets can improve it."""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import collections
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np


def one(job: tuple[str, str, str]) -> str:
    import jaw

    npz_s, labels_s, out_s = job
    aid = Path(npz_s).stem
    out = Path(out_s) / f"{aid}.npz"
    if out.is_file():
        return "cached"
    lab = json.loads((Path(labels_s) / f"{aid}.json").read_text())
    Rz = jaw._front_rotation(lab["pkg"])
    R = Rz[:3, :3] if Rz is not None else np.eye(3)
    C = [(R @ np.asarray(c["point"]), R @ np.asarray(c["approach"]), R @ np.asarray(c["closing"]))
         for t in lab["tasks"] for c in t["candidates"] if c["ok"]]
    d = np.load(npz_s)
    pts, g = d["points"], d["grasp"]
    pose = np.zeros(pts.shape[:2] + (6,), dtype=np.float16)
    if C and (g == 1).any():
        cp = np.stack([c[0] for c in C])
        ca = np.stack([c[1] / (np.linalg.norm(c[1]) + 1e-9) for c in C])
        cc = np.stack([c[2] / (np.linalg.norm(c[2]) + 1e-9) for c in C])
        for s in range(len(pts)):
            pos = np.flatnonzero(g[s] == 1)
            if len(pos):
                k = np.argmin(((pts[s][pos][:, None, :] - cp[None]) ** 2).sum(-1), axis=1)
                pose[s, pos, :3], pose[s, pos, 3:] = ca[k], cc[k]
    Path(out_s).mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, pose=pose)
    tmp.replace(out)
    return "ok" if C else "no positive grasp"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("lists", nargs="+", type=Path)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    files = list(dict.fromkeys(x for f in a.lists for x in f.read_text().split() if x))
    jobs = [(f, str(a.labels), str(a.out)) for f in files]
    cnt = collections.Counter()
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for r in ex.map(one, jobs, chunksize=4):
            cnt[r] += 1
    print(dict(cnt))


if __name__ == "__main__":
    main()
