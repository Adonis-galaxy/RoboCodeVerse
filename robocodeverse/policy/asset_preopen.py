"""Which other joints must be opened before a nested part can be seen or grasped? (2026-10-26)

RoboCasa's test tasks for racks and inner drawers start with the enclosing door open (the task's "init").  Our grasp
labels and training data opened only the target joint, so a rack behind a closed oven door was invisible and
ungraspable: 41 of 56 rack joints of kitchen_391's ovens, toaster ovens and dishwashers had no opening grasp, and the
kitchen policy opens ~0 % of the test's racks.  The same rule for every library:

  view the asset from the training camera's side (front = -y after the canonical turn, policy/front/fronts_vis.jsonl);
  count the target's moving-group surface hit by the rays with every other joint closed;
  if that is small, try opening each other movable joint (90 % of its stroke) one at a time;
  every joint that at least doubles the target's visible surface (and adds >= MIN_GAIN hits) is pre-opened.

    python asset_preopen.py <task jsonl: pkg, joint> --out <jsonl: pkg, joint, preopen {joint: q}, hits>
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

P = Path(__file__).resolve().parent
OCCLUDED = 60          # target hits (of 64 x 64 rays) below which the target counts as hidden
MIN_GAIN = 40          # an opening joint must add at least this many target hits, and at least double them
_ROT = None


def rot_for(pkg: str) -> float:
    global _ROT
    if _ROT is None:
        _ROT = {r["pkg"]: float(r["rot_deg"]) for r in map(json.loads, open(P / "front/fronts_vis.jsonl"))}
    return _ROT.get(pkg, 0.0)


def one(job: dict) -> dict:
    import trimesh

    import codeverse3d.sim.gripper as G
    import jaw
    from asset_front_vis import rays
    from codeverse3d.spatial.joints_model import link_world_meshes, load_urdf

    jaw._pin_tbb()
    pkg_s, jn = job["pkg"], job["joint"]
    try:
        robot = load_urdf(Path(pkg_s) / "robot_sim.urdf", Path(pkg_s) / "meshes")
        j = robot.joints[jn]
        group = set(G.moving_group(robot, j))
        a = np.radians(rot_for(pkg_s))
        Rz = np.eye(4)
        Rz[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]

        def target_hits(q: dict) -> int:
            ms = link_world_meshes(robot, q)
            names = [n for n, m in ms.items() if m is not None and len(m.faces)]
            sc = trimesh.util.concatenate([ms[n].apply_transform(Rz) for n in names])
            own = np.concatenate([np.full(len(ms[n].faces), n in group) for n in names])
            lo, hi = sc.bounds
            o, d = rays((lo + hi) / 2, float(np.linalg.norm(hi - lo)) / 2, 0.0)
            _l, _r, tri = sc.ray.intersects_location(o, d, multiple_hits=False)
            return int(own[tri].sum())

        q0 = {jn: G._stroke(j, "open")[0]}
        h0 = target_hits(q0)
        pre, gains = {}, {}
        if h0 < OCCLUDED:
            for kn, k in robot.joints.items():
                if kn == jn or not k.movable or k.mimic is not None or kn in G.moving_group(robot, j):
                    continue
                if set(G.moving_group(robot, k)) & group:          # k carries the target: not an occluder
                    continue
                qk = G._stroke(k, "open")[1]
                h = target_hits({**q0, kn: qk})
                gains[kn] = h
                if h >= max(2 * h0, h0 + MIN_GAIN):
                    pre[kn] = float(qk)
        h1 = target_hits({**q0, **pre}) if pre else h0
        return {"pkg": pkg_s, "joint": jn, "preopen": pre, "hits_closed": h0, "hits_preopen": h1}
    except Exception as e:                                        # noqa: BLE001
        return {"pkg": pkg_s, "joint": jn, "preopen": {}, "error": f"{type(e).__name__}: {e}"[:200]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("tasks", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    jobs = [json.loads(x) for x in open(a.tasks) if x.strip()]
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(one, jobs, chunksize=4))
    a.out.write_text("".join(json.dumps(r) + "\n" for r in rows))


if __name__ == "__main__":
    main()
