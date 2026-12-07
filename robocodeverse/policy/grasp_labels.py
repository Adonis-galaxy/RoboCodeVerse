"""Physics-grounded grasp labels: which parallel-jaw grasps actually OPEN the part, per training asset.

For every openable task (door / slider, "open") of a sim package, the Franka-hand planner's grasp candidates
(codeverse3d.sim.gripper.plan_grasps, up to MAX_CANDIDATES) are each executed ALONE in MuJoCo (the planner is patched
to return just that one), under the interaction test's force limits and success rule.  A label is a contact point +
approach + closing axis + ok.  An asset whose real grip feature a parallel jaw cannot use yields no positives.

    python grasp_labels.py <pkg list> --out <dir> [--workers 24]
writes <out>/<asset id>.json  {"pkg", "tasks": [{"joint", "candidates": [{"point", "approach", "closing", "link", "ok"}]}]}
"""

from __future__ import annotations

# one thread per worker process (2026-10-17: 24 workers x ~190 BLAS/OpenMP threads drove our server load to
# 1,300 on 128 cores); must be set before numpy / torch are imported
import os as _os
import sys as _sys

if True:
    for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        _os.environ.setdefault(_v, "1")

import argparse
import os
import collections
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from data import asset_id

MAX_CANDIDATES = 16


def label_asset(job: tuple[str, str]) -> str:
    import codeverse3d.sim.gripper as G
    from codeverse3d.spatial.joints_model import load_urdf

    pkg_s, out_s = job
    if hasattr(os, "sched_setaffinity") and not getattr(label_asset, "_pinned", False):   # embree/TBB: 2 CPUs (10-24)
        cpus = sorted(os.sched_getaffinity(0))
        st = (os.getpid() * 2) % len(cpus)
        os.sched_setaffinity(0, {cpus[st], cpus[(st + 1) % len(cpus)]})
        label_asset._pinned = True
    pkg, out = Path(pkg_s), Path(out_s)
    f = out / f"{asset_id(pkg)}.json"
    if f.is_file():
        return "cached"
    try:
        robot = load_urdf(pkg / "robot_sim.urdf", pkg / "meshes")
    except Exception as e:  # noqa: BLE001
        return f"load: {e}"[:80]
    tasks = []
    # 2026-10-26: GRASP_PREOPEN_FILE = asset_preopen.py output; a joint hidden behind another part (a rack behind its
    # oven door) is planned and tested with those parts open and held, as RoboCasa's tasks start (their "init")
    pre_all = {}
    if os.environ.get("GRASP_PREOPEN_FILE"):
        pre_all = {r["joint"]: r["preopen"] for r in map(json.loads, open(os.environ["GRASP_PREOPEN_FILE"]))
                   if r["pkg"] == pkg_s and r.get("preopen")}
    orig_grasps, orig_twists = G.plan_grasps, G.plan_twists
    try:
        for j in robot.independent_joints():
            if G.affordance(robot, pkg, j) not in ("door", "slider"):
                continue
            q_from, q_to = G._stroke(j, "open")
            if abs(q_to - q_from) < 1e-6:
                continue
            sign = 1.0 if q_to > q_from else -1.0
            pre = pre_all.get(j.name) or None
            cands = orig_grasps(robot, pkg, j, {**(pre or {}), **G._mimic_pose(robot, j.name, q_from)}, sign)[:MAX_CANDIDATES]
            rows = []
            for c in cands:
                G.plan_grasps = lambda *a, c=c, **k: [c]
                G.plan_twists = lambda *a, **k: []
                r = G.run_gripper_test(pkg / "model.xml", robot, j.name, "open", max_candidates=1, preset=pre)
                rows.append({"point": [round(x, 4) for x in c.point], "approach": [round(x, 4) for x in c.approach],
                             "closing": [round(x, 4) for x in c.closing], "link": c.link, "ok": bool(r.ok),
                             "note": r.note[:80]})
            tasks.append({"joint": j.name, "candidates": rows, **({"preopen": pre} if pre else {})})
    except Exception as e:  # noqa: BLE001
        return f"error: {type(e).__name__}: {e}"[:120]
    finally:
        G.plan_grasps, G.plan_twists = orig_grasps, orig_twists
    f.write_text(json.dumps({"pkg": str(pkg), "tasks": tasks}))
    return "ok" if any(c["ok"] for t in tasks for c in t["candidates"]) else "no positive"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pkgs", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = [(p, str(args.out)) for p in args.pkgs.read_text().split() if p]
    cnt = collections.Counter()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for r in ex.map(label_asset, jobs, chunksize=1):
            cnt[r.split(":")[0]] += 1
    print(dict(cnt))


if __name__ == "__main__":
    main()
