"""Does a test task "open" with nobody touching it? (2026-10-22: every toaster lever falls to its stop under gravity.)
Each held-out task's composite model is stepped for 5 s exactly as the executor holds it (the task joint free, the
other movable joints held at their start values, the gripper parked where the model puts it), and the opened fraction
is recorded.  -> docs/simready/next/failures/free_open.jsonl"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

OUT = Path(os.environ.get("RCV_WORK", "work") + "/docs/simready/next/failures/free_open.jsonl")
TASKS = Path(os.environ.get("RCV_WORK", "work") + "/policy/main3/test_tasks.jsonl")


def one(t: dict) -> dict:
    import mujoco
    import codeverse3d.sim.gripper as G
    from codeverse3d.spatial.joints_model import load_urdf

    pkg = Path(t["pkg"])
    m = mujoco.MjModel.from_xml_string(G.composite_xml(pkg / "model.xml"), {f"meshes/{p.name}": p.read_bytes() for p in (pkg / "meshes").glob("*.obj")})
    d = mujoco.MjData(m)
    rob = load_urdf(pkg / "robot_sim.urdf", pkg / "meshes")
    q0, q1 = G._stroke(rob.joints[t["joint"]], "open")
    k = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, t["joint"])
    ja = int(m.jnt_qposadr[k])
    init = {a: float(v) for a, v in (t.get("init") or {}).items() if a != t["joint"]}
    hold = []
    for jn, jj in rob.joints.items():
        kk = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)
        if jj.movable and kk >= 0 and jn != t["joint"]:
            hold.append((int(m.jnt_qposadr[kk]), int(m.jnt_dofadr[kk]), init.get(jn, 0.0)))
    for qa, _da, v in hold:
        d.qpos[qa] = v
    d.qpos[ja] = q0
    mujoco.mj_forward(m, d)
    out = {"pkg": t["pkg"], "joint": t["joint"], "group": t["group"], "kind": t["kind"]}
    n = int(round(5.0 / m.opt.timestep))
    for s in range(n):
        mujoco.mj_step(m, d)
        for qa, da, v in hold:
            d.qpos[qa], d.qvel[da] = v, 0.0
        if s + 1 in (int(0.5 / m.opt.timestep), int(1.0 / m.opt.timestep), n):
            out[f"frac_{(s + 1) * m.opt.timestep:.1f}s"] = round(float((d.qpos[ja] - q0) / (q1 - q0)), 4)
    return out


def main() -> None:
    import sys
    tasks_f = Path(sys.argv[1]) if len(sys.argv) > 1 else TASKS      # 2026-10-22: any task file, e.g. main3/nval_tasks.jsonl
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else OUT
    tasks = [json.loads(x) for x in open(tasks_f)]
    with ProcessPoolExecutor(16) as ex, open(out, "w") as fh:
        for r in ex.map(one, tasks, chunksize=2):
            fh.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
