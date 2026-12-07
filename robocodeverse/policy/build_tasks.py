"""Open tasks for a list of sim packages: every revolute/prismatic joint with a real stroke that is not a
button, spinner or knob.  python build_tasks.py <pkg list> <out jsonl>"""
import json
import sys
from pathlib import Path

import codeverse3d.sim.gripper as G
from codeverse3d.spatial.joints_model import load_urdf

rows = []
for p in Path(sys.argv[1]).read_text().split():
    pk = Path(p)
    try:
        rb = load_urdf(pk / "robot_sim.urdf", pk / "meshes")
    except Exception:  # noqa: BLE001
        continue
    for jn, j in rb.joints.items():
        if j.type not in ("revolute", "prismatic") or j.mimic is not None:
            continue
        try:
            if G.affordance(rb, pk, j) in ("button", "spinner", "knob"):
                continue
        except Exception:  # noqa: BLE001
            continue
        qf, qt = G._stroke(j, "open")
        if abs(qt - qf) >= (0.05 if j.type == "revolute" else 0.02):
            rows.append({"pkg": str(pk), "joint": jn})
Path(sys.argv[2]).write_text("".join(json.dumps(r) + "\n" for r in rows))
print(len(rows), "tasks")
