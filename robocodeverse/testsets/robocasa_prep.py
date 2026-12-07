"""Policy v2 test set (2026-10-15): RoboCasa365 articulated fixtures -> URDF, so the frozen evaluator's sim_audit,
end-effector coverage and the parallel-jaw executor (policy/jaw.py) treat them exactly like our assets and PartNet.

Geometry: RoboCasa simulates each fixture with hand-made COLLISION primitives (geom group 0: boxes, cylinders, a few
convex meshes); its visual meshes (group 1) are hollow shells whose convex hulls would fill cavities (the PartNet
lesson).  Our loader reads <visual> only and derives collision from it, so each link's <visual> = its collision
geoms, as meshes in the link frame.  Kinematics: every body with a hinge/slide joint becomes a link whose frame sits
at the joint anchor with the body's orientation; jointless bodies merge into their nearest jointed ancestor (or the
base).  Limits, damping and frictionloss are kept; continuous hinges (no limit or |range| > 2 pi) become
"continuous".  The fixture is centred in x/y and stood on the floor (bottom of its collision geometry at z = 0).
One dir per model (sim_audit names packages by the URDF's dir).  Also writes the gripper task list: hinges with
>= 0.5 rad of range and slides with >= 5 cm of travel on a link >= 5 cm across (doors, lids, drawers, racks; not
buttons, knobs or turntables).

    worktrees/sim/.venv/bin/python scripts/simready_robocasa_prep.py
-> $RCV_DATA/robocasa_urdf/<group>/<model>/model.urdf, docs/simready/next/policy2/{robocasa.tsv,
   tasks.jsonl, prep.log}
"""
import json
import math
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
import trimesh

FIX = Path(os.environ.get("RCV_DATA", "data") + "/third_party/robocasa/robocasa/models/assets/fixtures")
OUTD = Path(os.environ.get("RC_URDF", os.environ.get("RCV_DATA", "data") + "/robocasa_urdf"))
DOC = Path(os.environ.get("P2_DIR", os.environ.get("RCV_WORK", "work") + "/docs/simready/next/policy2"))
# v2 (2026-10-17): countertop appliances stand at counter height, as in RoboCasa's kitchens; on the floor the gripper
# hit the floor under a microwave door ("blocked by floor"), a scene artifact the attribution blamed on the asset.
COUNTER = {"coffee_machines", "microwaves", "toasters", "toaster_ovens", "electric_kettles", "stand_mixers", "blenders"}
LIFT_M = float(os.environ.get("RC_LIFT", "0"))
HINGE, SLIDE = int(mj.mjtJoint.mjJNT_HINGE), int(mj.mjtJoint.mjJNT_SLIDE)
MIN_HINGE_RAD, MIN_SLIDE_M, MIN_PART_M = 0.5, 0.05, 0.05


def geom_mesh(m, d, g) -> trimesh.Trimesh | None:
    """Geom g as a mesh in WORLD coordinates (qpos0)."""
    t, size = int(m.geom_type[g]), m.geom_size[g]
    if t == int(mj.mjtGeom.mjGEOM_BOX):
        mesh = trimesh.creation.box(extents=2 * size)
    elif t == int(mj.mjtGeom.mjGEOM_CYLINDER):
        mesh = trimesh.creation.cylinder(radius=size[0], height=2 * size[1], sections=24)
    elif t == int(mj.mjtGeom.mjGEOM_CAPSULE):
        mesh = trimesh.creation.capsule(radius=size[0], height=2 * size[1], count=[12, 12])
    elif t == int(mj.mjtGeom.mjGEOM_SPHERE):
        mesh = trimesh.creation.icosphere(subdivisions=2, radius=size[0])
    elif t == int(mj.mjtGeom.mjGEOM_ELLIPSOID):
        mesh = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
        mesh.apply_scale(size)
    elif t == int(mj.mjtGeom.mjGEOM_MESH):
        k = int(m.geom_dataid[g])
        va, vn = int(m.mesh_vertadr[k]), int(m.mesh_vertnum[k])
        fa, fn = int(m.mesh_faceadr[k]), int(m.mesh_facenum[k])
        mesh = trimesh.Trimesh(m.mesh_vert[va:va + vn].copy(), m.mesh_face[fa:fa + fn].copy(), process=False)
    else:
        return None
    T = np.eye(4)
    T[:3, :3] = d.geom_xmat[g].reshape(3, 3)
    T[:3, 3] = d.geom_xpos[g]
    mesh.apply_transform(T)
    return mesh


def rpy(R) -> tuple[float, float, float]:
    sy = math.hypot(R[0, 0], R[1, 0])
    if sy > 1e-9:
        return math.atan2(R[2, 1], R[2, 2]), math.atan2(-R[2, 0], sy), math.atan2(R[1, 0], R[0, 0])
    return math.atan2(-R[1, 2], R[1, 1]), math.atan2(-R[2, 0], sy), 0.0


def convert(xml: Path, out: Path, lift: float = 0.0) -> dict:
    cwd = os.getcwd()
    os.chdir(xml.parent)
    try:
        m = mj.MjModel.from_xml_path(str(xml))
    finally:
        os.chdir(cwd)
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    # link owner of every body: nearest ancestor (or itself) carrying a hinge/slide; else the base
    jnt_of = {}
    for j in range(m.njnt):
        if int(m.jnt_type[j]) in (HINGE, SLIDE):
            jnt_of.setdefault(int(m.jnt_bodyid[j]), j)   # a second dof on one body is dropped (reported)
    extra = sum(1 for j in range(m.njnt) if int(m.jnt_type[j]) in (HINGE, SLIDE)) - len(jnt_of)

    def owner(b):
        while b > 0:
            if b in jnt_of:
                return b
            b = int(m.body_parentid[b])
        return 0
    links = {0: "base"}
    for b in jnt_of:
        links[b] = (mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, b) or f"body{b}").replace(" ", "_")
    names = set()
    for b in list(links):                                  # unique link names
        n, k = links[b], 1
        while n in names:
            n, k = f"{links[b]}_{k}", k + 1
        links[b] = n
        names.add(n)
    # world placement: centre x/y, bottom of the collision geometry at z = 0
    col = [g for g in range(m.ngeom) if (m.geom_contype[g] or m.geom_conaffinity[g])]
    world = {g: geom_mesh(m, d, g) for g in col}
    world = {g: w for g, w in world.items() if w is not None and len(w.faces)}
    if not world:
        raise ValueError("no collision geometry")
    allv = np.vstack([w.vertices for w in world.values()])
    lo, hi = allv.min(0), allv.max(0)
    shift = np.array([-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2] + lift])
    # link frames (world): base = identity shifted; jointed body = joint anchor + body orientation
    frames = {0: np.eye(4)}
    frames[0][:3, 3] = 0.0
    for b, j in jnt_of.items():
        T = np.eye(4)
        T[:3, :3] = d.xmat[b].reshape(3, 3)
        T[:3, 3] = d.xanchor[j] + shift
        frames[b] = T
    root = ET.Element("robot", name=xml.parent.name)
    out.mkdir(parents=True, exist_ok=True)
    (out / "meshes").mkdir(exist_ok=True)
    sizes = {}
    for b, name in links.items():
        parts = []
        for g, w in world.items():
            if owner(int(m.geom_bodyid[g])) == b:
                w = w.copy()
                w.apply_translation(shift)
                w.apply_transform(np.linalg.inv(frames[b]))
                parts.append(w)
        link = ET.SubElement(root, "link", name=name)
        if parts:
            mesh = trimesh.util.concatenate(parts)
            sizes[name] = float(max(mesh.extents))
            f = out / "meshes" / f"{name}.obj"
            mesh.export(f)
            vis = ET.SubElement(link, "visual")
            ET.SubElement(vis, "origin", xyz="0 0 0", rpy="0 0 0")
            ET.SubElement(ET.SubElement(vis, "geometry"), "mesh", filename=f"meshes/{name}.obj")
        else:
            sizes[name] = 0.0
    joints = []
    for b, j in jnt_of.items():
        parent = links[owner(int(m.body_parentid[b]))]
        Tp, Tc = frames[owner(int(m.body_parentid[b]))], frames[b]
        rel = np.linalg.inv(Tp) @ Tc
        axis = Tc[:3, :3].T @ d.xaxis[j]
        axis /= np.linalg.norm(axis)
        lo_, hi_ = (float(x) for x in m.jnt_range[j])
        hinge = int(m.jnt_type[j]) == HINGE
        cont = hinge and (not m.jnt_limited[j] or hi_ - lo_ > 2 * math.pi + 1e-6)
        typ = "continuous" if cont else ("revolute" if hinge else "prismatic")
        jn = (mj.mj_id2name(m, mj.mjtObj.mjOBJ_JOINT, j) or f"joint{j}").replace(" ", "_")
        el = ET.SubElement(root, "joint", name=jn, type=typ)
        ET.SubElement(el, "origin", xyz=" ".join(f"{v:.6g}" for v in rel[:3, 3]),
                      rpy=" ".join(f"{v:.6g}" for v in rpy(rel[:3, :3])))
        ET.SubElement(el, "parent", link=parent)
        ET.SubElement(el, "child", link=links[b])
        ET.SubElement(el, "axis", xyz=" ".join(f"{v:.6g}" for v in axis))
        if not cont:
            ET.SubElement(el, "limit", lower=f"{lo_:.6g}", upper=f"{hi_:.6g}", effort="100", velocity="1")
        da = int(m.jnt_dofadr[j])
        ET.SubElement(el, "dynamics", damping=f"{float(m.dof_damping[da]):.6g}", friction=f"{float(m.dof_frictionloss[da]):.6g}")
        travel = (hi_ - lo_) if not cont else 2 * math.pi
        task = (not cont) and sizes[links[b]] >= MIN_PART_M and (
            (hinge and travel >= MIN_HINGE_RAD) or (not hinge and travel >= MIN_SLIDE_M))
        joints.append({"joint": jn, "type": typ, "range": [round(lo_, 4), round(hi_, 4)], "link": links[b],
                       "link_size_m": round(sizes[links[b]], 3), "task": bool(task)})
    ET.indent(root)
    ET.ElementTree(root).write(out / "model.urdf")
    return {"links": len(links), "joints": joints, "dropped_extra_dofs": extra,
            "extent_m": [round(float(x), 3) for x in hi - lo]}


def main() -> None:
    DOC.mkdir(parents=True, exist_ok=True)
    rows, tasks, log = [], [], []
    for xml in sorted(FIX.glob("*/*/model.xml")):
        group, model = xml.parent.parent.name, xml.parent.name
        out = OUTD / group / model
        try:
            info = convert(xml, out, LIFT_M if group in COUNTER else 0.0)
        except Exception as e:  # noqa: BLE001
            log.append(f"FAIL {group}/{model}: {type(e).__name__}: {e}"[:300])
            continue
        if not info["joints"]:
            continue
        rows.append(f"rc_{group}\trobocasa\t{group}__{model}\t{out / 'model.urdf'}\n")
        for jt in info["joints"]:
            if jt["task"]:
                tasks.append({"group": group, "model": model, "urdf": str(out / "model.urdf"), **jt})
        log.append(f"ok {group}/{model}: {info['links']} links, {len(info['joints'])} joints, "
                   f"{sum(j['task'] for j in info['joints'])} gripper tasks, extent {info['extent_m']}, "
                   f"dropped dofs {info['dropped_extra_dofs']}")
    (DOC / "robocasa.tsv").write_text("".join(rows))
    (DOC / "tasks.jsonl").write_text("".join(json.dumps(t) + "\n" for t in tasks))
    (DOC / "prep.log").write_text("\n".join(log) + "\n")
    print(f"{len(rows)} articulated models -> URDF; {len(tasks)} gripper tasks; "
          f"{sum(l.startswith('FAIL') for l in log)} failures")


if __name__ == "__main__":
    main()
