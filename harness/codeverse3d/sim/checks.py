"""MuJoCo checks on an exported package (:func:`codeverse3d.sim.package.export_sim_package`).

Each check answers one question a robot-learning user asks before trusting an asset, and
every failure names the links, the depth and the world point (URDF frame = the authoring
frame of ``urdf_blender``: Z up, −Y front, metres):

* ``compile``    — does MuJoCo accept the model at all
* ``export``     — does every link sit where the harness's own FK puts it (the exporter's self-test)
* ``rest``       — does any colliding pair start inside each other (the solver will push them apart)
* ``traverse``   — can a position servo carry each independent joint to both limits, gravity
                   off, in TRAVERSE_S; a joint that does not arrive is blocked (the blocking
                   pair is reported), not under-powered: servo gains come from its own inertia,
                   and the joint's passive loads are taken off for this check (springs and dry
                   friction removed, damping capped at the servo's own) — the traversal asks
                   whether the geometry lets the part through, the gripper tests feel the loads
                   (2026-10-03: declared springs and friction on light levers read as blocked)
* ``gravity``    — does the model stay finite under gravity with no actuation (joint drift is
                   reported, not judged: a lid resting on its limit is supposed to stay)
"""

from __future__ import annotations

import math
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from codeverse3d.contracts.artifacts import GateFinding, GateReport, Severity
from codeverse3d.sim import params as P
from codeverse3d.spatial.joints_model import Robot, fk

SIM_GATE = "sim_check"
SIM_GRIP_GATE = "sim_gripper"
SIM_STRUCT_GATE = "sim_structure"     # Settings.sim_realism: no edit a real product would not have


def sim_gates_passed(gates) -> bool | None:
    """Did every sim gate among a round's ``gates`` (GateReports) pass?  None: the round ran none."""
    sims = [g for g in gates if g.gate in (SIM_GATE, SIM_GRIP_GATE, SIM_STRUCT_GATE)]
    return all(g.passed for g in sims) if sims else None


class Contact(BaseModel):
    a: str
    b: str
    depth_m: float
    pos: list[float]


class Traverse(BaseModel):
    joint: str
    type: str
    side: str            # "upper" | "lower"
    target: float
    reached_q: float | None
    frac: float | None   # fraction of the way from rest to target
    arrived: bool
    blew_up: bool = False
    blockers: list[Contact] = Field(default_factory=list)


class SimReport(BaseModel):
    model_xml: str
    compiled: bool
    compile_error: str | None = None
    export_err_m: float | None = None
    export_worst: str | None = None
    rest_contacts: list[Contact] = Field(default_factory=list)
    below_floor: list[Contact] = Field(default_factory=list)
    traverse: list[Traverse] = Field(default_factory=list)
    gravity_finite: bool | None = None
    gravity_drift: dict[str, float] = Field(default_factory=dict)
    duration_ms: int = 0

    @property
    def operable(self) -> bool:
        """Every independent joint reaches both limits and nothing blew up."""
        return self.compiled and bool(self.traverse) and all(t.arrived for t in self.traverse)

    def summary(self) -> dict[str, Any]:
        n = len(self.traverse)
        return {"compiled": self.compiled, "export_err_mm": None if self.export_err_m is None else round(self.export_err_m * 1e3, 3),
                "rest_contacts": len(self.rest_contacts), "traverse_arrived": f"{sum(t.arrived for t in self.traverse)}/{n}",
                "operable": self.operable, "gravity_finite": self.gravity_finite}


# ------------------------------------------------------------------ helpers
def _mj():
    import mujoco

    return mujoco


def _name(m, obj, i: int) -> str:
    return _mj().mj_id2name(m, obj, int(i)) or f"#{int(i)}"


def _contacts(m, d, *, min_depth: float) -> tuple[list[Contact], list[Contact]]:
    """Penetrating contacts deeper than ``min_depth``, worst per body pair: (between links, with the floor)."""
    mj = _mj()
    links: dict[tuple[str, str], Contact] = {}
    floor: dict[tuple[str, str], Contact] = {}
    for i in range(d.ncon):
        c = d.contact[i]
        depth = -float(c.dist)
        if depth <= min_depth:
            continue
        b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
        g1, g2 = _name(m, mj.mjtObj.mjOBJ_GEOM, c.geom1), _name(m, mj.mjtObj.mjOBJ_GEOM, c.geom2)
        if g1 == "floor" or g2 == "floor":
            other = _name(m, mj.mjtObj.mjOBJ_BODY, b2 if g1 == "floor" else b1)
            key, bucket = ("floor", other), floor
        else:
            n1, n2 = _name(m, mj.mjtObj.mjOBJ_BODY, b1), _name(m, mj.mjtObj.mjOBJ_BODY, b2)
            key, bucket = ((n1, n2) if n1 < n2 else (n2, n1)), links
        if key not in bucket or depth > bucket[key].depth_m:
            bucket[key] = Contact(a=key[0], b=key[1], depth_m=round(depth, 6),
                                  pos=[round(float(v), 4) for v in c.pos])
    return sorted(links.values(), key=lambda c: -c.depth_m), sorted(floor.values(), key=lambda c: -c.depth_m)


def _finite(d) -> bool:
    return bool(np.all(np.isfinite(d.qpos)) and np.all(np.isfinite(d.qvel)) and float(np.max(np.abs(d.qvel), initial=0.0)) < 1e4)


# ------------------------------------------------------------------ checks
def check_export(m, robot: Robot) -> tuple[float, str | None]:
    """Max distance between MuJoCo's link frames and the harness FK at rest (both at q = 0)."""
    mj = _mj()
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    T = fk(robot)
    worst, where = 0.0, None
    for link, Tl in T.items():
        bid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, link)
        if bid < 0:
            return math.inf, f"link '{link}' missing from the model"
        R = d.xmat[bid].reshape(3, 3)
        # compare the frame through three unit points so rotation and translation both count
        pts = np.eye(3) * 0.1
        mine = d.xpos[bid] + pts @ R.T
        theirs = Tl[:3, 3] + pts @ Tl[:3, :3].T
        err = float(np.max(np.linalg.norm(mine - theirs, axis=1)))
        if err > worst:
            worst, where = err, link
    return worst, where


def _servo_model(xml: str, base_m, robot: Robot) -> tuple[str, list[dict[str, Any]]]:
    """The model with gravity off and a position servo on every independent movable joint."""
    mj = _mj()
    root = ET.fromstring(xml)
    opt = root.find("option")
    if opt is None:
        opt = ET.SubElement(root, "option")
    opt.set("gravity", "0 0 0")
    # the traversal tests the MECHANISM: with the base fixed, a tripod leg or a ladder frame
    # swinging into the floor is the test's artefact, not the asset's defect (the floor stays in
    # the gravity check and in the gripper tests, where the object stands on it)
    wb = root.find("worldbody")
    for g in list(wb.findall("geom")) if wb is not None else []:
        if g.get("name") == "floor":
            wb.remove(g)
    act = root.find("actuator")
    if act is None:  # (an Element with no children is falsy: never `find(...) or SubElement(...)`)
        act = ET.SubElement(root, "actuator")
    followers: dict[str, list[tuple[str, float]]] = {}
    for j in robot.joints.values():
        if j.movable and j.mimic is not None:
            followers.setdefault(j.mimic.joint, []).append((j.name, j.mimic.multiplier))
    w = 2 * math.pi * P.SERVO_HZ
    drives: list[dict[str, Any]] = []
    for j in robot.independent_joints():
        jid = mj.mj_name2id(base_m, mj.mjtObj.mjOBJ_JOINT, j.name)
        if jid < 0:
            continue
        M = float(base_m.dof_M0[base_m.jnt_dofadr[jid]])
        for fname, mult in followers.get(j.name, []):
            fid = mj.mj_name2id(base_m, mj.mjtObj.mjOBJ_JOINT, fname)
            if fid >= 0:
                M += mult * mult * float(base_m.dof_M0[base_m.jnt_dofadr[fid]])
        M = max(M, 1e-6)
        if j.type == "continuous":
            lo, hi = -P.CONTINUOUS_PROBE_RAD, P.CONTINUOUS_PROBE_RAD
        else:
            lo = float(j.lower if j.lower is not None else -math.pi)
            hi = float(j.upper if j.upper is not None else math.pi)
        _unload(root, j.name, 2 * M * w)
        for fname, _ in followers.get(j.name, []):
            _unload(root, fname, 2 * M * w)
        ET.SubElement(act, "position", {"name": f"servo__{j.name}", "joint": j.name, "kp": f"{M * w * w:.6g}",
                                        "kv": f"{2 * M * w:.6g}", "ctrlrange": f"{min(lo, 0.0)} {max(hi, 0.0)}"})
        drives.append({"joint": j.name, "type": j.type, "lo": lo, "hi": hi})
    return ET.tostring(root, encoding="unicode"), drives


def _unload(root: ET.Element, joint: str, kv: float) -> None:
    """Take a joint's passive loads off for the traversal: no spring, no dry friction, damping <= ``kv``."""
    for el in root.iter("joint"):
        if el.get("name") == joint:
            el.attrib.pop("stiffness", None)
            el.attrib.pop("springref", None)
            el.set("frictionloss", "0")
            el.set("damping", f"{min(float(el.get('damping', '0') or 0.0), kv):.6g}")
            return


def check_traverse(xml: str, model_dir: Path, base_m, robot: Robot) -> list[Traverse]:
    mj = _mj()
    sxml, drives = _servo_model(xml, base_m, robot)
    m = mj.MjModel.from_xml_string(sxml, _assets(model_dir))
    steps = int(P.TRAVERSE_S / m.opt.timestep)
    out: list[Traverse] = []
    for k, dr in enumerate(drives):
        for side, target in (("upper", dr["hi"]), ("lower", dr["lo"])):
            if abs(target) < 1e-9:
                continue  # the limit IS the rest pose: nothing to traverse on this side
            d = mj.MjData(m)
            d.ctrl[:] = 0.0
            d.ctrl[k] = target
            blew = False
            for _ in range(steps):
                mj.mj_step(m, d)
                if not _finite(d):
                    blew = True
                    break
            jid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, dr["joint"])
            q = None if blew else float(d.qpos[m.jnt_qposadr[jid]])
            span = dr["hi"] - dr["lo"]
            arrived = (not blew) and q is not None and abs(q - target) <= P.REACH_TOL_FRAC * span
            blockers: list[Contact] = []
            if not arrived and not blew:
                links, floor = _contacts(m, d, min_depth=0.0)
                blockers = links + floor
            out.append(Traverse(joint=dr["joint"], type=dr["type"], side=side, target=round(target, 6),
                                reached_q=None if q is None else round(q, 6),
                                frac=None if q is None else round(q / target, 4), arrived=arrived,
                                blew_up=blew, blockers=blockers[:4]))
    return out


def check_gravity(m) -> tuple[bool, dict[str, float]]:
    mj = _mj()
    d = mj.MjData(m)
    steps = int(2.0 / m.opt.timestep)
    for _ in range(steps):
        mj.mj_step(m, d)
        if not _finite(d):
            return False, {}
    drift: dict[str, float] = {}
    for jid in range(m.njnt):
        if int(m.jnt_type[jid]) in (int(mj.mjtJoint.mjJNT_HINGE), int(mj.mjtJoint.mjJNT_SLIDE)):
            drift[_name(m, mj.mjtObj.mjOBJ_JOINT, jid)] = round(float(d.qpos[m.jnt_qposadr[jid]]), 5)
    return True, drift


def _assets(model_dir: Path) -> dict[str, bytes]:
    """Mesh bytes keyed by the paths the XML names, so a string-built model resolves its meshdir."""
    return {f"meshes/{p.name}": p.read_bytes() for p in (model_dir / "meshes").glob("*.obj")}


def run_checks(model_xml: Path | str, robot: Robot, *, traverse: bool = True, gravity: bool = True) -> SimReport:
    mj = _mj()
    t0 = time.time()
    path = Path(model_xml)
    rep = SimReport(model_xml=str(path), compiled=False)
    xml = path.read_text()
    try:
        m = mj.MjModel.from_xml_path(str(path))
    except Exception as e:  # noqa: BLE001 — the compile error IS the finding
        rep.compile_error = f"{type(e).__name__}: {str(e).strip()[:600]}"
        rep.duration_ms = int((time.time() - t0) * 1000)
        return rep
    rep.compiled = True
    rep.export_err_m, rep.export_worst = check_export(m, robot)
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    rep.rest_contacts, rep.below_floor = _contacts(m, d, min_depth=P.REST_PENETRATION_TOL_M)
    if traverse:
        rep.traverse = check_traverse(xml, path.parent, m, robot)
    if gravity:
        rep.gravity_finite, rep.gravity_drift = check_gravity(m)
    rep.duration_ms = int((time.time() - t0) * 1000)
    return rep


# ------------------------------------------------------------------ findings
def _mm(x: float) -> str:
    return f"{x * 1000:.1f} mm"


def findings(rep: SimReport) -> list[GateFinding]:
    """The report as gate findings, each with the evidence a fixer needs."""
    out: list[GateFinding] = []
    if not rep.compiled:
        out.append(GateFinding(gate=SIM_GATE, severity=Severity.ERROR, target="robot.urdf",
                               message=f"MuJoCo rejects the exported model: {rep.compile_error}",
                               data={"kind": "sim_compile"}))
        return out
    if rep.export_err_m is not None and rep.export_err_m > P.EXPORT_TOL_M:
        out.append(GateFinding(gate=SIM_GATE, severity=Severity.ERROR, target=rep.export_worst,
                               message=f"exported link '{rep.export_worst}' sits {_mm(rep.export_err_m)} from the "
                                       "harness FK at rest (exporter fault, not the agent's)",
                               data={"kind": "sim_export", "err_m": rep.export_err_m}))
    for c in rep.rest_contacts:
        out.append(GateFinding(gate=SIM_GATE, severity=Severity.ERROR, target=f"{c.a}|{c.b}",
                               message=f"in the physics model links '{c.a}' and '{c.b}' start {_mm(c.depth_m)} inside "
                                       f"each other at rest, near ({c.pos[0]:.3f}, {c.pos[1]:.3f}, {c.pos[2]:.3f}) m",
                               fix_hint="separate them by 1-3 mm at that point (move or shrink the piece in model.py); "
                                        "a moving part needs clearance, not contact",
                               data={"kind": "sim_rest_collision", "depth_m": c.depth_m, "pos": c.pos}))
    for c in rep.below_floor:
        out.append(GateFinding(gate=SIM_GATE, severity=Severity.WARN, target=c.b,
                               message=f"link '{c.b}' reaches {_mm(c.depth_m)} below the floor (z = 0) at rest",
                               fix_hint="lift it so its lowest point is at z = 0",
                               data={"kind": "sim_below_floor", "depth_m": c.depth_m}))
    for t in rep.traverse:
        if t.arrived:
            continue
        unit = "m" if t.type == "prismatic" else "rad"
        if t.blew_up:
            msg = f"joint '{t.joint}' driven to its {t.side} limit makes the simulation diverge"
            hint = "check its axis, pivot and limits; a link with near-zero volume has near-zero mass"
            kind = "sim_unstable"
        else:
            where = "; ".join(f"'{b.a}' vs '{b.b}' {_mm(b.depth_m)} at ({b.pos[0]:.3f}, {b.pos[1]:.3f}, {b.pos[2]:.3f})"
                              for b in t.blockers[:2]) or "no contact (check the joint's limits / coupling)"
            msg = (f"joint '{t.joint}' cannot be driven to its {t.side} limit {t.target:g} {unit}: it stops at "
                   f"{t.reached_q:g} {unit} ({0 if t.frac is None else t.frac:.0%} of the way) — blocked by {where}")
            hint = ("give the moving part 1-3 mm clearance along its WHOLE path at that point, or bring the limit in "
                    "to where it really stops; the visual sweep tolerates 2 mm of overlap, a physics engine does not")
            kind = "sim_collision_jam"
        out.append(GateFinding(gate=SIM_GATE, severity=Severity.ERROR, target=t.joint, message=msg, fix_hint=hint,
                               data={"kind": kind, "side": t.side, "target": t.target, "reached": t.reached_q,
                                     "blockers": [b.model_dump() for b in t.blockers]}))
    if rep.gravity_finite is False:
        out.append(GateFinding(gate=SIM_GATE, severity=Severity.ERROR, target="model",
                               message="the model diverges under gravity with no actuation",
                               data={"kind": "sim_unstable"}))
    if not out:
        n = len(rep.traverse)
        out.append(GateFinding(gate=SIM_GATE, severity=Severity.INFO, target="model",
                               message=f"physics check passed: compiles, no rest interpenetration, {n} joint drive(s) "
                                       "reach their limits", data={"kind": "sim_pass"}))
    return out


def gate_report(rep: SimReport) -> GateReport:
    return GateReport.of(SIM_GATE, findings(rep), duration_ms=rep.duration_ms)
