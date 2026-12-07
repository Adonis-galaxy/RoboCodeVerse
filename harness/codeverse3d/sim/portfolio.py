"""A manipulation PORTFOLIO: a task is doable when SOME reasonable manipulation does it.

The parallel-jaw test (:mod:`codeverse3d.sim.gripper`) with a Franka-sized hand is one way to open a
drawer, not the only one; when it fails the failure may be the hand's, not the asset's (owner,
2026-10-03: "if it passes a few of them, at least one manipulation can operate it, so the asset is
fine").  Each scored task is tried in order, stopping at the first success:

* ``franka``   the STRICT test (``gripper.run_gripper_test``, Franka-sized hand) — reported separately
* ``order``    the same after opening the movable part that was in the way (a door before its rack,
               a latch before its lid, a lid before the seat under it)
* ``slim``     slim long fingers (``gripper.PROFILES``)          ┐ each with the ``order`` preset
* ``wide``     a 140 mm stroke hand                               │ when one was found
* ``slow``     the Franka hand at half the stroke speed           │
* ``suction``  a 40 mm vacuum cup on a flat face, pulling along   ┘
               its axis, holding at most ``SUCTION_MAX_N``
Physical limits stay: ``gripper.MAX_PULL_N`` at the end effector, the cup's vacuum force.  A task that
no method does is the asset's.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field

from codeverse3d.sim import gripper as G
from codeverse3d.sim.mjcf import EXTERNAL_CONAFFINITY, EXTERNAL_CONTYPE
from codeverse3d.spatial.joints_model import Robot, fk

METHODS: tuple[str, ...] = ("franka", "declared", "order", "push", "slim", "wide", "slow", "suction")
CUP_RADIUS_M = 0.02
SUCTION_MAX_N = 75.0            # -60 kPa over a 40 mm cup: 60e3 * pi * 0.02^2
SUCTION_MIN_ALIGN = 0.7         # the facet normal along the motion: the cup pulls along its own axis
SUCTION_MAX_CANDIDATES = 6
CUP_STANDOFF_M = 0.001
SLOW = 0.5


# ------------------------------------------------------------------ suction
def plan_suction(robot: Robot, pkg_dir: Path, j, q0: dict[str, float], sign: float) -> list[G.Contact]:
    """Flat faces of the moving part, at least the cup's area with margin, whose outward normal points
    where the part moves (sign of q): the cup lands on them and pulls along its axis.  Best first: the
    larger lever on a hinge, then the larger face."""
    pieces, axis, pivot = G._world_pieces(robot, pkg_dir, j, q0)
    out: list[tuple[float, G.Contact]] = []
    for pc in pieces:
        if pc.lever_rel < G.MIN_LEVER_FRAC:
            continue
        m = pc.mesh
        for k, faces in enumerate(m.facets):
            area = float(m.facets_area[k])
            if area < 1.5 * math.pi * CUP_RADIUS_M ** 2:
                continue
            n = np.asarray(m.facets_normal[k], dtype=float)
            tri = m.triangles[faces]
            w = m.area_faces[faces]
            p = (tri.mean(axis=1) * w[:, None]).sum(axis=0) / w.sum()
            v = sign * G._velocity(j, axis, pivot, p)
            if float(np.linalg.norm(v)) < 1e-9 or float(n @ G._unit(v)) < SUCTION_MIN_ALIGN:
                continue
            e1, _ = G._plane_basis(-n)
            c = G.Contact(kind="suction", link=pc.link, piece=pc.index, point=p.tolist(), approach=(-n).tolist(),
                          closing=e1.tolist(), score=pc.lever_rel * area)
            out.append((pc.lever_rel * 10 + area, c))
    out.sort(key=lambda t: -t[0])
    return [c for _, c in out]


def _cup_xml(model_xml: Path, links: list[str]) -> str:
    """The asset + a vacuum cup on the same mocap weld as the gripper (same body/joint/weld names, so the
    gripper module's helpers drive it), with one inactive weld per link it may attach to."""
    root = ET.fromstring(Path(model_xml).read_text())
    wb = root.find("worldbody")
    assert wb is not None
    ct, ca = str(EXTERNAL_CONTYPE), str(EXTERNAL_CONAFFINITY)
    ET.SubElement(wb, "body", {"name": "grip_target", "mocap": "true", "pos": "0 0 2"})
    g = ET.SubElement(wb, "body", {"name": "gripper", "pos": "0 0 2", "gravcomp": "1"})
    ET.SubElement(g, "freejoint", {"name": "gripper_free"})
    ET.SubElement(g, "inertial", {"pos": "0 0 -0.05", "mass": "0.5", "diaginertia": "0.001 0.001 0.001"})
    ET.SubElement(g, "geom", {"name": "cup", "type": "cylinder", "size": f"{CUP_RADIUS_M} 0.006", "pos": "0 0 -0.006",
                              "contype": ct, "conaffinity": ca, "friction": "1.0 0.02 0.001", "rgba": "0.1 0.1 0.1 1"})
    ET.SubElement(g, "geom", {"name": "cup_stem", "type": "cylinder", "size": "0.012 0.05", "pos": "0 0 -0.062",
                              "contype": ct, "conaffinity": ca, "rgba": "0.3 0.3 0.35 1"})
    eq = root.find("equality")
    if eq is None:
        eq = ET.SubElement(root, "equality")
    ET.SubElement(eq, "weld", {"name": "grip_weld", "body1": "grip_target", "body2": "gripper",
                               "solref": "0.004 1", "solimp": "0.95 0.99 0.001"})
    for ln in links:
        ET.SubElement(eq, "weld", {"name": f"suction__{ln}", "body1": "gripper", "body2": ln, "active": "false",
                                   "solref": "0.004 1", "solimp": "0.95 0.99 0.001"})
    return ET.tostring(root, encoding="unicode")


def _cup_penetration(s: G._Sim) -> float:
    mj = G._mj()
    m, d = s.m, s.d
    gb = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "gripper")
    worst = 0.0
    for i in range(d.ncon):
        c = d.contact[i]
        if (int(m.geom_bodyid[c.geom1]) == gb) != (int(m.geom_bodyid[c.geom2]) == gb):
            worst = max(worst, -float(c.dist))
    return worst


def _cup_path_obstruction(m, robot: Robot, joint: str, q_from: float, q_to: float, path, group_bodies: set[int],
                          preset: dict[str, float]) -> float:
    """gripper._path_obstruction for the cup (no fingers)."""
    mj = G._mj()
    d = mj.MjData(m)
    gb = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "gripper")
    adr = int(m.jnt_qposadr[mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, "gripper_free")])
    worst = 0.0
    for t in np.linspace(0.0, 1.0, G.PATH_CHECK_STEPS):
        d.qpos[:] = m.qpos0
        for name, q in {**preset, **G._mimic_pose(robot, joint, q_from + (q_to - q_from) * float(t))}.items():
            k = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, name)
            if k >= 0:
                d.qpos[m.jnt_qposadr[k]] = q
        pos, R = path(float(t))
        d.qpos[adr:adr + 3], d.qpos[adr + 3:adr + 7] = pos, G._quat(R)
        mj.mj_forward(m, d)
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            if (b1 == gb) == (b2 == gb):
                continue
            other = b2 if b1 == gb else b1
            if other not in group_bodies:
                worst = max(worst, -float(c.dist))
    return worst


def _activate_weld(m, d, eq_id: int, b1: int, b2: int) -> None:
    """Switch an inactive weld on at the CURRENT relative pose of its bodies (relpose = body2 in body1)."""
    mj = G._mj()
    p1, p2 = np.asarray(d.xpos[b1]), np.asarray(d.xpos[b2])
    q1, q2 = np.asarray(d.xquat[b1]), np.asarray(d.xquat[b2])
    R1 = np.asarray(d.xmat[b1]).reshape(3, 3)
    q1inv = np.zeros(4)
    mj.mju_negQuat(q1inv, q1)
    qrel = np.zeros(4)
    mj.mju_mulQuat(qrel, q1inv, q2)
    m.eq_data[eq_id, 0:3] = 0.0
    m.eq_data[eq_id, 3:6] = R1.T @ (p2 - p1)
    m.eq_data[eq_id, 6:10] = qrel
    m.eq_data[eq_id, 10] = 1.0
    d.eq_active[eq_id] = 1


def _eq_rows(m, d, eq_id: int) -> list[int]:
    mj = G._mj()
    return [i for i in range(d.nefc) if int(d.efc_type[i]) == int(mj.mjtConstraint.mjCNSTR_EQUALITY)
            and int(d.efc_id[i]) == eq_id]


def _eq_force(m, d, eq_id: int) -> float:
    """The weld's translational force: what the vacuum has to hold."""
    rows = _eq_rows(m, d, eq_id)
    return float(np.linalg.norm([d.efc_force[i] for i in rows[:3]])) if rows else 0.0


def run_suction_test(model_xml: Path | str, robot: Robot, joint: str, direction: str = "open", *,
                     preset: dict[str, float] | None = None, speed: float = 1.0) -> G.GripperResult:
    mj = G._mj()
    model_xml = Path(model_xml)
    j = robot.joints[joint]
    q_from, q_to = G._stroke(j, "open" if direction == "press" else direction)
    res = G.GripperResult(joint=joint, direction=direction, ok=False, stage="no_contact", commanded=q_to - q_from)
    if abs(q_to - q_from) < 1e-6:
        res.note = "joint has no range on this side"
        return res
    preset = dict(preset or {})
    pose0 = {**preset, **G._mimic_pose(robot, joint, q_from)}
    cands = plan_suction(robot, model_xml.parent, j, pose0, 1.0 if q_to > q_from else -1.0)[:SUCTION_MAX_CANDIDATES]
    if not cands:
        res.note = "no flat face for a suction cup that the motion pulls along"
        return res
    group = G.moving_group(robot, j)
    m = mj.MjModel.from_xml_string(_cup_xml(model_xml, group),
                                   {f"meshes/{p.name}": p.read_bytes() for p in (model_xml.parent / "meshes").glob("*.obj")})
    qadr = int(m.jnt_qposadr[mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, joint)])
    group_bodies = {mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, n) for n in group} - {-1}
    cup = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "gripper")
    T0 = fk(robot, pose0)
    for tried, c in enumerate(cands, start=1):
        res.candidates_tried = tried
        d = mj.MjData(m)
        s = G._Sim(m, d, {}, [])
        for jj in robot.joints.values():
            k = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, jj.name)
            if jj.movable and k >= 0:
                d.qpos[m.jnt_qposadr[k]] = pose0.get(jj.name, 0.0)
                s.hold.append((int(m.jnt_qposadr[k]), int(m.jnt_dofadr[k]), float(pose0.get(jj.name, 0.0))))
        R, p, a = G._frame(c), np.asarray(c.point, dtype=float), np.asarray(c.approach, dtype=float)
        G._set_gripper(s, p - a * 0.002, R)
        mj.mj_forward(m, d)
        if _cup_penetration(s) > 0.0005:
            res.stage, res.note = "approach", "no collision-free start pose for the cup at this face"
            res.attempts.append(f"suction@{c.link}#{c.piece}: {res.note}")
            continue

        def path_from(T_rel, c=c):
            def along(t):
                q = q_from + (q_to - q_from) * G.smooth_step(t)
                Gm = fk(robot, {**preset, **G._mimic_pose(robot, joint, q)})[c.link] @ T_rel
                return Gm[:3, 3], Gm[:3, :3]
            return along

        path = path_from(np.linalg.inv(T0[c.link]) @ np.vstack([np.column_stack([R, p]), [0, 0, 0, 1]]))
        if _cup_path_obstruction(m, robot, joint, q_from, q_to, path, group_bodies, preset) > G.MAX_PATH_OBSTRUCTION_M:
            res.stage, res.note = "approach", "the cup would hit the object along the stroke"
            res.attempts.append(f"suction@{c.link}#{c.piece}: {res.note}")
            continue
        G._set_gripper(s, p - a * G.PREGRASP_BACKOFF_M, R)
        mj.mj_forward(m, d)
        # the cup stops CUP_STANDOFF_M short of the face: a cup welded on while touching fights its own contact
        # (an internal force the weld reads as pull), the vacuum seal is the weld itself
        stop = CUP_STANDOFF_M
        if not G._step(s, G.APPROACH_S, path=lambda t, p=p, a=a, R=R, stop=stop:
                       (p - a * (stop + (G.PREGRASP_BACKOFF_M - stop) * (1 - t)), R)):
            res.stage, res.note = "approach", "diverged on approach"
            continue
        eq_id = mj.mj_name2id(m, mj.mjtObj.mjOBJ_EQUALITY, f"suction__{c.link}")
        _activate_weld(m, d, eq_id, cup, mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, c.link))
        # drive the cup from where it IS on the part, not where it was planned: a planned-vs-actual offset
        # would be held by the weld as a standing internal force and read as pull
        T_cup = np.eye(4)
        T_cup[:3, :3], T_cup[:3, 3] = np.asarray(d.xmat[cup]).reshape(3, 3), np.asarray(d.xpos[cup])
        path = path_from(np.linalg.inv(T0[c.link]) @ T_cup)
        moving_q = {int(m.jnt_qposadr[k]) for k in (mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, n)
                                                    for n in G._mimic_pose(robot, joint, 0.0)) if k >= 0}
        s.hold = [h for h in s.hold if h[0] not in moving_q]
        res.stage, res.contact = "actuate", c
        v_max = (G.MAX_SPEED_M_S if j.type == "prismatic" else G.MAX_SPEED_RAD_S) * speed
        actuate_s = min(max(abs(q_to - q_from) / v_max, G.ACTUATE_MIN_S), G.ACTUATE_MAX_S / min(1.0, speed))
        dof = int(m.jnt_dofadr[mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, joint)])
        lever = G._lever(robot, j, pose0, c)
        tool, effort, cup_peak, nseg, ok, arrived = 0.0, 0.0, 0.0, 25, True, False
        for k in range(nseg):
            tools, cups, efforts = [], [], []
            for i in range(G.EFFORT_SAMPLES):
                if not G._step(s, actuate_s / nseg / G.EFFORT_SAMPLES,
                               path=lambda t, k=k, i=i, n=nseg, path=path: path((k + (i + t) / G.EFFORT_SAMPLES) / n)):
                    ok = False
                    break
                tools.append(G._weld_force(s))
                cups.append(_eq_force(m, d, eq_id))
                efforts.append(abs(G.efc_effort(m, d, _eq_rows(m, d, eq_id), dof)))
            if not ok:
                break
            if not arrived:
                tool = max(tool, float(np.median(tools)))
                cup_peak = max(cup_peak, float(np.median(cups)))
                effort = max(effort, float(np.median(efforts)))
                arrived = (float(d.qpos[qadr]) - q_from) / (q_to - q_from) >= G.SUCCESS_FRAC
        ok = ok and G._step(s, G.HOLD_S, path=lambda t, path=path: path(1.0))
        m.eq_data[eq_id] = 0.0                       # the model is shared by the next candidate
        if not ok:
            res.note = "diverged while actuating"
            return res
        res.travelled = float(d.qpos[qadr]) - q_from
        res.frac = round(res.travelled / (q_to - q_from), 4)
        res.tool_force_n = round(tool, 2)
        res.peak_force_n, res.peak_torque_nm = G.effort_at_grasp(j, effort, lever)
        within, limit_note = G.effort_within_limits(G.affordance(robot, model_xml.parent, j), res.peak_force_n,
                                                    res.peak_torque_nm)
        res.ok = res.frac >= G.SUCCESS_FRAC and within and cup_peak <= SUCTION_MAX_N
        res.stage, res.note = "done", ""
        if not res.ok:
            res.jammed_against = G._pressed_against(s, group_bodies)
            if cup_peak > SUCTION_MAX_N and not res.jammed_against:
                res.note = f"the cup lets go: the part pulls {cup_peak:.0f} N on it (vacuum holds {SUCTION_MAX_N:.0f} N)"
            else:
                res.note = G.failure_note(res.frac, False, within and cup_peak <= SUCTION_MAX_N, limit_note,
                                          res.jammed_against)
        return res
    return res


# ------------------------------------------------------------------ the portfolio
class MethodAttempt(BaseModel):
    method: str
    ok: bool
    note: str = ""
    peak_force_n: float = 0.0


class InteractionResult(BaseModel):
    joint: str
    direction: str
    affordance: str = ""
    strict_ok: bool                      # the Franka-hand gripper test alone
    ok: bool                             # some method did it
    passed_by: str = ""
    opened_first: str = ""               # the movable part the ``order`` preset opened
    attempts: list[MethodAttempt] = Field(default_factory=list)


class InteractionReport(BaseModel):
    results: list[InteractionResult] = Field(default_factory=list)

    @property
    def scored(self) -> list[InteractionResult]:
        return [r for r in self.results if r.affordance != "spinner"]

    @property
    def ok(self) -> bool:
        return bool(self.scored) and all(r.ok for r in self.scored)

    @property
    def strict_ok(self) -> bool:
        return bool(self.scored) and all(r.strict_ok for r in self.scored)


def _owner_joint(robot: Robot, link: str, exclude: set[str]) -> str | None:
    for j in robot.independent_joints():
        if j.name not in exclude and link in G.moving_group(robot, j):
            return j.name
    return None


def _open_pose(robot: Robot, joint: str) -> dict[str, float]:
    _, q_to = G._stroke(robot.joints[joint], "open")
    return G._mimic_pose(robot, joint, q_to)


def run_interaction_task(model_xml: Path | str, robot: Robot, joint: str, direction: str, kind: str,
                         methods: tuple[str, ...] = METHODS, first_open: list[str] | None = None) -> InteractionResult:
    strict = G.run_gripper_test(model_xml, robot, joint, direction)
    res = InteractionResult(joint=joint, direction=direction, affordance=kind, strict_ok=strict.ok, ok=strict.ok,
                            passed_by="franka" if strict.ok else "",
                            attempts=[MethodAttempt(method="franka", ok=strict.ok, note=strict.note,
                                                    peak_force_n=strict.peak_force_n)])
    if strict.ok:
        return res
    preset: dict[str, float] = {}
    # declared: the joints the real product needs opened first (the generator's / a spec's operation order)
    pre = [jn for jn in (first_open or []) if jn in robot.joints and jn != joint and robot.joints[jn].movable]
    if "declared" in methods and pre:
        dpose: dict[str, float] = {}
        for jn in pre:
            dpose.update(_open_pose(robot, jn))
        r = G.run_gripper_test(model_xml, robot, joint, direction, preset=dpose)
        res.attempts.append(MethodAttempt(method="declared:" + ",".join(pre), ok=r.ok, note=r.note,
                                          peak_force_n=r.peak_force_n))
        if r.ok:
            res.ok, res.passed_by, res.opened_first = True, "declared", ",".join(pre)
            return res
        preset, res.opened_first = dpose, ",".join(pre)
    if "order" in methods and not preset:
        own = set(G.moving_group(robot, robot.joints[joint]))
        others: list[str] = []
        for b in [*strict.blocked_by, *strict.jammed_against]:
            if b in own:
                continue
            oj = _owner_joint(robot, b, {joint})
            if oj and oj not in others:
                others.append(oj)
        for oj in others[:2]:
            r = G.run_gripper_test(model_xml, robot, joint, direction, preset=_open_pose(robot, oj))
            res.attempts.append(MethodAttempt(method=f"order:{oj}", ok=r.ok, note=r.note, peak_force_n=r.peak_force_n))
            if r.ok:
                res.ok, res.passed_by, res.opened_first = True, "order", oj
                return res
        if others:
            preset, res.opened_first = _open_pose(robot, others[0]), others[0]
    for meth in methods:
        if meth in ("franka", "order", "declared"):
            continue
        if meth == "push":
            if direction != "open":
                continue
            r = G.run_gripper_test(model_xml, robot, joint, direction, preset=preset or None, push_open=True)
            res.attempts.append(MethodAttempt(method="push", ok=r.ok, note=r.note, peak_force_n=r.peak_force_n))
            if r.ok:
                res.ok, res.passed_by = True, "push"
                return res
            continue
        if meth in ("slim", "wide"):
            with G.gripper_profile(meth):
                r = G.run_gripper_test(model_xml, robot, joint, direction, preset=preset or None)
        elif meth == "slow":
            r = G.run_gripper_test(model_xml, robot, joint, direction, preset=preset or None, speed=SLOW)
        elif meth == "suction":
            if direction == "press":
                continue
            r = run_suction_test(model_xml, robot, joint, direction, preset=preset or None)
        else:
            continue
        res.attempts.append(MethodAttempt(method=meth, ok=r.ok, note=r.note, peak_force_n=r.peak_force_n))
        if r.ok:
            res.ok, res.passed_by = True, meth
            return res
    return res


def run_interaction_suite(model_xml: Path | str, robot: Robot, methods: tuple[str, ...] = METHODS,
                          first_open: dict[str, list[str]] | None = None) -> InteractionReport:
    """Every independent joint, the tasks its affordance calls for (gripper.TASKS), through the portfolio.
    ``first_open``: joint → the joints the real product needs opened first (declared or from a spec)."""
    rep = InteractionReport()
    pkg = Path(model_xml).parent
    for j in robot.independent_joints():
        kind = G.affordance(robot, pkg, j)
        for direction in G.TASKS[kind]:
            if kind == "spinner":
                rep.results.append(InteractionResult(joint=j.name, direction=direction, affordance=kind,
                                                     strict_ok=False, ok=False))
                continue
            rep.results.append(run_interaction_task(model_xml, robot, j.name, direction, kind, methods,
                                                    first_open=(first_open or {}).get(j.name)))
    return rep
