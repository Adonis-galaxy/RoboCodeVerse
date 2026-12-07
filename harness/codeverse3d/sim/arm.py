"""Arm-in-the-loop interaction tests: a REAL arm from MuJoCo Menagerie opens / closes a joint.

DEMO ONLY (owner, 2026-10-03): what a particular arm can reach says little about the asset, so this is
not a metric and not a gate; sim-ready stays the floating gripper (and floating hands).  Kept for the
final demo videos.

The floating gripper of :mod:`codeverse3d.sim.gripper` answers "is there something to hold, and
does the part follow at a reasonable force"; it ignores everything an arm adds — reach from a
plausible base, inverse kinematics along the whole stroke (a drawer's straight line, a door's arc),
joint limits, the arm's links hitting the object, and the joints' torque limits.  This test keeps
the gripper module's contact planning (the same grasp / push / twist candidates and the same stroke)
and replaces the floating hand with an arm:

1. **placement** — base positions in front of the contact (a few distances, angles and pedestal
   heights; a base that overlaps the object is skipped).
2. **kinematics** — mink differential IK on the arm's tool point (``ArmSpec.tcp``) through pregrasp,
   grasp and the stroke, the asset's joints frozen at the stroke's pose, the arm's links (fingers
   excepted) kept off the asset by a collision-avoidance limit.  A grasp backs off along the approach
   until the open hand is clear of the object (the gripper test's search, with this hand's pads).
3. **dynamics** — the arm's own position actuators (Menagerie gains and torque limits) replay the IK
   joint path with the asset joint free and every other joint held; success = the joint travels
   ``gripper.SUCCESS_FRAC`` of the commanded stroke.

Arms are data (:data:`ARMS`); the Menagerie checkout is an argument (``menagerie``) — nothing here
downloads anything.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field

from codeverse3d.sim import gripper as G
from codeverse3d.spatial.joints_model import Robot, fk


def _mj():
    import mujoco

    return mujoco


def _mink():
    import mink

    return mink


@dataclass(frozen=True)
class ArmSpec:
    """One arm + hand from Menagerie, as this test needs it."""

    name: str
    xml: str                                    # relative to the Menagerie root
    tcp_body: str                               # the tool point lives on this body ...
    tcp_offset: tuple[float, float, float]      # ... at this offset (pad centre between the fingertips)
    #: R_tcp = R_gripper @ M with M = hand_from_gripper (row-major), R_gripper = gripper._frame (x closing, z approach)
    hand_from_gripper: tuple[tuple[float, float, float], ...]
    joints: tuple[str, ...]
    actuators: tuple[str, ...]
    grip_actuator: str
    grip_open: float
    grip_closed: float
    finger_joints: tuple[str, ...]
    finger_open_q: float                        # per finger, fully open
    finger_bodies: tuple[str, ...]              # bodies that may touch the asset (hand included)
    home: tuple[float, ...]
    shoulder_z: float                           # shoulder height above the base
    reach_m: float
    pad_half_depth: float                       # fingertip pad half-extent along the approach
    pad_inset: float                            # pad face offset: gap between pads = 2 (q + pad_inset)
    #: the hand's closing stiffness (N per m of the actuated length), None = the Menagerie value.  The
    #: Menagerie Panda hand is a 100 N/m spring: ~1 N on an 18 mm handle, which a real Franka hand
    #: (70 N continuous) would never be — the grasp then slips under any pull
    grip_stiffness: float | None = None


ARMS: dict[str, ArmSpec] = {
    "panda": ArmSpec(
        name="panda", xml="franka_emika_panda/panda.xml", tcp_body="hand", tcp_offset=(0.0, 0.0, 0.1034),
        hand_from_gripper=((0.0, 1.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        joints=tuple(f"joint{i}" for i in range(1, 8)), actuators=tuple(f"actuator{i}" for i in range(1, 8)),
        grip_actuator="actuator8", grip_open=255.0, grip_closed=0.0,
        finger_joints=("finger_joint1", "finger_joint2"), finger_open_q=0.04,
        finger_bodies=("hand", "left_finger", "right_finger"),
        home=(0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853), shoulder_z=0.333, reach_m=0.855,
        pad_half_depth=0.0085, pad_inset=0.0015, grip_stiffness=4000.0),
}

PREFIX = "arm/"
IK_POS_TOL_M, IK_ROT_TOL_RAD = 0.006, math.radians(4.0)
PENETRATION_TOL_M = 0.001
#: a start pose is accepted only if it would still be clear this much deeper along the approach: a fingertip
#: resting ON the panel behind a handle drags on it and stalls the closing fingers (nightstand, 2026-10-03)
START_CLEARANCE_M = 0.003
DISTANCES_M = (0.55, 0.45, 0.70, 0.85)
ANGLES_DEG = (0.0, 30.0, -30.0, 60.0, -60.0)   # a door's arc often wants the base on its opening side
PEDESTALS_M = (0.0, 0.3, 0.6, 0.9, 1.2)
MAX_PLACEMENTS = 16
STROKE_WAYPOINTS = 10


class ArmResult(BaseModel):
    arm: str
    joint: str
    direction: str
    affordance: str = ""
    ok: bool = False
    stage: str = "no_contact"     # no_contact | placement | ik | dynamics | done
    note: str = ""
    contact: G.Contact | None = None
    base: list[float] | None = Field(default=None, description="base position (x, y, pedestal height) and yaw (rad)")
    ik_err_mm: float | None = None
    frac: float = 0.0
    peak_effort_frac: float = 0.0  # highest |actuator force| / force limit during the stroke
    tried: int = 0
    attempts: list[str] = Field(default_factory=list)


class ArmReport(BaseModel):
    arm: str
    results: list[ArmResult] = Field(default_factory=list)

    @property
    def scored(self) -> list[ArmResult]:
        return [r for r in self.results if r.affordance != "spinner"]

    @property
    def interactable(self) -> bool:
        return bool(self.scored) and all(r.ok for r in self.scored)


@dataclass
class _Placement:
    base: np.ndarray       # x, y, z (= pedestal height)
    yaw: float


# ------------------------------------------------------------------ scene
def _yaw_quat(yaw: float) -> list[float]:
    return [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]


def build_scene(model_xml: Path, arm: ArmSpec, menagerie: Path, pl: _Placement):
    """Asset model + arm at ``pl`` (on a pedestal box when it is raised).  The asset model turns
    MuJoCo's parent filter off (its own rule is explicit excludes), so the arm's tree gets its
    parent/child excludes back here, plus the hand's fingers against each other."""
    mj = _mj()
    spec = mj.MjSpec.from_file(str(model_xml))
    a = mj.MjSpec.from_file(str(menagerie / arm.xml))
    a.body(arm.tcp_body).add_site(name="tcp", pos=list(arm.tcp_offset))
    for k in list(a.keys):
        a.delete(k)
    # a real arm's controller compensates gravity, and the torque that costs counts against the
    # joint limits: gravcomp routed through the actuators (actgravcomp) is both.  Without it the
    # position servos sag a few mm, the coupled fingers meet a handle off-centre, one pad touches,
    # and nothing is held (nightstand, 2026-10-03)
    for b in a.bodies:
        if b.name != "world":
            b.gravcomp = 1.0
    for jn in a.joints:
        jn.actgravcomp = True
    if arm.grip_stiffness is not None:
        g = a.actuator(arm.grip_actuator)
        k, span = float(arm.grip_stiffness), float(arm.grip_open - arm.grip_closed)
        full = float(g.gainprm[0]) * span / -float(g.biasprm[1])   # the actuated length at grip_open
        g.gainprm[0] = k * full / span
        g.biasprm[1], g.biasprm[2] = -k, -0.1 * k
    pairs = [(b.name, b.parent.name) for b in a.bodies if b.name != "world" and b.parent is not None
             and b.parent.name != "world"]
    first = next(b.name for b in a.bodies if b.name != "world")
    if pl.base[2] > 1e-6:
        spec.worldbody.add_geom(name="arm_pedestal", type=mj.mjtGeom.mjGEOM_BOX,
                                size=[0.12, 0.12, pl.base[2] / 2], pos=[pl.base[0], pl.base[1], pl.base[2] / 2],
                                rgba=[0.35, 0.35, 0.38, 1.0])
    frame = spec.worldbody.add_frame(pos=pl.base.tolist(), quat=_yaw_quat(pl.yaw))
    spec.attach(a, prefix=PREFIX, frame=frame)
    for c, p in pairs:
        spec.add_exclude(bodyname1=PREFIX + c, bodyname2=PREFIX + p)
    fingers = [f for f in arm.finger_bodies if f != arm.tcp_body]
    for i, f1 in enumerate(fingers):
        for f2 in fingers[i + 1:]:
            spec.add_exclude(bodyname1=PREFIX + f1, bodyname2=PREFIX + f2)
    spec.add_exclude(bodyname1="world", bodyname2=PREFIX + first)   # the base stands on floor / pedestal
    return spec.compile()


class _Ids:
    def __init__(self, m, arm: ArmSpec, robot: Robot):
        mj = _mj()
        self.joint = [mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, PREFIX + n) for n in arm.joints]
        self.qadr = [int(m.jnt_qposadr[k]) for k in self.joint]
        self.finger_q = [int(m.jnt_qposadr[mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, PREFIX + n)]) for n in arm.finger_joints]
        self.act = [mj.mj_name2id(m, mj.mjtObj.mjOBJ_ACTUATOR, PREFIX + n) for n in arm.actuators]
        self.grip = mj.mj_name2id(m, mj.mjtObj.mjOBJ_ACTUATOR, PREFIX + arm.grip_actuator)
        self.tcp = mj.mj_name2id(m, mj.mjtObj.mjOBJ_SITE, PREFIX + "tcp")
        names = {b: mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, b) or "" for b in range(m.nbody)}
        self.arm_bodies = {b for b, n in names.items() if n.startswith(PREFIX)}
        #: the base and the first link: what stands there whatever pose the arm takes
        self.base_bodies = set(sorted(self.arm_bodies)[:2])
        self.hand_bodies = {mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, PREFIX + n) for n in arm.finger_bodies}
        arm_dofs = {int(m.jnt_dofadr[mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, PREFIX + n)])
                    for n in (*arm.joints, *arm.finger_joints)}
        self.asset_dofs = [d for d in range(m.nv) if d not in arm_dofs]
        collides = [g for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]]
        self.link_geoms = [g for g in collides if m.geom_bodyid[g] in self.arm_bodies - self.hand_bodies]
        self.asset_geoms = [g for g in collides if m.geom_bodyid[g] not in self.arm_bodies
                            and int(m.geom_type[g]) != int(mj.mjtGeom.mjGEOM_PLANE)
                            and (mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, g) or "") != "arm_pedestal"]
        self.asset_joint = {n: mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, n) for n in robot.joints}


def _set_asset(m, q: np.ndarray, ids: _Ids, pose: dict[str, float]) -> None:
    for n, v in pose.items():
        k = ids.asset_joint.get(n, -1)
        if k is not None and k >= 0:
            q[m.jnt_qposadr[k]] = v


def _arm_asset_penetration(m, d, ids: _Ids, *, bodies: set[int] | None = None) -> float:
    """Deepest penetration between ``bodies`` (default: every arm body) and the asset (not the floor)."""
    bodies = ids.arm_bodies if bodies is None else bodies
    asset = set(ids.asset_geoms)
    worst = 0.0
    for i in range(d.ncon):
        c = d.contact[i]
        b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
        if (b1 in bodies and c.geom2 in asset) or (b2 in bodies and c.geom1 in asset):
            worst = max(worst, -float(c.dist))
    return worst


# ------------------------------------------------------------------ placements
def placements(point: np.ndarray, approach: np.ndarray, arm: ArmSpec) -> list[_Placement]:
    """Bases in front of the contact, best first: the approach's horizontal direction (straight down
    or up: the object's front, -Y), a few distances and side angles, a pedestal that puts the
    contact near shoulder height; only bases whose shoulder can reach the contact."""
    ah = np.array([approach[0], approach[1], 0.0])
    if np.linalg.norm(ah) < 0.3:
        ah = np.array([0.0, 1.0, 0.0])          # a top-down approach: stand at the front (-Y) looking +Y
    ah /= np.linalg.norm(ah)
    out: list[tuple[float, _Placement]] = []
    for dist in DISTANCES_M:
        for ang in ANGLES_DEG:
            c, s = math.cos(math.radians(ang)), math.sin(math.radians(ang))
            dirv = np.array([c * ah[0] - s * ah[1], s * ah[0] + c * ah[1], 0.0])
            for h in PEDESTALS_M:
                base = np.array([point[0] - dirv[0] * dist, point[1] - dirv[1] * dist, h])
                shoulder = base + np.array([0.0, 0.0, arm.shoulder_z])
                if np.linalg.norm(point - shoulder) > 0.92 * arm.reach_m:
                    continue
                cost = abs(point[2] - shoulder[2]) + 0.5 * abs(dist - DISTANCES_M[0]) + 0.002 * abs(ang)
                out.append((cost, _Placement(base=base, yaw=math.atan2(dirv[1], dirv[0]))))
    out.sort(key=lambda x: x[0])
    return [p for _, p in out[:MAX_PLACEMENTS]]


# ------------------------------------------------------------------ kinematics
class _IK:
    def __init__(self, m, ids: _Ids, q0: np.ndarray):
        mink = _mink()
        self.m, self.ids = m, ids
        self.cfg = mink.Configuration(m)
        self.cfg.update(q0)
        self.tcp = mink.FrameTask(PREFIX + "tcp", "site", position_cost=1.0, orientation_cost=0.5)
        self.post = mink.PostureTask(m, cost=1e-3)
        self.post.set_target(q0.copy())
        self.freeze = mink.DofFreezingTask(m, dof_indices=ids.asset_dofs)
        self.limits = [mink.ConfigurationLimit(m)]
        if ids.link_geoms and ids.asset_geoms:
            self.limits.append(mink.CollisionAvoidanceLimit(
                m, geom_pairs=[(ids.link_geoms, ids.asset_geoms)],
                minimum_distance_from_collisions=0.01, collision_detection_distance=0.08))

    def solve(self, p: np.ndarray, R: np.ndarray, *, iters: int = 400, dt: float = 0.02) -> tuple[float, float]:
        mink = _mink()
        self.tcp.set_target(mink.SE3.from_rotation_and_translation(mink.SO3.from_matrix(R), p))
        for _ in range(iters):
            try:
                v = mink.solve_ik(self.cfg, [self.tcp, self.post], dt, "daqp", damping=1e-3, limits=self.limits,
                                  constraints=[self.freeze])
            except mink.NoSolutionFound:
                # infeasible collision constraint: the arm is already inside the object (its start pose
                # overlaps it) — one step under the joint limits alone moves it out
                try:
                    v = mink.solve_ik(self.cfg, [self.tcp, self.post], dt, "daqp", damping=1e-3,
                                      limits=self.limits[:1], constraints=[self.freeze])
                except mink.NoSolutionFound:
                    break
            self.cfg.integrate_inplace(v, dt)
            e = self.tcp.compute_error(self.cfg)
            if np.linalg.norm(e[:3]) < 0.4 * IK_POS_TOL_M and np.linalg.norm(e[3:]) < 0.4 * IK_ROT_TOL_RAD:
                break
        e = self.tcp.compute_error(self.cfg)
        return float(np.linalg.norm(e[:3])), float(np.linalg.norm(e[3:]))

    def set_asset(self, pose: dict[str, float]) -> None:
        q = self.cfg.q.copy()
        _set_asset(self.m, q, self.ids, pose)
        self.cfg.update(q)


# ------------------------------------------------------------------ the test
def _candidates(robot: Robot, pkg_dir: Path, joint: str, direction: str, pose0: dict[str, float],
                sign: float) -> list[G.Contact]:
    j = robot.joints[joint]
    twists = G.plan_twists(robot, pkg_dir, j, pose0)
    if direction == "press":
        return G.plan_pushes(robot, pkg_dir, j, pose0, sign)[:4]
    if direction == "open":
        return twists + G.plan_grasps(robot, pkg_dir, j, pose0, sign)
    return twists + G.plan_pushes(robot, pkg_dir, j, pose0, sign)[:3] + G.plan_grasps(robot, pkg_dir, j, pose0, sign)


def run_arm_test(model_xml: Path | str, robot: Robot, joint: str, direction: str, arm: ArmSpec, menagerie: Path,
                 *, max_candidates: int = 4) -> ArmResult:
    mj = _mj()
    model_xml, menagerie = Path(model_xml), Path(menagerie)
    j = robot.joints[joint]
    q_from, q_to = G._stroke(j, "open" if direction == "press" else direction)
    res = ArmResult(arm=arm.name, joint=joint, direction=direction)
    if abs(q_to - q_from) < 1e-6:
        res.note = "joint has no range on this side"
        return res
    pose0 = G._mimic_pose(robot, joint, q_from)
    cands = _candidates(robot, model_xml.parent, joint, direction, pose0, 1.0 if q_to > q_from else -1.0)
    if not cands:
        res.note = "nothing on the moving part to grasp or push"
        return res
    M = np.asarray(arm.hand_from_gripper, dtype=float)    # row-major; its columns are the hand axes in the gripper frame
    T0 = fk(robot, pose0)
    hold_names = [n for n, jj in robot.joints.items() if jj.movable]
    moving = set(G._mimic_pose(robot, joint, 0.0))
    for c in cands[:max_candidates]:
        R_g = G._frame(c)
        R_tcp = R_g @ M
        p, a = np.asarray(c.point, dtype=float), np.asarray(c.approach, dtype=float)
        push = c.kind == "push"
        for pl in placements(p, a, arm):
            res.tried += 1
            tag = f"{c.kind}@{c.link}#{c.piece} base=({pl.base[0]:.2f},{pl.base[1]:.2f},h{pl.base[2]:.1f})"
            try:
                m = build_scene(model_xml, arm, menagerie, pl)
            except Exception as e:  # noqa: BLE001 — a scene that will not compile is this placement's failure
                res.attempts.append(f"{tag}: scene failed: {e}"[:200])
                continue
            ids = _Ids(m, arm, robot)
            d = mj.MjData(m)
            q0 = m.qpos0.copy()
            for adr, v in zip(ids.qadr, arm.home, strict=True):
                q0[adr] = v
            for adr in ids.finger_q:
                q0[adr] = 0.0 if push else arm.finger_open_q
            _set_asset(m, q0, ids, {n: pose0.get(n, 0.0) for n in hold_names})
            d.qpos[:] = q0
            mj.mj_forward(m, d)
            if _arm_asset_penetration(m, d, ids, bodies=ids.base_bodies) > PENETRATION_TOL_M:
                res.attempts.append(f"{tag}: the arm's base overlaps the object")
                continue
            ik = _IK(m, ids, q0)
            # ---- the start pose: a grasp backs off along -approach until the open hand is clear
            open_q = 0.0 if push else min(arm.finger_open_q, c.width_m / 2.0 + 0.015)
            if push:
                starts = [p - a * (arm.pad_half_depth + G.PUSH_STANDOFF_M)]
            else:
                max_back = max(0.0, arm.pad_half_depth + c.depth_m / 2.0 - G.MIN_PAD_OVERLAP_M)
                starts = [p - a * b for b in np.arange(0.0, max_back + 1e-9, G.GRASP_BACKOFF_STEP_M)]
            ik.solve(p - a * G.PREGRASP_BACKOFF_M, R_tcp)
            start, err = None, None
            for sp in starts:
                err = ik.solve(sp, R_tcp)
                if not (err[0] < IK_POS_TOL_M and err[1] < IK_ROT_TOL_RAD):
                    continue
                clear = True
                for extra in ((0.0,) if push else (0.0, START_CLEARANCE_M)):
                    if extra:
                        ik.solve(sp + a * extra, R_tcp, iters=100)
                    qq = ik.cfg.q.copy()
                    for adr in ids.finger_q:
                        qq[adr] = open_q
                    d.qpos[:] = qq
                    mj.mj_forward(m, d)
                    clear = clear and _arm_asset_penetration(m, d, ids) <= PENETRATION_TOL_M
                if clear:
                    start = sp
                    break
            if start is None:
                res.stage = "ik"
                res.attempts.append(f"{tag}: no reachable collision-free start pose "
                                    f"(IK {1000 * (err[0] if err else 0):.0f} mm)")
                continue
            p_drive = start + a * (G.PUSH_STANDOFF_M + G.PUSH_PRESS_M) if push else start
            T_rel = np.linalg.inv(T0[c.link]) @ np.vstack([np.column_stack([R_g, p_drive]), [0, 0, 0, 1]])

            def path(t, c=c, T_rel=T_rel):
                q = q_from + (q_to - q_from) * t
                Gm = fk(robot, G._mimic_pose(robot, joint, q))[c.link] @ T_rel
                return Gm[:3, 3], Gm[:3, :3] @ M

            # ---- IK through the whole motion
            way: list[tuple[str, np.ndarray, np.ndarray, float | None]] = [
                ("pregrasp", start - a * G.PREGRASP_BACKOFF_M, R_tcp, None), ("start", start, R_tcp, None)]
            if push:
                way.append(("press", p_drive, R_tcp, None))
            way += [(f"s{t:.2f}", *path(t), t) for t in np.linspace(1.0 / STROKE_WAYPOINTS, 1.0, STROKE_WAYPOINTS)]
            ik = _IK(m, ids, q0)
            traj, worst = [], 0.0
            for name, wp, wr, t in way:
                if t is not None:
                    ik.set_asset(G._mimic_pose(robot, joint, q_from + (q_to - q_from) * t))
                e = ik.solve(wp, wr)
                worst = max(worst, e[0])
                traj.append((name, np.array([ik.cfg.q[adr] for adr in ids.qadr]), e))
            bad = [(n, e) for n, _, e in traj if e[0] > IK_POS_TOL_M or e[1] > IK_ROT_TOL_RAD]
            res.ik_err_mm = round(1000 * worst, 1)
            if bad:
                res.stage = "ik"
                n, e = bad[0]
                res.attempts.append(f"{tag}: IK cannot follow the motion at {n} ({1000 * e[0]:.0f} mm, "
                                    f"{math.degrees(e[1]):.0f} deg)")
                continue
            # ---- replay with the arm's own actuators
            ok, frac, effort, note = _replay(m, ids, arm, robot, joint, q_from, q_to, traj, q0, pose0, hold_names,
                                             moving, push=push, open_q=open_q)
            res.stage, res.contact, res.frac, res.peak_effort_frac = "dynamics", c, round(frac, 4), round(effort, 3)
            res.base = [round(float(pl.base[0]), 3), round(float(pl.base[1]), 3), round(float(pl.base[2]), 3),
                        round(pl.yaw, 4)]
            if ok:
                res.ok, res.stage, res.note = True, "done", ""
                return res
            res.attempts.append(f"{tag}: {note}")
            res.note = note
    if not res.note:
        res.note = res.attempts[-1].split(": ", 1)[-1] if res.attempts else "no placement could be tried"
    return res


def _replay(m, ids: _Ids, arm: ArmSpec, robot: Robot, joint: str, q_from: float, q_to: float, traj, q0: np.ndarray,
            pose0: dict[str, float], hold_names: Sequence[str], moving: Iterable[str], *, push: bool,
            open_q: float) -> tuple[bool, float, float, str]:
    mj = _mj()
    d = mj.MjData(m)
    d.qpos[:] = q0
    for adr, v in zip(ids.qadr, traj[0][1], strict=True):
        d.qpos[adr] = v
    _set_asset(m, d.qpos, ids, {n: pose0.get(n, 0.0) for n in hold_names})
    mj.mj_forward(m, d)
    hold = []
    for n in hold_names:
        k = ids.asset_joint.get(n, -1)
        if k is not None and k >= 0 and n not in set(moving):
            hold.append((int(m.jnt_qposadr[k]), int(m.jnt_dofadr[k]), float(pose0.get(n, 0.0))))
    jadr = int(m.jnt_qposadr[ids.asset_joint[joint]])
    lim = np.array([max(abs(m.actuator_forcerange[a][0]), abs(m.actuator_forcerange[a][1])) or np.inf for a in ids.act])
    grip_open = arm.grip_open if open_q >= arm.finger_open_q - 1e-6 else \
        arm.grip_closed + (arm.grip_open - arm.grip_closed) * open_q / arm.finger_open_q
    effort = [0.0]

    def drive(target: np.ndarray, grip: float, seconds: float, *, track: bool = False) -> bool:
        n = max(1, int(seconds / m.opt.timestep))
        start = np.array([d.qpos[a] for a in ids.qadr])
        for i in range(n):
            s = min(1.0, (i + 1) / (0.8 * n))
            d.ctrl[ids.act] = start + (target - start) * (3 * s * s - 2 * s * s * s)
            d.ctrl[ids.grip] = grip
            mj.mj_step(m, d)
            for qa, da, val in hold:
                d.qpos[qa], d.qvel[da] = val, 0.0
            if not (np.all(np.isfinite(d.qpos)) and np.all(np.isfinite(d.qvel))):
                return False
            if track:
                effort[0] = max(effort[0], float(np.max(np.abs(d.actuator_force[ids.act]) / lim)))
        return True

    grip = arm.grip_closed if push else grip_open
    if not (drive(traj[0][1], grip, 1.0) and drive(traj[1][1], grip, 1.5)):
        return False, 0.0, 0.0, "diverged on approach"
    first = 2
    if push:
        if not drive(traj[2][1], grip, 0.6):
            return False, 0.0, 0.0, "diverged while pressing"
        first = 3
    else:
        if not drive(traj[1][1], arm.grip_closed, 1.0):
            return False, 0.0, 0.0, "diverged while closing the hand"
        grip = arm.grip_closed
    speed = G.MAX_SPEED_M_S if robot.joints[joint].type == "prismatic" else G.MAX_SPEED_RAD_S
    total = min(max(abs(q_to - q_from) / speed, G.ACTUATE_MIN_S), G.ACTUATE_MAX_S)
    seg = total / max(1, len(traj) - first)
    for k in range(first, len(traj)):
        if not drive(traj[k][1], grip, seg, track=True):
            return False, 0.0, effort[0], "diverged during the stroke"
    if not drive(traj[-1][1], grip, G.HOLD_S, track=True):
        return False, 0.0, effort[0], "diverged while holding"
    frac = (float(d.qpos[jadr]) - q_from) / (q_to - q_from)
    if frac >= G.SUCCESS_FRAC:
        return True, frac, effort[0], ""
    sat = " (actuators at their torque limit)" if effort[0] > 0.98 else ""
    return False, frac, effort[0], f"the part followed {100 * frac:.0f} % of the stroke{sat}"


def run_arm_suite(model_xml: Path | str, robot: Robot, arm: ArmSpec, menagerie: Path) -> ArmReport:
    """Every independent joint, the tasks its affordance calls for (gripper.TASKS), with this arm."""
    rep = ArmReport(arm=arm.name)
    pkg = Path(model_xml).parent
    for j in robot.independent_joints():
        kind = G.affordance(robot, pkg, j)
        for direction in G.TASKS[kind]:
            if kind == "spinner":
                r = ArmResult(arm=arm.name, joint=j.name, direction=direction, note="spinner: reported, not scored")
            else:
                r = run_arm_test(model_xml, robot, j.name, direction, arm, menagerie)
            r.affordance = kind
            rep.results.append(r)
    return rep


__all__ = ["ARMS", "ArmReport", "ArmResult", "ArmSpec", "build_scene", "placements", "run_arm_suite", "run_arm_test"]
