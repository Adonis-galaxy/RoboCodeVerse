"""A manipulation sandbox in which a coding agent PROVES a generated articulated asset is operable.

The idea is EmbodiedSWE's (a coding agent writes ``solve(env)``; a hidden grader re-runs it from
fresh, randomised starts): instead of our scripted grasp planner deciding whether a door can be
opened, an agent writes the manipulation, and a passing ``solve`` is an existence proof that SOME
manipulation operates the part.  A failing one is evidence, not proof, so the agent also leaves a
report of what physically stopped it.

The embodiment is the scripted tests' Franka-like parallel gripper (``gripper._gripper_xml``) on a
free joint, held by an impedance controller that is a wrench on the GRIPPER body only, capped at
:data:`MAX_FORCE_N` / :data:`MAX_TORQUE_NM`.  No command pushes harder than an arm could, and the
object moves only through contact.  The object is the sim package (``package.export_sim_package``)
as exported: its masses, joint dynamics and collision pieces are what is being tested.

Frames: Z-up, metres, the object's front faces -Y (``conventions``).  Gripper frame: origin between
the pads, +z = approach (the palm sits behind, at -z), +x = the closing axis.

Only the methods in :data:`PUBLIC_API` are part of the contract; the grader hands ``solve`` an object
exposing those and nothing else.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from pathlib import Path

import numpy as np

DT_RECORD = 0.04               # s between recorded trajectory samples (25 Hz)
MAX_FORCE_N = 100.0            # the controller's force cap: what an arm sustains at the end effector
MAX_TORQUE_NM = 10.0           # ... and its torque cap (a Franka wrist joint: 12 N·m)
KP, KD = 3000.0, 190.0         # translational impedance (N/m, N·s/m): 100 N at 33 mm of error
KP_ROT, KD_ROT = 60.0, 2.2     # rotational impedance (N·m/rad, N·m·s/rad)
MAX_SPEED_M_S = 0.5            # the controller's reference moves toward the target at most this fast ...
MAX_SPEED_RAD_S = 2.0          # ... and turns at most this fast: no launching a part by an impact
                               # (pilot 2026-10-03: a 23 kg lid thrown open by a full-speed upward strike)
TOOL_MASS_KG = 3.0             # effective end-effector mass (gravity compensated)
TOOL_INERTIA = 0.02            # kg·m² about every axis
FINGER_MAX_WIDTH_M = 0.08      # opening between the pads, fully open
SUCCESS_FRAC = 0.8             # of the goal stroke (the scripted test's criterion)
START_CLEARANCE_M = (0.15, 0.30)  # the gripper starts this far outside the object's bounding box

PUBLIC_API = ("describe", "joints", "joint_info", "q", "links", "link_pose", "link_pieces", "bbox", "tool_pose",
              "finger_width", "contacts", "tool_wrench", "time", "progress", "render", "set_target", "step",
              "move_to", "set_width")


class TimeLimit(RuntimeError):
    """Simulated time ran out (``time_limit_s``)."""


def _mj():
    import mujoco

    return mujoco


def _rot_log(R: np.ndarray) -> np.ndarray:
    """Rotation vector (axis * angle) of a rotation matrix."""
    c = max(-1.0, min(1.0, (float(np.trace(R)) - 1.0) / 2.0))
    ang = math.acos(c)
    if ang < 1e-9:
        return np.zeros(3)
    if ang > math.pi - 1e-6:                      # 180°: the axis from the symmetric part
        k = int(np.argmax(np.diag(R)))
        v = R[:, k] + np.eye(3)[k]
        return v / np.linalg.norm(v) * ang
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return w / (2.0 * math.sin(ang)) * ang


def look_rotation(approach: Sequence[float], closing: Sequence[float] | None = None) -> np.ndarray:
    """Gripper orientation whose +z is ``approach`` and +x is (as close as possible to) ``closing``.
    Without ``closing`` the closing axis is horizontal."""
    z = np.asarray(approach, dtype=float)
    z = z / np.linalg.norm(z)
    x = np.asarray(closing, dtype=float) if closing is not None else np.cross([0.0, 0.0, 1.0], z)
    if np.linalg.norm(x - z * float(x @ z)) < 1e-6:
        x = np.cross([0.0, 1.0, 0.0], z) if abs(z[2]) > 0.9 else np.cross([0.0, 0.0, 1.0], z)
    x = x - z * float(x @ z)
    x = x / np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])


class ProbeEnv:
    """One asset, one task, one seeded start.  ``task``: ``{"joint", "direction", "q_start", "q_goal"}``."""

    def __init__(self, model_dir: Path | str, task: dict, *, seed: int = 0, time_limit_s: float = 60.0,
                 record: bool = True) -> None:
        from codeverse3d.sim import gripper as G

        mj = _mj()
        self._dir = Path(model_dir)
        self._task = dict(task)
        self._limit = float(time_limit_s)
        root = ET.fromstring((self._dir / "model.xml").read_text())
        wb = root.find("worldbody")
        assert wb is not None
        _mocap, g, act, _eq = G._gripper_xml()
        inertial = g.find("inertial")
        assert inertial is not None
        inertial.set("mass", str(TOOL_MASS_KG))
        inertial.set("diaginertia", " ".join([str(TOOL_INERTIA)] * 3))
        wb.append(g)
        cur = root.find("actuator")
        if cur is None:
            root.append(act)
        else:
            cur.extend(list(act))
        assets = {f"meshes/{p.name}": p.read_bytes() for p in (self._dir / "meshes").glob("*.obj")}
        self._m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"), assets)
        self._d = mj.MjData(self._m)
        m, d = self._m, self._d
        self._tool = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "gripper")
        self._tool_bodies = {self._tool} | {mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, f"finger_{s}") for s in "lr"}
        self._free_q = int(m.jnt_qposadr[mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, "gripper_free")])
        self._free_v = int(m.jnt_dofadr[mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, "gripper_free")])
        self._fing = [mj.mj_name2id(m, mj.mjtObj.mjOBJ_ACTUATOR, f"finger_{s}") for s in "lr"]
        self._fing_q = [int(m.jnt_qposadr[mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, f"finger_{s}")]) for s in "lr"]
        self._joints = [mj.mj_id2name(m, mj.mjtObj.mjOBJ_JOINT, k) for k in range(m.njnt)
                        if int(m.jnt_type[k]) in (int(mj.mjtJoint.mjJNT_HINGE), int(mj.mjtJoint.mjJNT_SLIDE))
                        and not (mj.mj_id2name(m, mj.mjtObj.mjOBJ_JOINT, k) or "").startswith("finger_")]
        self._tool_geoms = {k for k in range(m.ngeom) if int(m.geom_bodyid[k]) in self._tool_bodies}
        tool_root = {self._tool}
        self._links = [mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, b) for b in range(1, m.nbody)
                       if b not in self._tool_bodies and b not in tool_root]
        # the task's start state, then a collision-free random gripper start in front of the object
        d.qpos[self._qadr(self._task["joint"])] = float(self._task["q_start"])
        mj.mj_forward(m, d)
        lo, hi = self._asset_bbox()
        rng = np.random.default_rng(seed)
        centre, radius = (lo + hi) / 2, float(np.linalg.norm(hi - lo)) / 2
        for _ in range(200):
            az = math.radians(rng.uniform(-60.0, 60.0))
            el = math.radians(rng.uniform(0.0, 40.0))
            dirn = np.array([math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)])
            p = centre + dirn * (radius + rng.uniform(*START_CLEARANCE_M))
            p[2] = max(p[2], 0.08)
            R = look_rotation(centre - p)
            self._place(p, R)
            if not self._tool_touching():
                break
        self._target_p, self._target_R = self.tool_pose()
        self._ref_p, self._ref_R = self._target_p.copy(), self._target_R.copy()
        self._width = FINGER_MAX_WIDTH_M
        d.ctrl[self._fing] = self._width / 2
        for a in self._fing_q:
            d.qpos[a] = self._width / 2
        mj.mj_forward(m, d)
        self._t0 = float(d.time)
        self._record = record
        self.trajectory: list[dict] = []
        self._next_rec = 0.0
        self._sample()

    # ------------------------------------------------------------------ reading
    def describe(self) -> str:
        """The task in one paragraph."""
        t = self._task
        info = self.joint_info(t["joint"])
        unit = "m" if info["type"] == "slide" else "rad"
        return (f"Move joint '{t['joint']}' ({info['type']}, child link '{info['child']}') from {t['q_start']:.4f} "
                f"to {t['q_goal']:.4f} {unit} ({t['direction']}); success = at least {SUCCESS_FRAC:.0%} of that "
                f"stroke, still there when solve() returns and after 0.5 s more of simulation.")

    def joints(self) -> list[str]:
        """The object's movable joints (hinge or slide)."""
        return list(self._joints)

    def joint_info(self, name: str) -> dict:
        """type ('hinge'|'slide'), lower/upper limits, current q, axis and anchor in the world frame,
        parent and child link."""
        mj = _mj()
        m, d = self._m, self._d
        k = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, name)
        if k < 0 or name not in self._joints:
            raise KeyError(f"no object joint {name!r}; joints: {self._joints}")
        b = int(m.jnt_bodyid[k])
        lim = bool(m.jnt_limited[k])
        return {"type": "hinge" if int(m.jnt_type[k]) == int(mj.mjtJoint.mjJNT_HINGE) else "slide",
                "lower": float(m.jnt_range[k][0]) if lim else None, "upper": float(m.jnt_range[k][1]) if lim else None,
                "q": float(d.qpos[m.jnt_qposadr[k]]),
                "axis": np.array(d.xaxis[k]), "anchor": np.array(d.xanchor[k]),
                "child": mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, b),
                "parent": mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, int(m.body_parentid[b])) or "world"}

    def q(self, name: str) -> float:
        """Current value of an object joint (rad or m)."""
        return float(self._d.qpos[self._qadr(name)])

    def links(self) -> list[str]:
        """The object's links (bodies)."""
        return list(self._links)

    def link_pose(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """(position, 3x3 rotation) of a link's frame in the world."""
        b = self._body(name)
        return np.array(self._d.xpos[b]), np.array(self._d.xmat[b]).reshape(3, 3)

    def link_pieces(self, name: str) -> list[dict]:
        """The link's convex collision pieces, as world-frame oriented boxes:
        ``{"center", "half_extents" (along "axes"), "axes" (3x3, columns = box axes), "aabb" (lo, hi),
        "vertices" (world), "geom"}``."""
        import trimesh

        mj = _mj()
        m = self._m
        b = self._body(name)
        out = []
        for g in range(m.ngeom):
            if int(m.geom_bodyid[g]) != b or not (int(m.geom_contype[g]) or int(m.geom_conaffinity[g])):
                continue
            V = self._geom_vertices(g)
            if V is None or len(V) < 4:
                continue
            try:
                T, ext = trimesh.bounds.oriented_bounds(V)
            except Exception:  # noqa: BLE001 - degenerate piece: an axis-aligned box instead
                T, ext = np.eye(4), np.ptp(V, axis=0)
                T[:3, 3] = -V.mean(axis=0)
            Ti = np.linalg.inv(T)
            out.append({"center": Ti[:3, 3].copy(), "half_extents": np.asarray(ext) / 2, "axes": Ti[:3, :3].copy(),
                        "aabb": (V.min(axis=0), V.max(axis=0)), "vertices": V,
                        "geom": mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, g) or f"geom{g}"})
        return out

    def bbox(self) -> tuple[np.ndarray, np.ndarray]:
        """(lower corner, upper corner) of the whole object in the world, as it is now."""
        return self._asset_bbox()

    def tool_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """(position between the pads, 3x3 rotation) of the gripper."""
        return np.array(self._d.xpos[self._tool]), np.array(self._d.xmat[self._tool]).reshape(3, 3)

    def finger_width(self) -> float:
        """Current opening between the pads (m)."""
        return float(sum(self._d.qpos[a] for a in self._fing_q))

    def contacts(self) -> list[dict]:
        """Contacts between the gripper and the object: ``{"tool_geom", "link", "pos", "normal", "force_n"}``."""
        mj = _mj()
        m, d = self._m, self._d
        out, f6 = [], np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 in self._tool_geoms) == (g2 in self._tool_geoms):
                continue
            tg, og = (g1, g2) if g1 in self._tool_geoms else (g2, g1)
            mj.mj_contactForce(m, d, i, f6)
            out.append({"tool_geom": mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, tg),
                        "link": mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[og])) or "world",
                        "pos": np.array(c.pos), "normal": np.array(c.frame[:3]), "force_n": float(np.linalg.norm(f6[:3]))})
        return out

    def tool_wrench(self) -> tuple[np.ndarray, np.ndarray]:
        """(force N, torque N·m) the controller applies to the gripper right now (capped)."""
        w = np.array(self._d.xfrc_applied[self._tool])
        return w[:3], w[3:]

    def time(self) -> float:
        """Simulated seconds since the start."""
        return float(self._d.time) - self._t0

    def progress(self) -> float:
        """Fraction of the task's stroke achieved (1.0 = at the goal; success needs SUCCESS_FRAC)."""
        t = self._task
        span = float(t["q_goal"]) - float(t["q_start"])
        return (self.q(t["joint"]) - float(t["q_start"])) / span if span else 0.0

    def render(self, path: str | Path, views: Sequence[str] = ("front_right_high", "front_left_high", "top", "right"),
               size: int = 512) -> list[str]:
        """Picture the current state (gripper included) from named views; returns the PNG paths.
        Views: front, back, left, right, top, front_right_high, front_left_high, back_right_high, back_left_high,
        front_right_low, front_left_low (azimuth 0 = the object's front)."""
        from codeverse3d.conventions import ViewPreset
        from codeverse3d.sim.snapshot import render_state

        table = {"front": (0, 0), "right": (90, 0), "back": (180, 0), "left": (270, 0), "top": (0, 80),
                 "front_right_high": (45, 30), "front_left_high": (315, 30), "back_right_high": (135, 30),
                 "back_left_high": (225, 30), "front_right_low": (45, -20), "front_left_low": (315, -20)}
        vs = [ViewPreset(v, float(table[v][0]), float(table[v][1])) for v in views]
        rs = render_state(self._m, self._d, Path(path), views=vs, size=size)
        return [str(v.path) for v in rs.views]

    # ------------------------------------------------------------------ acting
    def set_target(self, pos: Sequence[float], R: np.ndarray | None = None, width: float | None = None) -> None:
        """Where the impedance controller pulls the gripper (and the finger opening); returns at once.
        The controller's reference approaches it at most MAX_SPEED_M_S / MAX_SPEED_RAD_S."""
        self._target_p = np.asarray(pos, dtype=float).copy()
        if R is not None:
            R = np.asarray(R, dtype=float)
            u, _, vt = np.linalg.svd(R)
            self._target_R = u @ vt
        if width is not None:
            self._width = float(min(max(width, 0.0), FINGER_MAX_WIDTH_M))
            self._d.ctrl[self._fing] = self._width / 2

    def step(self, seconds: float = 0.002) -> None:
        """Advance the simulation, the controller tracking the current target."""
        mj = _mj()
        m, d = self._m, self._d
        n = max(1, round(float(seconds) / m.opt.timestep))
        for _ in range(n):
            if self.time() > self._limit:
                raise TimeLimit(f"simulated time limit {self._limit:.0f} s reached")
            self._control()
            mj.mj_step(m, d)
            self._sample()

    def move_to(self, pos: Sequence[float], R: np.ndarray | None = None, width: float | None = None,
                duration: float = 1.0, settle: float = 0.2) -> None:
        """Move the target smoothly (smooth-step) from the current target to ``pos``/``R`` over ``duration``
        seconds, then hold for ``settle``.  The gripper lags the target under load: it is compliant."""
        p0, R0 = self._target_p.copy(), self._target_R.copy()
        p1 = np.asarray(pos, dtype=float)
        R1 = R0 if R is None else np.asarray(R, dtype=float)
        w = _rot_log(R1 @ R0.T)
        w0 = self._width
        n = max(1, round(duration / 0.01))
        for k in range(1, n + 1):
            s = k / n
            s = s * s * (3 - 2 * s)
            Rk = _rodrigues(w * s) @ R0
            self.set_target(p0 + (p1 - p0) * s, Rk, None if width is None else w0 + (width - w0) * s)
            self.step(0.01)
        if settle > 0:
            self.step(settle)

    def set_width(self, width: float, duration: float = 0.5) -> None:
        """Open/close the fingers (0 = closed, FINGER_MAX_WIDTH_M = open; a grasp stops at the part) and wait."""
        self.set_target(self._target_p, None, width)
        self.step(duration)

    # ------------------------------------------------------------------ internals
    def _control(self) -> None:
        d = self._d
        dt = float(self._m.opt.timestep)
        # the reference chases the target under the speed limits (a rate limiter, as an arm's planner would)
        dp = self._target_p - self._ref_p
        n = float(np.linalg.norm(dp))
        if n > MAX_SPEED_M_S * dt:
            dp *= MAX_SPEED_M_S * dt / n
        self._ref_p = self._ref_p + dp
        dw = _rot_log(self._target_R @ self._ref_R.T)
        a = float(np.linalg.norm(dw))
        if a > MAX_SPEED_RAD_S * dt:
            dw *= MAX_SPEED_RAD_S * dt / a
        self._ref_R = _rodrigues(dw) @ self._ref_R
        v_ref, w_ref = dp / dt, dw / dt
        p, R = np.array(d.xpos[self._tool]), np.array(d.xmat[self._tool]).reshape(3, 3)
        v = np.array(d.qvel[self._free_v:self._free_v + 3])
        w_local = np.array(d.qvel[self._free_v + 3:self._free_v + 6])
        w = R @ w_local                                   # free-joint angular velocity is in the body frame
        f = KP * (self._ref_p - p) + KD * (v_ref - v)
        tq = KP_ROT * _rot_log(self._ref_R @ R.T) + KD_ROT * (w_ref - w)
        nf, nt = float(np.linalg.norm(f)), float(np.linalg.norm(tq))
        if nf > MAX_FORCE_N:
            f *= MAX_FORCE_N / nf
        if nt > MAX_TORQUE_NM:
            tq *= MAX_TORQUE_NM / nt
        d.xfrc_applied[self._tool, :3] = f
        d.xfrc_applied[self._tool, 3:] = tq

    def _sample(self) -> None:
        if not self._record or self.time() + 1e-9 < self._next_rec:
            return
        self._next_rec = self.time() + DT_RECORD
        p, R = self.tool_pose()
        quat = np.zeros(4)
        _mj().mju_mat2Quat(quat, R.reshape(-1))
        self.trajectory.append({"t": round(self.time(), 4), "tool_pos": p.round(5).tolist(),
                                "tool_quat": quat.round(5).tolist(), "width": round(self.finger_width(), 5),
                                "q": {j: round(self.q(j), 5) for j in self._joints}})

    def _qadr(self, name: str) -> int:
        mj = _mj()
        k = mj.mj_name2id(self._m, mj.mjtObj.mjOBJ_JOINT, name)
        if k < 0:
            raise KeyError(f"no joint {name!r}")
        return int(self._m.jnt_qposadr[k])

    def _body(self, name: str) -> int:
        mj = _mj()
        b = mj.mj_name2id(self._m, mj.mjtObj.mjOBJ_BODY, name)
        if b < 0 or name not in self._links:
            raise KeyError(f"no object link {name!r}; links: {self._links}")
        return b

    def _geom_vertices(self, g: int) -> np.ndarray | None:
        mj = _mj()
        m, d = self._m, self._d
        if int(m.geom_type[g]) == int(mj.mjtGeom.mjGEOM_MESH):
            mid = int(m.geom_dataid[g])
            va, vn = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
            V = np.asarray(m.mesh_vert[va:va + vn], dtype=float)
        elif int(m.geom_type[g]) == int(mj.mjtGeom.mjGEOM_BOX):
            s = np.asarray(m.geom_size[g])
            V = np.array([[x, y, z] for x in (-s[0], s[0]) for y in (-s[1], s[1]) for z in (-s[2], s[2])])
        else:
            return None
        R = np.asarray(d.geom_xmat[g]).reshape(3, 3)
        return V @ R.T + np.asarray(d.geom_xpos[g])

    def _asset_bbox(self) -> tuple[np.ndarray, np.ndarray]:
        m = self._m
        pts = [V for g in range(m.ngeom)
               if g not in self._tool_geoms and int(m.geom_bodyid[g]) != 0
               and (int(m.geom_contype[g]) or int(m.geom_conaffinity[g]))
               and (V := self._geom_vertices(g)) is not None]
        P = np.vstack(pts) if pts else np.zeros((1, 3))
        return P.min(axis=0), P.max(axis=0)

    def _place(self, p: np.ndarray, R: np.ndarray) -> None:
        mj = _mj()
        quat = np.zeros(4)
        mj.mju_mat2Quat(quat, R.reshape(-1))
        self._d.qpos[self._free_q:self._free_q + 3] = p
        self._d.qpos[self._free_q + 3:self._free_q + 7] = quat
        self._d.qvel[self._free_v:self._free_v + 6] = 0.0
        mj.mj_forward(self._m, self._d)

    def _tool_touching(self) -> bool:
        d = self._d
        return any((int(d.contact[i].geom1) in self._tool_geoms) != (int(d.contact[i].geom2) in self._tool_geoms)
                   for i in range(d.ncon))


def _rodrigues(w: np.ndarray) -> np.ndarray:
    ang = float(np.linalg.norm(w))
    if ang < 1e-12:
        return np.eye(3)
    k = w / ang
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


class Api:
    """What ``solve(env)`` is handed: the public methods and nothing else (no model, no data)."""

    __slots__ = PUBLIC_API

    def __init__(self, env: ProbeEnv) -> None:
        for name in PUBLIC_API:
            object.__setattr__(self, name, getattr(env, name))

    def __setattr__(self, name, value):  # noqa: ANN001
        raise AttributeError("the env is read-only")


def task_for(model_dir: Path | str, joint: str, direction: str) -> dict:
    """The task dict for ``joint``/``direction`` with the scripted test's stroke (gripper._stroke)."""
    from codeverse3d.sim import gripper as G
    from codeverse3d.spatial.joints_model import load_urdf

    model_dir = Path(model_dir)
    urdf = next(model_dir.glob("*.urdf"), None)
    if urdf is None:
        raise FileNotFoundError(f"no URDF next to {model_dir / 'model.xml'}")
    robot = load_urdf(urdf, model_dir / "meshes")
    q_from, q_to = G._stroke(robot.joints[joint], "open" if direction == "press" else direction)
    return {"joint": joint, "direction": direction, "q_start": q_from, "q_goal": q_to}


def save_json(path: Path | str, obj: dict) -> None:
    Path(path).write_text(json.dumps(obj, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


# ---------------------------------------------------------------------- grading
#: a delivered solution that names any of these reaches past the Api (the model, the data, the
#: closure cells of its methods) — graded as illegitimate whatever the outcome
FORBIDDEN = ("import mujoco", "from mujoco", "__closure__", "__self__", "__func__", "cell_contents", "__globals__",
             "import gc", "gc.get_objects", "ctypes", "import inspect", "xfrc_applied", "qpos", "qvel", "._d", "._m",
             "object.__getattribute__", "sys.modules", "_target_p", "_target_R", "_limit")
HOLD_AFTER_S = 0.5


def scan_solution(solution_dir: Path | str) -> list[str]:
    """Forbidden tokens found in the delivered python files (``file: token``)."""
    hits = []
    for f in sorted(Path(solution_dir).rglob("*.py")):
        text = f.read_text(errors="replace")
        hits += [f"{f.name}: {tok}" for tok in FORBIDDEN if tok in text]
    return hits


def run_one(model_dir: Path | str, task: dict, solution_dir: Path | str, seed: int, *,
            time_limit_s: float = 60.0) -> dict:
    """One graded episode, in THIS process: fresh env, ``solve(Api(env))``, then HOLD_AFTER_S more."""
    import importlib.util
    import sys
    import time as _time
    import traceback

    env = ProbeEnv(model_dir, task, seed=seed, time_limit_s=time_limit_s)
    sol = Path(solution_dir)
    sys.path.insert(0, str(sol))
    status, err, t0 = "returned", "", _time.time()
    try:
        spec = importlib.util.spec_from_file_location(f"solve_seed{seed}", sol / "solve.py")
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.solve(Api(env))
    except TimeLimit:
        status = "time_limit"
    except Exception as e:  # noqa: BLE001 - the solution's own failure is a graded outcome
        status, err = "error", "".join(traceback.format_exception_only(type(e), e)).strip()[-600:]
    end = env.progress()
    env._limit = float("inf")
    env.step(HOLD_AFTER_S)
    held = env.progress()
    ok = status != "error" and end >= SUCCESS_FRAC and held >= SUCCESS_FRAC
    return {"seed": seed, "ok": ok, "status": status, "error": err, "progress_end": round(end, 4),
            "progress_held": round(held, 4), "sim_s": round(env.time(), 2), "wall_s": round(_time.time() - t0, 1),
            "trajectory": env.trajectory}


def grade(model_dir: Path | str, task: dict, solution_dir: Path | str, *, seeds: Sequence[int] = (1, 2, 3),
          time_limit_s: float = 60.0, wall_timeout_s: float = 900.0, need: int = 2) -> dict:
    """Each seed in a fresh subprocess (a crashing or hanging solution cannot take the grader with it).
    Pass = ``need`` of the seeds succeed and the solution never reaches past the Api."""
    import subprocess
    import sys
    import tempfile

    illegal = scan_solution(solution_dir)
    episodes = []
    for seed in seeds:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "ep.json"
            tf = Path(tmp) / "task.json"
            tf.write_text(json.dumps(task))
            cmd = [sys.executable, "-m", "codeverse3d.sim.probe_env", str(model_dir), str(tf), str(solution_dir),
                   str(seed), str(out), str(time_limit_s)]
            try:
                p = subprocess.run(cmd, capture_output=True, text=True, timeout=wall_timeout_s)
                ep = json.loads(out.read_text()) if out.is_file() else {
                    "seed": seed, "ok": False, "status": "crashed", "error": p.stderr[-600:]}
            except subprocess.TimeoutExpired:
                ep = {"seed": seed, "ok": False, "status": "wall_timeout", "error": f"> {wall_timeout_s:.0f} s wall"}
        episodes.append(ep)
    n_ok = sum(e["ok"] for e in episodes)
    return {"pass": n_ok >= need and not illegal, "n_ok": n_ok, "n": len(episodes), "illegal": illegal,
            "episodes": episodes}


if __name__ == "__main__":
    import sys

    md, tf, sd, sd_seed, out_path, lim = sys.argv[1:7]
    save_json(out_path, run_one(md, json.loads(Path(tf).read_text()), sd, int(sd_seed), time_limit_s=float(lim)))
