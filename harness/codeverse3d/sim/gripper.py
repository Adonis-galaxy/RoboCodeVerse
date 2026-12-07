"""Gripper interaction tests: can a parallel-jaw gripper open and close each mechanism?

The gripper is a floating Franka-hand-sized parallel jaw (80 mm max opening, 70 N per finger,
rubber pads, palm long along the closing axis) welded to a mocap target — the end effector of
an ideal arm, so the test asks about the ASSET (is there something to hold or push, does it
move when pulled or pushed, does it stay in hand) and not about arm reachability.  Gravity is
on; the asset's base is fixed as exported.

Per independent joint:

* **open** = rest → 90 % of the way to the far limit, by a GRASP (pulling needs a hold):
  a *handle grasp* closes the fingers across a part thin enough to fit, approaching against
  the motion; an *edge pinch* closes them across a panel's thickness at the edge farthest from
  the hinge (the top edge of a drawer front).
* **close** = back from 90 % to rest, by a PUSH with the closed fingertips on the first surface
  the motion meets — how a hand closes a drawer — and a grasp if no push works.

Candidates come from the geometry alone (the convex collision pieces of the moving link group
at the start pose), ranked by leverage (hinges) and protrusion; the first whose start pose is
collision-free and (for a grasp) closes into a two-pad hold is executed.  The asset is held
still until then, so a lid propped open does not fall shut while the gripper approaches.  The
mocap then carries the contact along the joint's own FK trajectory; the verdict is the
fraction of the commanded stroke the joint travelled (≥ SUCCESS_FRAC) and the peak EFFORT the
gripper put into the joint: the generalized force its contacts apply along the tested joint, read
as torque for a knob (≤ MAX_TWIST_NM) and as the force at the grasp point otherwise (≤ MAX_PULL_N —
what an arm sustains at the end effector).  The force on the gripper's own weld is reported beside
it (``tool_force_n``) but does not decide: it also counts the gripper rubbing the fixed body and the
squeeze of a grasp, which no mechanism needs (2026-10-03: an oven dial "needing" 834 N was the pads
grinding on the panel).  The stroke follows a smooth-step profile, so the part is accelerated the
way an arm would, not by a velocity jump.
"""

from __future__ import annotations

import contextlib
import logging
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import trimesh
from pydantic import BaseModel, Field

from codeverse3d.sim.mjcf import EXTERNAL_CONAFFINITY, EXTERNAL_CONTYPE, weld_groups
from codeverse3d.spatial.joints_model import Joint, Robot, fk

log = logging.getLogger(__name__)

# ------------------------------------------------------------------ gripper geometry (Franka-hand-like)
FINGER_TRAVEL_M = 0.04          # per finger: 80 mm max opening
FINGER_FORCE_N = 70.0
PAD = (0.009, 0.004, 0.020)     # pad half-sizes: along closing (x) · width (y) · depth along approach (z)
FINGER_LEN_M = 0.055            # palm face → fingertip
PALM = (0.10, 0.03, 0.02)       # palm half-sizes: long along the closing axis (x), as a Franka hand
PAD_FRICTION = "1.5 0.02 0.001"
PAD_SOLREF = "0.002 1"          # the stiffest stable contact at a 1 ms step (timeconst >= 2 dt)
PAD_SOLIMP = "0.99 0.999 0.0005"
PREGRASP_BACKOFF_M = 0.10
APPROACH_S, CLOSE_S, HOLD_S = 0.6, 0.6, 0.5
#: the stroke is driven at robot-like speed (a heavy arm swung 160 degrees in 2 s measures the test's
#: acceleration, not the mechanism's resistance): duration = stroke / speed, clamped
MAX_SPEED_RAD_S, MAX_SPEED_M_S = 0.6, 0.15
ACTUATE_MIN_S, ACTUATE_MAX_S = 1.5, 8.0
STROKE_FRAC = 0.9               # command 90 % of the range
SUCCESS_FRAC = 0.8              # ... and require 80 % of THAT to be travelled
MAX_HANDLE_THICKNESS_M = 0.07   # fits between the pads with margin
GRASP_BACKOFF_STEP_M = 0.002    # a shallower grasp is searched in these steps ...
MIN_PAD_OVERLAP_M = 0.004       # ... while the pads still overlap the part by this much (a fingertip pinch)
MAX_PULL_N = 100.0              # what an arm like a Franka can sustain at the end effector
MAX_TWIST_NM = 3.0              # what fingertips twist by friction (a stove knob takes 0.1-0.5 N·m)
MIN_EFFORT_LEVER_M = 0.01       # effort → force at the grasp: lever arms below 1 cm count as 1 cm
EFFORT_SAMPLES = 8              # per stroke segment; its MEDIAN counts: a resistance lasts, an impact does not
                                # (2026-10-03: fingertips hitting a door at stroke speed read 28 kN for one step)
MIN_LEVER_FRAC = 0.5            # hinge contacts: at least half the best lever arm on the moving part
MAX_PAD_PENETRATION_M = 0.005   # a "grasp" with the pads 5+ mm inside the part is a collision, not a hold
PUSH_STANDOFF_M = 0.003         # fingertips this far from the surface before a push starts
PUSH_PRESS_M = 0.004            # ... and driven this far into it while pushing
TWIST_MAX_RADIUS_M = 0.06       # a moving part within this radius of its axis is a knob / dial / tap: twist it
TWIST_GRIP_DEPTH_M = 0.02       # ... held by its outer 20 mm
BUTTON_MAX_TRAVEL_M = 0.015     # a prismatic stroke shorter than this is a button: pressed, never pulled
WIDTH_SEARCH_STEPS = 12         # closing direction searched every 15° in the plane ⟂ approach
LOCAL_PROTRUSION_RADIUS_M = 0.10  # a handle is "outermost" against the part within this lateral radius
PATH_CHECK_STEPS = 12           # kinematic poses checked along the stroke before a candidate is executed
MAX_PATH_OBSTRUCTION_M = 0.003  # the gripper may graze, not plough through, what it does not hold
#: a TWIST start must stay clear this much deeper along the approach: a knob that protrudes less than the
#: pads are deep let the pads rest on the panel and grind on it the whole turn (834 N on a 19 g dial, 2026-10-03)
TWIST_START_CLEARANCE_M = 0.003


@dataclass(frozen=True)
class GripperProfile:
    """One parallel-jaw hand: the module's geometry constants as a set (``gripper_profile`` swaps them)."""

    name: str
    finger_travel_m: float      # per finger
    finger_force_n: float
    pad: tuple[float, float, float]
    finger_len_m: float
    palm: tuple[float, float, float]
    max_handle_m: float


#: the hands a portfolio tries: a Franka hand (the default and the STRICT metric), the same with slim long
#: fingers, and a wide 140 mm stroke (Robotiq 2F-140-like)
PROFILES: dict[str, GripperProfile] = {
    "franka": GripperProfile("franka", 0.04, 70.0, (0.009, 0.004, 0.020), 0.055, (0.10, 0.03, 0.02), 0.07),
    "slim": GripperProfile("slim", 0.04, 70.0, (0.0045, 0.004, 0.020), 0.09, (0.05, 0.015, 0.015), 0.07),
    "wide": GripperProfile("wide", 0.07, 125.0, (0.010, 0.011, 0.020), 0.065, (0.075, 0.035, 0.03), 0.13),
}


@contextlib.contextmanager
def gripper_profile(profile: GripperProfile | str):
    """Run every test inside with ``profile``'s hand.  The planners and the MJCF builder read the module's
    geometry constants at call time, so this swaps those (one profile at a time per process)."""
    p = PROFILES[profile] if isinstance(profile, str) else profile
    g = globals()
    names = ("FINGER_TRAVEL_M", "FINGER_FORCE_N", "PAD", "FINGER_LEN_M", "PALM", "MAX_HANDLE_THICKNESS_M")
    old = {k: g[k] for k in names}
    g.update(FINGER_TRAVEL_M=p.finger_travel_m, FINGER_FORCE_N=p.finger_force_n, PAD=p.pad,
             FINGER_LEN_M=p.finger_len_m, PALM=p.palm, MAX_HANDLE_THICKNESS_M=p.max_handle_m)
    try:
        yield p
    finally:
        g.update(old)


class Contact(BaseModel):
    kind: str                   # "handle" | "edge" | "push" | "twist"
    link: str
    piece: int
    point: list[float]          # world, at the start pose: grasp centre, or the pushed surface point
    approach: list[float]       # unit, world: the gripper moves along this into the contact
    closing: list[float]        # unit, world: fingers close along this (push: the pad row direction)
    width_m: float = 0.0        # part thickness between the pads (grasps)
    depth_m: float = 0.0        # part extent along the approach (how deep the pads can bite)
    score: float = 0.0


class GripperResult(BaseModel):
    joint: str
    direction: str              # "open" | "close" | "press"
    affordance: str = ""        # "door" | "slider" | "knob" | "button" | "spinner"
    ok: bool
    stage: str                  # "no_contact" | "approach" | "close" | "actuate" | "done"
    contact: Contact | None = None
    commanded: float = 0.0      # joint stroke commanded (rad or m)
    travelled: float = 0.0
    frac: float = 0.0
    peak_force_n: float = 0.0   # the effort as a force at the grasp point (N)
    peak_torque_nm: float = 0.0  # the effort as a torque about a hinge axis (N·m; 0 for a slide)
    tool_force_n: float = 0.0   # the force on the gripper's own weld (diagnostic, see the module doc)
    slipped: bool = False
    note: str = ""
    candidates_tried: int = 0
    attempts: list[str] = Field(default_factory=list)   # one line per candidate that did not work out
    #: what was in the way: bodies the gripper hit at blocked start poses, and bodies the moving part
    #: was pressed against when the stroke fell short or needed too much force (a portfolio opens a
    #: movable one first and tries again)
    blocked_by: list[str] = Field(default_factory=list)
    jammed_against: list[str] = Field(default_factory=list)


class GripperReport(BaseModel):
    results: list[GripperResult] = Field(default_factory=list)

    @property
    def scored(self) -> list[GripperResult]:
        """The tasks that count: every manipulation affordance (a spinner — a turntable, a fan rotor —
        is reported, never scored: nobody opens it)."""
        return [r for r in self.results if r.affordance != "spinner"]

    @property
    def ok(self) -> bool:
        return bool(self.scored) and all(r.ok for r in self.scored)


# ------------------------------------------------------------------ geometry helpers
def _mj():
    import mujoco

    return mujoco


def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v


def _plane_basis(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    e1 = _unit(np.cross(a, [0.0, 0.0, 1.0]) if abs(a[2]) < 0.9 else np.cross(a, [1.0, 0.0, 0.0]))
    return e1, np.cross(a, e1)


def _width(verts: np.ndarray, d: np.ndarray) -> float:
    x = verts @ d
    return float(x.max() - x.min())


def _world_axis(j: Joint, T: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """(axis unit vector, a point on the axis) in world for ``j`` at the FK pose ``T``."""
    Tc = T[j.child]
    return _unit(Tc[:3, :3] @ j.axis), Tc[:3, 3].copy()


def _velocity(j: Joint, axis: np.ndarray, pivot: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Point velocity at ``p`` for dq = +1."""
    return axis.copy() if j.type == "prismatic" else np.cross(axis, p - pivot)


def moving_group(robot: Robot, j: Joint) -> list[str]:
    g = weld_groups(robot)
    return [n for n in robot.links if g[n] == g[j.child]]


def _pieces(pkg_dir: Path, link: str) -> list[trimesh.Trimesh]:
    files = sorted((pkg_dir / "meshes").glob(f"{link}__c*.obj"), key=lambda q: int(q.stem.rsplit("__c", 1)[1]))
    return [trimesh.load(p, force="mesh", process=False) for p in files]


@dataclass
class _Piece:
    link: str
    index: int
    mesh: trimesh.Trimesh       # world, start pose
    center: np.ndarray
    lever_rel: float
    v_hat: np.ndarray           # +q motion direction at the centre


def _world_pieces(robot: Robot, pkg_dir: Path, j: Joint, q0: dict[str, float]) -> tuple[list[_Piece], np.ndarray, np.ndarray]:
    T = fk(robot, q0)
    axis, pivot = _world_axis(j, T)
    raw: list[tuple[str, int, trimesh.Trimesh, np.ndarray, np.ndarray]] = []
    for link in moving_group(robot, j):
        for i, m in enumerate(_pieces(pkg_dir, link)):
            w = m.copy()
            w.apply_transform(T[link])
            c = 0.5 * (w.vertices.min(axis=0) + w.vertices.max(axis=0))
            raw.append((link, i, w, c, _velocity(j, axis, pivot, c)))
    if not raw:
        return [], axis, pivot
    max_speed = max(float(np.linalg.norm(v)) for *_, v in raw) if j.type != "prismatic" else 1.0
    out = []
    for link, i, w, c, v in raw:
        s = float(np.linalg.norm(v))
        if s < 1e-6:
            continue
        out.append(_Piece(link, i, w, c, s / max_speed if j.type != "prismatic" else 1.0, v / s))
    return out, axis, pivot


# ------------------------------------------------------------------ contact planning
def _local_protrusion(verts: np.ndarray, allv: np.ndarray, d: np.ndarray, centre: np.ndarray,
                      radius: float = LOCAL_PROTRUSION_RADIUS_M) -> float:
    """How far a piece stands out along ``d`` from the part AROUND it (0 = it is the outermost
    thing there).  Against the whole part this is wrong for a hinge: projected on the handle's
    motion direction, a door's hinge-side edge looks further out than the handle."""
    rel = allv - centre
    lateral = rel - np.outer(rel @ d, d)
    near = allv[np.linalg.norm(lateral, axis=1) <= radius]
    if len(near) == 0:
        return 0.0
    return float(np.max(verts @ d)) - float(np.max(near @ d))



def plan_grasps(robot: Robot, pkg_dir: Path, j: Joint, q0: dict[str, float] | None = None,
                sign: float = 1.0) -> list[Contact]:
    """Two-pad grasps for pulling ``j`` from ``q0`` (default rest) in the direction ``sign`` of q,
    best first.  The pull is along the part's motion FOR THAT SIGN: a door whose range is
    [-1.6, 0] opens towards negative q, and approaching its handle along +q's motion came at it
    from inside the door (every such Articraft door failed, 2026-10-02)."""
    pieces, axis, pivot = _world_pieces(robot, pkg_dir, j, q0 or {})
    if not pieces:
        return []
    allv = np.vstack([p.mesh.vertices for p in pieces])
    out: list[Contact] = []
    for pc in pieces:
        if pc.lever_rel < MIN_LEVER_FRAC:
            continue
        vh = sign * pc.v_hat                                                   # the direction of the pull
        verts = np.asarray(pc.mesh.vertices)
        protrusion = _local_protrusion(verts, allv, vh, pc.center)
        # (A) handle grasp: approach against the motion; close across the thinnest direction ⟂ approach
        a = -vh
        e1, e2 = _plane_basis(a)
        dirs = [math.cos(t) * e1 + math.sin(t) * e2 for t in np.linspace(0.0, math.pi, WIDTH_SEARCH_STEPS, endpoint=False)]
        widths = [_width(verts, d) for d in dirs]
        k = int(np.argmin(widths))
        # only the cross-section between the pads matters: a 60 cm fridge bar is the best handle
        # there is (a 45 cm span cap excluded it, 2026-10-02); a panel is excluded by its width
        if widths[k] <= MAX_HANDLE_THICKNESS_M:
            score = 2.0 * pc.lever_rel + 0.6 + 4.0 * float(np.clip(protrusion, -0.05, 0.05)) - 4.0 * widths[k]
            out.append(Contact(kind="handle", link=pc.link, piece=pc.index, point=pc.center.tolist(), approach=a.tolist(),
                               closing=_unit(dirs[k]).tolist(), width_m=widths[k], depth_m=_width(verts, a), score=score))
        # (B) edge pinch: a panel thin along the motion — close across its thickness at its far edge
        ob = pc.mesh.bounding_box_oriented
        R = np.asarray(ob.primitive.transform)[:3, :3]
        ext = np.asarray(ob.primitive.extents, dtype=float)
        kt = int(np.argmax([abs(float(R[:, kk] @ vh)) for kk in range(3)]))
        if abs(float(R[:, kt] @ vh)) <= 0.8 or ext[kt] > MAX_HANDLE_THICKNESS_M:
            continue
        c = np.asarray(ob.primitive.transform)[:3, 3]
        best: tuple[float, np.ndarray, int] | None = None
        for kk in (x for x in range(3) if x != kt):
            for sgn in (1.0, -1.0):
                u = sgn * R[:, kk]
                edge = c + u * (ext[kk] / 2.0)
                val = float(u[2]) if j.type == "prismatic" else float(np.linalg.norm(np.cross(axis, edge - pivot)))
                if best is None or val > best[0]:
                    best = (val, u, kk)
        assert best is not None
        _, u, kk = best
        inset = min(0.015, ext[kk] / 4.0)
        p = c + u * (ext[kk] / 2.0 - inset)
        out.append(Contact(kind="edge", link=pc.link, piece=pc.index, point=p.tolist(), approach=(-u).tolist(),
                           closing=_unit(R[:, kt]).tolist(), width_m=float(ext[kt]), depth_m=2.0 * inset,
                           score=2.0 * pc.lever_rel + 0.3 + 4.0 * float(np.clip(protrusion, -0.05, 0.05))))
    out.sort(key=lambda g: -g.score)
    return out


def plan_twists(robot: Robot, pkg_dir: Path, j: Joint, q0: dict[str, float] | None = None) -> list[Contact]:
    """A knob, dial or tap turns about its own axis: the motion at its centre is ~0, so neither
    a pull nor a push moves it.  Grasp it ALONG the axis from the side it protrudes, across its
    narrowest width, and turn the gripper with it (the FK-following stroke does the turning)."""
    if j.type not in ("revolute", "continuous"):
        return []
    T = fk(robot, q0 or {})
    axis, pivot = _world_axis(j, T)
    group = moving_group(robot, j)
    meshes = []
    for link in group:
        for m in _pieces(pkg_dir, link):
            w = m.copy()
            w.apply_transform(T[link])
            meshes.append(w)
    if not meshes:
        return []
    verts = np.vstack([w.vertices for w in meshes])
    rel = verts - pivot
    radial = rel - np.outer(rel @ axis, axis)
    if float(np.max(np.linalg.norm(radial, axis=1))) > TWIST_MAX_RADIUS_M:
        return []                                      # a door, not a knob: pulls and pushes cover it
    # the side the knob sticks out = away from the link it is mounted on
    host = robot.links.get(j.parent)
    if host is not None and host.mesh is not None:
        hv = np.asarray(host.mesh.vertices) @ T[j.parent][:3, :3].T + T[j.parent][:3, 3]
        pc = hv.mean(axis=0)
    else:
        pc = pivot - axis
    out = axis if float((verts.mean(axis=0) - pc) @ axis) >= 0 else -axis   # the side the knob sticks out
    a = -out
    front = float(np.max(verts @ out))
    cap = verts[(verts @ out) >= front - TWIST_GRIP_DEPTH_M]          # the outer part the fingers hold
    e1, e2 = _plane_basis(a)
    dirs = [math.cos(t) * e1 + math.sin(t) * e2 for t in np.linspace(0.0, math.pi, WIDTH_SEARCH_STEPS, endpoint=False)]
    widths = [_width(cap, d) for d in dirs]
    k = int(np.argmin(widths))
    if widths[k] > MAX_HANDLE_THICKNESS_M:
        return []
    centre = pivot + axis * float((cap.mean(axis=0) - pivot) @ axis)
    return [Contact(kind="twist", link=group[0], piece=-1, point=centre.tolist(), approach=a.tolist(),
                    closing=_unit(dirs[k]).tolist(), width_m=widths[k], depth_m=_width(cap, a), score=3.0)]


def _reachable_from_outside(robot: Robot, pkg_dir: Path, q0: dict[str, float], point: np.ndarray,
                            approach: np.ndarray) -> bool:
    """Can a hand reach ``point`` moving along ``approach`` from outside the object?  The ray back from the point
    (against the approach) must leave the object's bounding box without meeting any of its collision pieces."""
    T = fk(robot, q0)
    meshes = []
    for link in robot.links:
        for m in _pieces(pkg_dir, link):
            w = m.copy()
            w.apply_transform(T[link])
            meshes.append(w)
    if not meshes:
        return True
    allm = trimesh.util.concatenate(meshes)
    a = approach / (np.linalg.norm(approach) or 1.0)
    origin = point - a * 0.004                       # just off the face, on the hand's side
    locs, _, _ = allm.ray.intersects_location([origin], [-a])
    if len(locs) == 0:
        return True
    reach = float(np.linalg.norm(allm.bounds[1] - allm.bounds[0]))
    return bool(np.min(np.linalg.norm(locs - origin, axis=1)) > reach)


def plan_pushes(robot: Robot, pkg_dir: Path, j: Joint, q0: dict[str, float], sign: float) -> list[Contact]:
    """Fingertip pushes that move ``j`` in direction ``sign`` (−1: towards rest), best first: the
    first surface the motion meets, as far from a hinge as the part allows."""
    pieces, _, _ = _world_pieces(robot, pkg_dir, j, q0)
    if not pieces:
        return []
    out: list[Contact] = []
    allv = np.vstack([q.mesh.vertices for q in pieces])
    for pc in pieces:
        if pc.lever_rel < MIN_LEVER_FRAC:
            continue
        d = sign * pc.v_hat                                   # the gripper moves along d into the part
        verts = np.asarray(pc.mesh.vertices)
        face = float(np.min(verts @ d))                       # the face the fingertips meet
        p = pc.center + d * (face - float(pc.center @ d))
        exposed = face - float(np.min(allv @ d))              # 0 for the first surface along the push
        e1, _ = _plane_basis(d)
        out.append(Contact(kind="push", link=pc.link, piece=pc.index, point=p.tolist(), approach=d.tolist(),
                           closing=e1.tolist(), score=2.0 * pc.lever_rel - 20.0 * exposed))
    out.sort(key=lambda g: -g.score)
    return out


# ------------------------------------------------------------------ the composite model
def _gripper_xml() -> tuple[ET.Element, ET.Element, ET.Element, ET.Element]:
    """(mocap body, gripper body, actuator block, equality block).  Gripper frame: origin at the
    pads' centre, +z = approach (palm behind at −z), +x = closing axis."""
    ct, ca = str(EXTERNAL_CONTYPE), str(EXTERNAL_CONAFFINITY)
    mocap = ET.Element("body", {"name": "grip_target", "mocap": "true", "pos": "0 0 2"})
    g = ET.Element("body", {"name": "gripper", "pos": "0 0 2", "gravcomp": "1"})
    ET.SubElement(g, "freejoint", {"name": "gripper_free"})
    ET.SubElement(g, "inertial", {"pos": "0 0 -0.06", "mass": "0.7", "diaginertia": "0.002 0.002 0.001"})
    stem_len = FINGER_LEN_M - 2 * PAD[2]
    zpalm = -(PAD[2] + stem_len + PALM[2])
    ET.SubElement(g, "geom", {"name": "palm", "type": "box", "size": " ".join(map(str, PALM)),
                              "pos": f"0 0 {zpalm}", "contype": ct, "conaffinity": ca, "rgba": "0.2 0.2 0.25 1"})
    for side, sgn in (("l", -1.0), ("r", 1.0)):
        f = ET.SubElement(g, "body", {"name": f"finger_{side}", "pos": "0 0 0", "gravcomp": "1"})
        ET.SubElement(f, "joint", {"name": f"finger_{side}", "type": "slide", "axis": f"{sgn} 0 0",
                                   "range": f"0 {FINGER_TRAVEL_M}", "damping": "5", "armature": "0.01"})
        ET.SubElement(f, "inertial", {"pos": "0 0 0", "mass": "0.05", "diaginertia": "1e-5 1e-5 1e-5"})
        ET.SubElement(f, "geom", {"name": f"stem_{side}", "type": "box", "size": f"{PAD[0]} {PAD[1]} {stem_len / 2}",
                                  "pos": f"{sgn * PAD[0]} 0 {-(PAD[2] + stem_len / 2)}",
                                  "contype": ct, "conaffinity": ca, "rgba": "0.3 0.3 0.35 1"})
        # MuJoCo's default soft contact is scaled by effective mass: a 50 g finger under a 70 N servo
        # sinks 10-20 mm into a knob.  Pad contacts take the pad's own stiff parameters (priority)
        ET.SubElement(f, "geom", {"name": f"pad_{side}", "type": "box", "size": " ".join(map(str, PAD)),
                                  "pos": f"{sgn * PAD[0]} 0 0", "friction": PAD_FRICTION, "condim": "4",
                                  "priority": "1", "solref": PAD_SOLREF, "solimp": PAD_SOLIMP,
                                  "contype": ct, "conaffinity": ca, "rgba": "0.1 0.1 0.1 1"})
    act = ET.Element("actuator")
    for side in ("l", "r"):
        ET.SubElement(act, "position", {"name": f"finger_{side}", "joint": f"finger_{side}", "kp": "2000",
                                        "ctrlrange": f"0 {FINGER_TRAVEL_M}",
                                        "forcerange": f"{-FINGER_FORCE_N} {FINGER_FORCE_N}"})
    eq = ET.Element("equality")
    ET.SubElement(eq, "weld", {"name": "grip_weld", "body1": "grip_target", "body2": "gripper",
                               "solref": "0.004 1", "solimp": "0.95 0.99 0.001"})
    return mocap, g, act, eq


def composite_xml(model_xml: Path) -> str:
    root = ET.fromstring(Path(model_xml).read_text())
    wb = root.find("worldbody")
    assert wb is not None
    mocap, g, act, eq = _gripper_xml()
    wb.append(mocap)
    wb.append(g)
    for tag, block in (("actuator", act), ("equality", eq)):
        cur = root.find(tag)
        if cur is None:
            root.append(block)
        else:
            cur.extend(list(block))
    # the asset model disables MuJoCo's parent filter (its rule is explicit excludes), so the
    # gripper's own parts need theirs: stems against the palm, pad against pad
    c0 = root.find("contact")
    if c0 is None:
        c0 = ET.SubElement(root, "contact")
    for a, b in (("gripper", "finger_l"), ("gripper", "finger_r"), ("finger_l", "finger_r")):
        ET.SubElement(c0, "exclude", {"body1": a, "body2": b})
    return ET.tostring(root, encoding="unicode")


def _frame(c: Contact) -> np.ndarray:
    """Gripper world rotation: columns x = closing, y = z × x, z = approach."""
    z = _unit(c.approach)
    x = _unit(np.asarray(c.closing) - (np.asarray(c.closing) @ z) * z)
    return np.column_stack([x, np.cross(z, x), z])


def _quat(R: np.ndarray) -> np.ndarray:
    q = np.zeros(4)
    _mj().mju_mat2Quat(q, np.asarray(R, dtype=float).reshape(9))
    return q


@dataclass
class _Sim:
    m: object
    d: object
    act: dict[str, int]
    finger_q: list[int]
    hold: list[tuple[int, int, float]] = field(default_factory=list)  # (qposadr, dofadr, value) kept still

    def fingers(self) -> list[float]:
        return [float(self.d.qpos[a]) for a in self.finger_q]


def _set_gripper(s: _Sim, pos: np.ndarray, R: np.ndarray) -> None:
    mj = _mj()
    m, d = s.m, s.d
    q = _quat(R)
    d.mocap_pos[0], d.mocap_quat[0] = pos, q
    jid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, "gripper_free")
    adr, dadr = m.jnt_qposadr[jid], m.jnt_dofadr[jid]
    d.qpos[adr:adr + 3], d.qpos[adr + 3:adr + 7] = pos, q
    d.qvel[dadr:dadr + 6] = 0


def _set_fingers(s: _Sim, w: float) -> None:
    for a in s.finger_q:
        s.d.qpos[a] = w
    for n in ("finger_l", "finger_r"):
        s.d.ctrl[s.act[n]] = w


def _pad_contacts(s: _Sim, group_bodies: set[int]) -> tuple[bool, bool]:
    mj = _mj()
    m, d = s.m, s.d
    pads = {mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, "pad_l"): 0, mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, "pad_r"): 1}
    hit = [False, False]
    for i in range(d.ncon):
        c = d.contact[i]
        for ga, gb in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
            if ga in pads and int(m.geom_bodyid[gb]) in group_bodies:
                hit[pads[ga]] = True
    return hit[0], hit[1]


def _gripper_penetration(s: _Sim) -> float:
    mj = _mj()
    m, d = s.m, s.d
    gbodies = {mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, n) for n in ("gripper", "finger_l", "finger_r")}
    worst = 0.0
    for i in range(d.ncon):
        c = d.contact[i]
        if (int(m.geom_bodyid[c.geom1]) in gbodies) != (int(m.geom_bodyid[c.geom2]) in gbodies):
            worst = max(worst, -float(c.dist))
    return worst


def smooth_step(t: float) -> float:
    """0 → 1 with zero velocity at both ends (3t² − 2t³), clamped."""
    t = min(1.0, max(0.0, float(t)))
    return t * t * (3.0 - 2.0 * t)


def _lever(robot: Robot, j: Joint, pose: dict[str, float], c: Contact) -> float:
    """Distance from the contact point to the hinge axis at the start pose (0 for a slide)."""
    if j.type == "prismatic":
        return 0.0
    T = fk(robot, pose)[j.parent] @ j.origin
    a = T[:3, :3] @ np.asarray(j.axis, dtype=float)
    a = a / (np.linalg.norm(a) or 1.0)
    r = np.asarray(c.point, dtype=float) - T[:3, 3]
    return float(np.linalg.norm(r - a * float(r @ a)))


def effort_at_grasp(j: Joint, effort: float, lever: float) -> tuple[float, float]:
    """(force at the grasp point N, torque about the axis N·m) for a generalized effort on joint ``j``."""
    if j.type == "prismatic":
        return round(effort, 2), 0.0
    return round(effort / max(lever, MIN_EFFORT_LEVER_M), 2), round(effort, 3)


def effort_within_limits(kind: str, force_n: float, torque_nm: float) -> tuple[bool, str]:
    """A knob is judged by the torque it takes, everything else by the force at the grasp."""
    if kind == "knob":
        return torque_nm <= MAX_TWIST_NM, f"needs {torque_nm:.1f} N·m to turn (fingertips twist ~{MAX_TWIST_NM:.0f} N·m)"
    return force_n <= MAX_PULL_N, f"needs {force_n:.0f} N at the grasp (an arm sustains ~{MAX_PULL_N:.0f} N)"


def failure_note(frac: float, slipped: bool, within: bool, limit_note: str, jammed: list[str]) -> str:
    """Why a stroke failed, in words.  A part pressed against another body is BLOCKED: the force a stiff
    test fixture then reads is whatever it took to fight the obstruction, not what the mechanism needs,
    so it is not quoted as a requirement."""
    if frac < SUCCESS_FRAC:
        base = "grasp slipped" if slipped else "the part did not follow"
        return f"{base} (blocked by {', '.join(jammed[:2])})" if jammed else base
    if not within and jammed:
        return f"blocked by {', '.join(jammed[:2])} along the stroke"
    return limit_note


def efc_effort(m, d, rows: list[int], dof: int) -> float:
    """Generalized force the constraint rows ``rows`` apply along degree of freedom ``dof`` (Jᵀf)."""
    mj = _mj()
    tau = 0.0
    if mj.mj_isSparse(m):
        for r in rows:
            adr, n = int(d.efc_J_rowadr[r]), int(d.efc_J_rownnz[r])
            cols = d.efc_J_colind[adr:adr + n]
            hit = np.nonzero(cols == dof)[0]
            if hit.size:
                tau += float(d.efc_J[adr + int(hit[0])]) * float(d.efc_force[r])
    else:
        J = np.asarray(d.efc_J).reshape(d.nefc, m.nv)
        for r in rows:
            tau += float(J[r, dof]) * float(d.efc_force[r])
    return tau


def _contact_effort(s: _Sim, group_bodies: set[int], dof: int) -> float:
    """|generalized force| the gripper's contacts on the moving part put along the tested joint."""
    mj = _mj()
    m, d = s.m, s.d
    gb = {mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, n) for n in ("gripper", "finger_l", "finger_r")} - {-1}
    pairs = set()
    for i in range(d.ncon):
        c = d.contact[i]
        b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
        if (b1 in gb and b2 in group_bodies) or (b2 in gb and b1 in group_bodies):
            pairs.add(i)
    contact_types = {int(mj.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS), int(mj.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL),
                     int(mj.mjtConstraint.mjCNSTR_CONTACT_ELLIPTIC)}
    rows = [r for r in range(d.nefc) if int(d.efc_type[r]) in contact_types and int(d.efc_id[r]) in pairs]
    return abs(efc_effort(m, d, rows, dof))


def _weld_force(s: _Sim) -> float:
    """Magnitude of the weld's translational constraint force (N)."""
    mj = _mj()
    m, d = s.m, s.d
    rows = [i for i in range(d.nefc) if int(d.efc_type[i]) == int(mj.mjtConstraint.mjCNSTR_EQUALITY)
            and mj.mj_id2name(m, mj.mjtObj.mjOBJ_EQUALITY, int(d.efc_id[i])) == "grip_weld"]
    if not rows:
        return 0.0
    return float(np.linalg.norm([d.efc_force[i] for i in rows[:3]]))


def _step(s: _Sim, seconds: float, *, fingers: float | None = None, path=None) -> bool:
    """Advance ``seconds``; ``path(t∈[0,1]) -> (pos, R)`` drives the mocap.  False if diverged."""
    mj = _mj()
    m, d = s.m, s.d
    n = max(1, int(seconds / m.opt.timestep))
    for k in range(n):
        if fingers is not None:
            d.ctrl[s.act["finger_l"]] = d.ctrl[s.act["finger_r"]] = fingers
        if path is not None:
            pos, R = path((k + 1) / n)
            d.mocap_pos[0], d.mocap_quat[0] = pos, _quat(R)
        mj.mj_step(m, d)
        for qa, da, val in s.hold:
            d.qpos[qa], d.qvel[da] = val, 0.0
        if not (np.all(np.isfinite(d.qpos)) and np.all(np.isfinite(d.qvel))):
            return False
    return True


def _path_obstruction(m, robot: Robot, joint: str, q_from: float, q_to: float, path, group_bodies: set[int],
                      finger_w: float, steps: int = PATH_CHECK_STEPS, preset: dict[str, float] | None = None) -> float:
    """Deepest kinematic penetration between the gripper and anything OUTSIDE the held group along the
    planned stroke (asset posed at q(t), gripper at path(t)).  A grasp whose path runs the palm into the
    frame would read as a slip or a 2 kN 'stiff' joint; an arm-held gripper choosing it is the planner's
    mistake, not the asset's, so such a candidate is skipped."""
    mj = _mj()
    d = mj.MjData(m)
    gb = {mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, n) for n in ("gripper", "finger_l", "finger_r")}
    jid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, "gripper_free")
    gadr = int(m.jnt_qposadr[jid])
    fq = [int(m.jnt_qposadr[mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, n)]) for n in ("finger_l", "finger_r")]
    worst = 0.0
    for t in np.linspace(0.0, 1.0, steps):
        d.qpos[:] = m.qpos0
        for name, q in {**(preset or {}), **_mimic_pose(robot, joint, q_from + (q_to - q_from) * float(t))}.items():
            k = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, name)
            if k >= 0:
                d.qpos[m.jnt_qposadr[k]] = q
        pos, R = path(float(t))
        d.qpos[gadr:gadr + 3], d.qpos[gadr + 3:gadr + 7] = pos, _quat(R)
        for a in fq:
            d.qpos[a] = finger_w
        mj.mj_forward(m, d)
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            if (b1 in gb) == (b2 in gb):
                continue
            other = b2 if b1 in gb else b1
            if other in group_bodies:
                continue
            worst = max(worst, -float(c.dist))
    return worst


def _snap(s: _Sim, out: Path) -> None:
    from codeverse3d.sim.snapshot import render_state

    try:
        render_state(s.m, s.d, out, size=384)
    except Exception as e:  # noqa: BLE001 — a picture is never worth a failed test
        log.warning("snapshot %s failed: %s", out, e)


def _body_names(s: _Sim, ids) -> list[str]:
    mj = _mj()
    return [mj.mj_id2name(s.m, mj.mjtObj.mjOBJ_BODY, b) or f"body{b}" for b in ids]


def _touching_gripper(s: _Sim, group_bodies: set[int]) -> list[str]:
    """Asset bodies (not the floor) the gripper penetrates, deepest first."""
    mj = _mj()
    m, d = s.m, s.d
    gb = {mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, n) for n in ("gripper", "finger_l", "finger_r")}
    hit: dict[int, float] = {}
    for i in range(d.ncon):
        c = d.contact[i]
        b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
        if (b1 in gb) != (b2 in gb) and -c.dist > 0.0005:
            other = b2 if b1 in gb else b1
            if other != 0:
                hit[other] = max(hit.get(other, 0.0), -float(c.dist))
    return _body_names(s, sorted(hit, key=lambda b: -hit[b]))


def _pressed_against(s: _Sim, group_bodies: set[int]) -> list[str]:
    """Bodies outside the moving part (not the gripper) it is in contact with, deepest first; the ground
    plane is ``"floor"`` (a part that extends below the object's base drags on it: 2026-10-03, a mirrored
    door 3 mm into the floor read as 28 kN)."""
    mj = _mj()
    m, d = s.m, s.d
    gb = {mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, n) for n in ("gripper", "finger_l", "finger_r")}
    hit: dict[int, float] = {}
    for i in range(d.ncon):
        c = d.contact[i]
        b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
        if b1 in gb or b2 in gb:
            continue
        if (b1 in group_bodies) != (b2 in group_bodies):
            other = b2 if b1 in group_bodies else b1
            hit[other] = max(hit.get(other, 0.0), -float(c.dist))
    order = sorted(hit, key=lambda b: -hit[b])
    return ["floor" if b == 0 else n for b, n in zip(order, _body_names(s, order), strict=True)]


def affordance(robot: Robot, pkg_dir: Path, j: Joint) -> str:
    """What a person does with this joint, from its kinematics and the moving part's geometry:
    ``button`` (a prismatic stroke under BUTTON_MAX_TRAVEL_M: press it, a spring returns it),
    ``slider`` (a drawer, a tray), ``knob`` (the moving part stays within TWIST_MAX_RADIUS_M of its
    axis: a dial, a tap, a small wheel — turn it), ``door`` (a door, lid, flap, lever), or
    ``spinner`` (a continuous joint too wide to twist: a turntable, a rotor — not a task)."""
    if j.type == "prismatic":
        lo, hi = (j.lower or 0.0), (j.upper or 0.0)
        return "button" if abs(hi - lo) < BUTTON_MAX_TRAVEL_M else "slider"
    T = fk(robot, {})
    axis, pivot = _world_axis(j, T)
    verts = [np.asarray(m.vertices) @ T[link][:3, :3].T + T[link][:3, 3]
             for link in moving_group(robot, j) for m in _pieces(pkg_dir, link)]
    if verts:
        rel = np.vstack(verts) - pivot
        radius = float(np.max(np.linalg.norm(rel - np.outer(rel @ axis, axis), axis=1)))
        if radius <= TWIST_MAX_RADIUS_M:
            return "knob"
    return "spinner" if j.type == "continuous" else "door"


# ------------------------------------------------------------------ the test
def _stroke(j: Joint, direction: str) -> tuple[float, float]:
    lo = float(j.lower if j.lower is not None else -math.pi / 2)
    hi = float(j.upper if j.upper is not None else math.pi / 2)
    if j.type == "continuous":
        lo, hi = -math.pi / 2, math.pi / 2
    far = hi if abs(hi) >= abs(lo) else lo                    # open = towards the larger |limit|
    rest = min(max(0.0, lo), hi)
    open_q = rest + STROKE_FRAC * (far - rest)
    return (rest, open_q) if direction == "open" else (open_q, rest)


def _mimic_pose(robot: Robot, joint: str, q: float) -> dict[str, float]:
    pose = {joint: q}
    for jj in robot.joints.values():
        if jj.mimic is not None and jj.mimic.joint == joint:
            pose[jj.name] = jj.mimic.multiplier * q + jj.mimic.offset
    return pose


def run_gripper_test(model_xml: Path | str, robot: Robot, joint: str, direction: str = "open",
                     *, max_candidates: int = 10, snapshots: Path | None = None,
                     preset: dict[str, float] | None = None, speed: float = 1.0,
                     push_open: bool = False) -> GripperResult:
    """``snapshots``: a directory to render the gripper into at each candidate's start pose and,
    for the executed one, after closing and at the end of the stroke (debugging and figures; it
    observes, it never changes an outcome).  ``preset``: other joints set (and held) there first — a
    door opened before the rack behind it.  ``speed``: scales the robot-like stroke speed."""
    mj = _mj()
    model_xml = Path(model_xml)
    j = robot.joints[joint]
    q_from, q_to = _stroke(j, "open" if direction == "press" else direction)
    res = GripperResult(joint=joint, direction=direction, ok=False, stage="no_contact", commanded=q_to - q_from)
    if abs(q_to - q_from) < 1e-6:
        res.note = "joint has no range on this side"
        return res
    preset = dict(preset or {})
    pose0 = {**preset, **_mimic_pose(robot, joint, q_from)}
    twists = plan_twists(robot, model_xml.parent, j, pose0)
    sign = 1.0 if q_to > q_from else -1.0
    if direction == "press":           # a fingertip on the cap, pushed along the stroke
        cands = plan_pushes(robot, model_xml.parent, j, pose0, sign)[:4]
    elif push_open and direction == "open":
        # a part a person opens by pushing it (a casement sash, a swing door from its far side), pushed open from
        # behind — only from where a hand can come from outside: a floating gripper could otherwise be placed
        # inside a closed cabinet and push its door open from within
        cands = [c for c in plan_pushes(robot, model_xml.parent, j, pose0, sign)
                 if _reachable_from_outside(robot, model_xml.parent, pose0, np.asarray(c.point), np.asarray(c.approach))][:4]
    elif direction == "open":
        cands = twists + plan_grasps(robot, model_xml.parent, j, pose0, sign)
    else:
        cands = (twists + plan_pushes(robot, model_xml.parent, j, pose0, sign)[:3]
                 + plan_grasps(robot, model_xml.parent, j, pose0, sign))
    if not cands:
        res.note = "nothing on the moving part to grasp or push"
        return res
    m = mj.MjModel.from_xml_string(composite_xml(model_xml),
                                   {f"meshes/{p.name}": p.read_bytes() for p in (model_xml.parent / "meshes").glob("*.obj")})
    act = {n: mj.mj_name2id(m, mj.mjtObj.mjOBJ_ACTUATOR, n) for n in ("finger_l", "finger_r")}
    fq = [int(m.jnt_qposadr[mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, n)]) for n in ("finger_l", "finger_r")]
    qadr = int(m.jnt_qposadr[mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, joint)])
    group_bodies = {mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, n) for n in moving_group(robot, j)} - {-1}
    T0 = fk(robot, pose0)
    for tried, c in enumerate(cands[:max_candidates], start=1):
        res.candidates_tried = tried
        d = mj.MjData(m)
        s = _Sim(m, d, act, fq)
        for jj in robot.joints.values():
            k = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, jj.name)
            if jj.movable and k >= 0:
                d.qpos[m.jnt_qposadr[k]] = pose0.get(jj.name, 0.0)
                s.hold.append((int(m.jnt_qposadr[k]), int(m.jnt_dofadr[k]), float(pose0.get(jj.name, 0.0))))
        R, p, a = _frame(c), np.asarray(c.point, dtype=float), np.asarray(c.approach, dtype=float)
        if c.kind == "push":
            open_w = 0.0
            starts = [p - a * (PAD[2] + PUSH_STANDOFF_M)]      # fingertips just short of the surface
        else:
            open_w = min(FINGER_TRAVEL_M, c.width_m / 2.0 + 0.015)
            max_back = max(0.0, PAD[2] + c.depth_m / 2.0 - MIN_PAD_OVERLAP_M)
            starts = [p - a * b for b in np.arange(0.0, max_back + 1e-9, GRASP_BACKOFF_STEP_M)]
        _set_fingers(s, open_w)
        for pp in starts:
            _set_gripper(s, pp, R)
            mj.mj_forward(m, d)
            if _gripper_penetration(s) <= 0.001:
                if c.kind == "twist":       # clear a little deeper too: pads resting on the panel grind it
                    _set_gripper(s, pp + a * TWIST_START_CLEARANCE_M, R)
                    mj.mj_forward(m, d)
                    clear = _gripper_penetration(s) <= 0.001
                    _set_gripper(s, pp, R)
                    mj.mj_forward(m, d)
                    if not clear:
                        continue
                p = pp
                break
        else:
            _set_gripper(s, starts[0], R)
            mj.mj_forward(m, d)
            for b in _touching_gripper(s, group_bodies):
                if b not in res.blocked_by:
                    res.blocked_by.append(b)
            if snapshots is not None:
                _snap(s, Path(snapshots) / f"{joint}_{direction}_{tried}_start_blocked")
            res.stage, res.note = "approach", "no collision-free start pose for the gripper at this part"
            res.attempts.append(f"{c.kind}@{c.link}#{c.piece}: {res.note}")
            continue
        # the stroke this contact would make: the contact frame carried along the link's own FK.  A
        # push follows the surface point pressed PUSH_PRESS_M INTO the part — a pusher that follows
        # the part from its standoff only trails it (a button travelled 45 %, 2026-10-02)
        p_drive = p + a * (PUSH_STANDOFF_M + PUSH_PRESS_M) if c.kind == "push" else p
        T_rel = np.linalg.inv(T0[c.link]) @ np.vstack([np.column_stack([R, p_drive]), [0, 0, 0, 1]])

        def path(t, c=c, T_rel=T_rel):
            q = q_from + (q_to - q_from) * smooth_step(t)
            G = fk(robot, {**preset, **_mimic_pose(robot, joint, q)})[c.link] @ T_rel
            return G[:3, 3], G[:3, :3]   # the wrist turns with the part: a push stays square to its face

        held_w = 0.0 if c.kind == "push" else c.width_m / 2.0
        block = _path_obstruction(m, robot, joint, q_from, q_to, path, group_bodies, held_w, preset=preset)
        if block > MAX_PATH_OBSTRUCTION_M:
            res.stage, res.note = "approach", f"the gripper would hit the object along the stroke ({block * 1000:.0f} mm)"
            res.attempts.append(f"{c.kind}@{c.link}#{c.piece}: {res.note}")
            continue
        _set_gripper(s, p - a * PREGRASP_BACKOFF_M, R)
        mj.mj_forward(m, d)
        if not _step(s, APPROACH_S, fingers=open_w,
                     path=lambda t, p=p, a=a, R=R: (p - a * PREGRASP_BACKOFF_M * (1 - t), R)):
            res.stage, res.note = "approach", "diverged on approach"
            res.attempts.append(f"{c.kind}@{c.link}#{c.piece}: {res.note}")
            continue
        if c.kind != "push":
            if not _step(s, CLOSE_S, fingers=0.0):
                res.stage, res.note = "close", "diverged while closing"
                res.attempts.append(f"{c.kind}@{c.link}#{c.piece}: {res.note}")
                continue
            if snapshots is not None:
                _snap(s, Path(snapshots) / f"{joint}_{direction}_{tried}_closed")
            l_hit, r_hit = _pad_contacts(s, group_bodies)
            fqv = s.fingers()
            if not (l_hit and r_hit) or min(fqv) < -0.002 or _gripper_penetration(s) > MAX_PAD_PENETRATION_M:
                res.stage = "close"
                res.note = (f"no two-pad hold after closing (pads on the part: left={l_hit} right={r_hit}, "
                            f"fingers {fqv[0] * 1000:.0f}/{fqv[1] * 1000:.0f} mm, "
                            f"pad penetration {_gripper_penetration(s) * 1000:.1f} mm)")
                res.attempts.append(f"{c.kind}@{c.link}#{c.piece}: {res.note}")
                continue
        # actuate: release THIS joint (and the joints that mimic it) and keep every other joint where it
        # is — a lamp's arm left passive while its base swivels falls and crashes into the base, and the
        # test would measure that instead of the swivel (2026-10-02: 334 N on an 0.86 kg arm)
        moving_q = {int(m.jnt_qposadr[k]) for k in (mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, n)
                                                    for n in _mimic_pose(robot, joint, 0.0)) if k >= 0}
        s.hold = [h for h in s.hold if h[0] not in moving_q]
        res.stage, res.contact = "actuate", c
        fingers = open_w if c.kind == "push" else 0.0
        v_max = (MAX_SPEED_M_S if j.type == "prismatic" else MAX_SPEED_RAD_S) * speed
        actuate_s = min(max(abs(q_to - q_from) / v_max, ACTUATE_MIN_S), ACTUATE_MAX_S / min(1.0, speed))
        # the force that counts is what it takes to GET there: once the joint has travelled the
        # required stroke, pressing on against an end stop is not the mechanism's resistance
        dof = int(m.jnt_dofadr[mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, joint)])
        lever = _lever(robot, j, pose0, c)
        tool, effort, nseg, ok, arrived = 0.0, 0.0, 25, True, False
        for k in range(nseg):
            tools, efforts = [], []
            for i in range(EFFORT_SAMPLES):
                if not _step(s, actuate_s / nseg / EFFORT_SAMPLES, fingers=fingers,
                             path=lambda t, k=k, i=i, n=nseg: path((k + (i + t) / EFFORT_SAMPLES) / n)):
                    ok = False
                    break
                tools.append(_weld_force(s))
                efforts.append(_contact_effort(s, group_bodies, dof))
            if not ok:
                break
            if not arrived:
                tool = max(tool, float(np.median(tools)))
                effort = max(effort, float(np.median(efforts)))
                arrived = (float(d.qpos[qadr]) - q_from) / (q_to - q_from) >= SUCCESS_FRAC
        ok = ok and _step(s, HOLD_S, fingers=fingers, path=lambda t: path(1.0))
        if not ok:
            res.note = "diverged while actuating"
            return res
        if snapshots is not None:
            _snap(s, Path(snapshots) / f"{joint}_{direction}_{tried}_end")
        res.travelled = float(d.qpos[qadr]) - q_from
        res.frac = round(res.travelled / (q_to - q_from), 4)
        res.tool_force_n = round(tool, 2)
        res.peak_force_n, res.peak_torque_nm = effort_at_grasp(j, effort, lever)
        if c.kind != "push":
            l_hit, r_hit = _pad_contacts(s, group_bodies)
            res.slipped = not (l_hit and r_hit)
        within, limit_note = effort_within_limits(res.affordance or affordance(robot, model_xml.parent, j),
                                                  res.peak_force_n, res.peak_torque_nm)
        res.ok = res.frac >= SUCCESS_FRAC and within
        res.stage, res.note = "done", ""
        if not res.ok:
            res.jammed_against = _pressed_against(s, group_bodies)
            res.note = failure_note(res.frac, res.slipped, within, limit_note, res.jammed_against)
        return res
    return res


TASKS: dict[str, tuple[str, ...]] = {"button": ("press",), "slider": ("open", "close"), "knob": ("open", "close"),
                                     "door": ("open", "close"), "spinner": ("open", "close")}


def run_gripper_suite(model_xml: Path | str, robot: Robot) -> GripperReport:
    """Every independent joint, the tasks its affordance calls for (TASKS)."""
    rep = GripperReport()
    pkg_dir = Path(model_xml).parent
    for j in robot.independent_joints():
        kind = affordance(robot, pkg_dir, j)
        for direction in TASKS[kind]:
            r = run_gripper_test(model_xml, robot, j.name, direction)
            r.affordance = kind
            rep.results.append(r)
    return rep
