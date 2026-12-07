"""MJCF writer: a :class:`~codeverse3d.spatial.joints_model.Robot` + per-link collision pieces +
mass properties → one MuJoCo model file.

Bodies are the URDF link frames (a child's body frame = its joint frame = parent frame · joint
origin), so every number the harness reports in the authoring frame means the same thing in
MuJoCo.  Mesh geoms are written without a pose: MuJoCo keeps a mesh file's own coordinates
(checked 2026-10-02), and the exported meshes already sit in the link frame.

Self-collision is stated, not inherited.  MuJoCo filters parent-child contacts only when the
parent is not welded to the world, so a cabinet fixed to the ground collides with its own
drawers while a lid's latch does not collide with the lid — the quirk that made the probe's
drawers start inside their carcass.  ``SelfCollision`` makes the rule explicit:

* ``adjacent`` (default): a moving link does not collide with the link group it is jointed to
  (what SAPIEN / PartNet-Mobility setups and MuJoCo's own filter do away from the world);
  every other pair collides — a door against its neighbour, a drawer against the next drawer.
* ``all``: every pair of link groups collides, including across each joint (the strict check:
  a drawer against its own carcass).
* ``none``: links never collide with each other, only with the floor and the gripper.

Bodies joined only by fixed joints are one weld group and never collide (MuJoCo's own rule).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from codeverse3d.sim import params as P
from codeverse3d.sim.inertia import MassProps
from codeverse3d.spatial.joints_collide import components
from codeverse3d.spatial.joints_model import Robot

#: collision bits — asset geoms vs everything external (floor, gripper)
ASSET_CONTYPE, ASSET_CONAFFINITY = 1, 1
EXTERNAL_CONTYPE, EXTERNAL_CONAFFINITY = 1, 3
#: ``none``: asset geoms carry bit 2 only, so (2 & 1) == 0 between two asset geoms while an
#: external geom (contype 1, conaffinity 3) still meets them
ISOLATED_CONTYPE, ISOLATED_CONAFFINITY = 2, 1

VISUAL_GROUP, COLLISION_GROUP = 2, 3


class SelfCollision(StrEnum):
    ADJACENT = "adjacent"
    ALL = "all"
    NONE = "none"


@dataclass
class VisualMesh:
    file: str                                    # relative to the meshes dir
    rgba: tuple[float, float, float, float] = (0.7, 0.7, 0.7, 1.0)


@dataclass
class LinkAssets:
    visuals: list[VisualMesh]
    collisions: list[str]                        # convex piece files, relative to the meshes dir
    mass: MassProps


def _fmt(v: Sequence[float] | np.ndarray, nd: int = 6) -> str:
    return " ".join(f"{float(x):.{nd}g}" if abs(float(x)) >= 1e-12 else "0" for x in v)


def _quat(R: np.ndarray) -> np.ndarray:
    """Rotation matrix → MuJoCo quaternion (w x y z)."""
    import mujoco

    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, dtype=float).reshape(9))
    return q


def weld_groups(robot: Robot) -> dict[str, int]:
    """link → weld-group id (links joined by fixed joints move as one rigid body)."""
    comps = components(list(robot.links), {(j.parent, j.child) for j in robot.joints.values() if j.type == "fixed"})
    return {n: i for i, comp in enumerate(comps) for n in comp}


def excluded_pairs(robot: Robot, mode: SelfCollision) -> list[tuple[str, str]]:
    """Body pairs to exclude under ``mode`` (``none`` is done with collision bits instead)."""
    if mode != SelfCollision.ADJACENT:
        return []
    group = weld_groups(robot)
    members: dict[int, list[str]] = {}
    for n, g in group.items():
        members.setdefault(g, []).append(n)
    out: set[tuple[str, str]] = set()
    for j in robot.joints.values():
        if not j.movable:
            continue
        for a in members[group[j.parent]]:
            for b in members[group[j.child]]:
                if a != b:
                    out.add((a, b) if a < b else (b, a))
    return sorted(out)


def write_mjcf(robot: Robot, assets: dict[str, LinkAssets], *, meshdir: str = "meshes",
               self_collision: SelfCollision = SelfCollision.ADJACENT, free_base: bool = False,
               dynamics: dict[str, P.JointDynamics] | None = None, floor: bool = True,
               floor_z: float = 0.0, gravcomp: set[str] | frozenset[str] = frozenset()) -> str:
    """The MJCF text.  ``dynamics`` maps joint name → passive dynamics (defaults: params).  ``floor_z``: the
    test floor's height (below 0 for an object that is not floor-standing); ``gravcomp``: bodies whose weight a
    declared counterbalance carries."""
    dynamics = dynamics or {}
    root = ET.Element("mujoco", {"model": robot.name or "asset"})
    ET.SubElement(root, "compiler", {"angle": "radian", "meshdir": meshdir, "autolimits": "true",
                                     "inertiafromgeom": "false", "balanceinertia": "true"})
    opt = ET.SubElement(root, "option", {"timestep": f"{P.TIMESTEP_S}", "integrator": "implicitfast"})
    ET.SubElement(opt, "flag", {"filterparent": "disable"})   # the rule is the explicit excludes below
    default = ET.SubElement(root, "default")
    ET.SubElement(default, "mesh", {"inertia": "shell"})        # visuals may be open shells; mass is explicit
    vis = ET.SubElement(default, "default", {"class": "visual"})
    ET.SubElement(vis, "geom", {"contype": "0", "conaffinity": "0", "group": str(VISUAL_GROUP), "mass": "0"})
    col = ET.SubElement(default, "default", {"class": "collision"})
    ct, ca = ((ISOLATED_CONTYPE, ISOLATED_CONAFFINITY) if self_collision == SelfCollision.NONE
              else (ASSET_CONTYPE, ASSET_CONAFFINITY))
    ET.SubElement(col, "geom", {"contype": str(ct), "conaffinity": str(ca), "group": str(COLLISION_GROUP),
                                "mass": "0", "condim": "3", "friction": "0.8 0.02 0.001",
                                "rgba": "0.9 0.4 0.2 0.35"})

    asset = ET.SubElement(root, "asset")
    for link, la in assets.items():
        for i, v in enumerate(la.visuals):
            ET.SubElement(asset, "mesh", {"name": f"{link}__v{i}", "file": v.file})
        for i, c in enumerate(la.collisions):
            ET.SubElement(asset, "mesh", {"name": f"{link}__c{i}", "file": c})

    world = ET.SubElement(root, "worldbody")
    if floor:
        ET.SubElement(world, "geom", {"name": "floor", "type": "plane", "size": "0 0 0.05", "pos": _fmt((0.0, 0.0, floor_z)),
                                      "contype": str(EXTERNAL_CONTYPE), "conaffinity": str(EXTERNAL_CONAFFINITY),
                                      "rgba": "0.85 0.85 0.85 1"})
    ET.SubElement(world, "light", {"pos": "0 -1.5 3", "dir": "0 0.4 -1", "directional": "true"})

    def add_body(parent_el: ET.Element, link: str, T: np.ndarray) -> None:
        body = ET.SubElement(parent_el, "body", {"name": link, "pos": _fmt(T[:3, 3]), "quat": _fmt(_quat(T[:3, :3]))})
        if link in gravcomp:
            body.set("gravcomp", "1")
        if link == robot.root and free_base:
            ET.SubElement(body, "freejoint", {"name": f"{link}__free"})
        pj = robot.parent_joint(link)
        if pj is not None and pj.movable:
            dyn = dynamics.get(pj.name) or (P.SLIDE if pj.type == "prismatic" else P.HINGE)
            attrs = {"name": pj.name, "type": "slide" if pj.type == "prismatic" else "hinge",
                     "axis": _fmt(pj.axis), "damping": f"{dyn.damping:.6g}",
                     "frictionloss": f"{dyn.frictionloss:.6g}", "armature": f"{dyn.armature:.6g}"}
            if dyn.stiffness > 0:
                attrs["stiffness"], attrs["springref"] = f"{dyn.stiffness:.6g}", f"{dyn.springref:.6g}"
            if pj.type != "continuous" and pj.lower is not None and pj.upper is not None:
                attrs["range"] = _fmt((pj.lower, pj.upper))
            ET.SubElement(body, "joint", attrs)
        la = assets.get(link)
        if la is not None:
            mp = la.mass
            ET.SubElement(body, "inertial", {"pos": _fmt(mp.com), "mass": f"{mp.mass:.6g}",
                                             "fullinertia": _fmt(mp.fullinertia(), 8)})
            for i, v in enumerate(la.visuals):
                ET.SubElement(body, "geom", {"name": f"{link}__v{i}", "class": "visual", "type": "mesh",
                                             "mesh": f"{link}__v{i}", "rgba": _fmt(v.rgba, 4)})
            for i in range(len(la.collisions)):
                ET.SubElement(body, "geom", {"name": f"{link}__c{i}", "class": "collision", "type": "mesh",
                                             "mesh": f"{link}__c{i}"})
        else:  # a link with no mesh still needs mass to be simulated
            ET.SubElement(body, "inertial", {"pos": "0 0 0", "mass": f"{P.MIN_LINK_MASS_KG}",
                                             "diaginertia": _fmt([P.MIN_PRINCIPAL_INERTIA] * 3)})
        for j in robot.child_joints(link):
            add_body(body, j.child, j.origin)

    add_body(world, robot.root, np.eye(4))

    excl = excluded_pairs(robot, self_collision)
    if excl:
        contact = ET.SubElement(root, "contact")
        for a, b in excl:
            ET.SubElement(contact, "exclude", {"body1": a, "body2": b})
    mimics = [j for j in robot.joints.values() if j.movable and j.mimic is not None]
    if mimics:
        eq = ET.SubElement(root, "equality")
        for j in mimics:
            m = j.mimic
            assert m is not None
            # MuJoCo: q(joint1) - q1_0 = poly(q(joint2) - q2_0); qpos0 = 0 for every exported joint
            ET.SubElement(eq, "joint", {"name": f"mimic__{j.name}", "joint1": j.name, "joint2": m.joint,
                                        "polycoef": _fmt((m.offset, m.multiplier, 0.0, 0.0, 0.0))})
    ET.indent(root)
    return ET.tostring(root, encoding="unicode")
