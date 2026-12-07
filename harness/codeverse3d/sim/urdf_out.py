"""The simulation URDF: the same package as the MJCF, for engines that import URDF (Isaac Sim,
PyBullet, SAPIEN, Gazebo).

The delivered ``robot.urdf`` references GLB meshes holding world coordinates; most URDF importers
cannot read GLB, all of them collide a mesh as one convex hull, and none can invent mass.  This
file references the package's OBJ meshes (already in each LINK frame, so every mesh origin is the
identity), lists one ``<collision>`` per convex piece, carries the exporter's ``<inertial>`` and a
``<dynamics damping friction>`` per joint, and keeps ``<mimic>``.  Link frames and joint origins
are the delivered URDF's, unchanged.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET

from codeverse3d.sim import params as P
from codeverse3d.sim.mjcf import LinkAssets
from codeverse3d.spatial.joints_model import Robot, matrix_to_rpy

SIM_URDF = "robot_sim.urdf"


def _f(v) -> str:
    return " ".join(f"{float(x):.6g}" if abs(float(x)) >= 1e-12 else "0" for x in v)


def write_sim_urdf(robot: Robot, assets: dict[str, LinkAssets], dynamics: dict[str, P.JointDynamics],
                   *, meshdir: str = "meshes") -> str:
    root = ET.Element("robot", {"name": robot.name or "asset"})
    # MuJoCo's URDF importer reads this block; Isaac / PyBullet / SAPIEN ignore unknown elements
    ET.SubElement(ET.SubElement(root, "mujoco"), "compiler", {"discardvisual": "false",
                                                               "fusestatic": "false", "balanceinertia": "true"})
    for name in robot.link_order():
        link = ET.SubElement(root, "link", {"name": name})
        la = assets.get(name)
        if la is None:
            inert = ET.SubElement(link, "inertial")
            ET.SubElement(inert, "mass", {"value": f"{P.MIN_LINK_MASS_KG}"})
            ET.SubElement(inert, "inertia", {k: f"{P.MIN_PRINCIPAL_INERTIA}" if k in ("ixx", "iyy", "izz") else "0"
                                             for k in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")})
            continue
        mp = la.mass
        inert = ET.SubElement(link, "inertial")
        ET.SubElement(inert, "origin", {"xyz": _f(mp.com), "rpy": "0 0 0"})
        ET.SubElement(inert, "mass", {"value": f"{mp.mass:.6g}"})
        i = mp.inertia
        ET.SubElement(inert, "inertia", {"ixx": f"{i[0, 0]:.6g}", "ixy": f"{i[0, 1]:.6g}", "ixz": f"{i[0, 2]:.6g}",
                                         "iyy": f"{i[1, 1]:.6g}", "iyz": f"{i[1, 2]:.6g}", "izz": f"{i[2, 2]:.6g}"})
        for k, v in enumerate(la.visuals):
            vis = ET.SubElement(link, "visual", {"name": f"{name}__v{k}"})
            ET.SubElement(vis, "origin", {"xyz": "0 0 0", "rpy": "0 0 0"})
            ET.SubElement(ET.SubElement(vis, "geometry"), "mesh", {"filename": f"{meshdir}/{v.file}"})
            mat = ET.SubElement(vis, "material", {"name": f"{name}__m{k}"})
            ET.SubElement(mat, "color", {"rgba": _f(v.rgba)})
        for k, c in enumerate(la.collisions):
            col = ET.SubElement(link, "collision", {"name": f"{name}__c{k}"})
            ET.SubElement(col, "origin", {"xyz": "0 0 0", "rpy": "0 0 0"})
            ET.SubElement(ET.SubElement(col, "geometry"), "mesh", {"filename": f"{meshdir}/{c}"})
    for j in robot.joints.values():
        el = ET.SubElement(root, "joint", {"name": j.name, "type": j.type})
        ET.SubElement(el, "parent", {"link": j.parent})
        ET.SubElement(el, "child", {"link": j.child})
        ET.SubElement(el, "origin", {"xyz": _f(j.origin[:3, 3]), "rpy": _f(matrix_to_rpy(j.origin[:3, :3]))})
        if j.type == "fixed":
            continue
        ET.SubElement(el, "axis", {"xyz": _f(j.axis)})
        lim = {"effort": f"{j.effort or 10.0:g}", "velocity": f"{j.velocity or 1.0:g}"}
        if j.type != "continuous" and j.lower is not None and j.upper is not None:
            lim |= {"lower": f"{j.lower:.6g}", "upper": f"{j.upper:.6g}"}
        ET.SubElement(el, "limit", lim)
        dyn = dynamics.get(j.name)
        if dyn is not None:
            ET.SubElement(el, "dynamics", {"damping": f"{dyn.damping:.6g}", "friction": f"{dyn.frictionloss:.6g}"})
        if j.mimic is not None:
            ET.SubElement(el, "mimic", {"joint": j.mimic.joint, "multiplier": f"{j.mimic.multiplier:g}",
                                        "offset": f"{j.mimic.offset:g}"})
    ET.indent(root)
    return '<?xml version="1.0"?>\n' + ET.tostring(root, encoding="unicode")
