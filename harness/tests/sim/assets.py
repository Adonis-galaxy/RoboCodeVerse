"""Synthetic articulated assets with KNOWN answers, written the way ``urdf_blender`` writes them
(per-link GLB in world coordinates at rest, link frame at the pivot, visual origin = −pivot)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh


def box(size, center) -> trimesh.Trimesh:
    return trimesh.creation.box(extents=size, transform=trimesh.transformations.translation_matrix(center))


def cyl(r, h, center, axis="z") -> trimesh.Trimesh:
    m = trimesh.creation.cylinder(radius=r, height=h, sections=24)
    if axis == "x":
        m.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))
    elif axis == "y":
        m.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    m.apply_translation(center)
    return m


def union(*meshes: trimesh.Trimesh) -> trimesh.Trimesh:
    return trimesh.util.concatenate(list(meshes))


def write_asset(root: Path, links: dict, joints: list[dict]) -> Path:
    """links: name -> (world mesh, pivot); joints: name/type/parent/child/axis/lower/upper[/mimic]."""
    (root / "meshes").mkdir(parents=True, exist_ok=True)
    out = ['<?xml version="1.0"?>', '<robot name="synthetic">']
    for name, (mesh, piv) in links.items():
        trimesh.Scene(mesh).export(root / "meshes" / f"{name}.glb")
        o = f"{-piv[0]:.6f} {-piv[1]:.6f} {-piv[2]:.6f}"
        geom = f'<geometry><mesh filename="meshes/{name}.glb"/></geometry>'
        out.append(f'<link name="{name}"><visual><origin xyz="{o}" rpy="0 0 0"/>{geom}</visual>'
                   f'<collision><origin xyz="{o}" rpy="0 0 0"/>{geom}</collision></link>')
    for j in joints:
        pp, cp = np.array(links[j["parent"]][1]), np.array(links[j["child"]][1])
        o = " ".join(f"{v:.6f}" for v in cp - pp)
        s = f'<joint name="{j["name"]}" type="{j["type"]}"><parent link="{j["parent"]}"/><child link="{j["child"]}"/>'
        s += f'<origin xyz="{o}" rpy="0 0 0"/>'
        if j["type"] != "fixed":
            s += f'<axis xyz="{j["axis"]}"/>'
            s += (f'<limit lower="{j["lower"]}" upper="{j["upper"]}" effort="10" velocity="1"/>'
                  if j["type"] != "continuous" else '<limit effort="10" velocity="1"/>')
        if j.get("mimic"):
            s += f'<mimic joint="{j["mimic"][0]}" multiplier="{j["mimic"][1]}" offset="0"/>'
        out.append(s + "</joint>")
    out.append("</robot>")
    (root / "robot.urdf").write_text("\n".join(out))
    return root / "robot.urdf"


def _carcass(W, D, H, T, *, front_open=True):
    parts = [box((W, D, T), (0, 0, T / 2)), box((W, D, T), (0, 0, H - T / 2)),
             box((T, D, H - 2 * T), (-W / 2 + T / 2, 0, H / 2)), box((T, D, H - 2 * T), (W / 2 - T / 2, 0, H / 2)),
             box((W - 2 * T, T, H - 2 * T), (0, D / 2 - T / 2, H / 2))]
    return union(*parts)


def cabinet_door(root: Path, *, handle: str = "bar", negative: bool = False) -> Path:
    """Wall cabinet 0.5 x 0.35 x 0.6 with one door hinged on its left front edge (opens outward,
    about -Z).  handle: "bar" (vertical bar on 30 mm standoffs) | "knob" | "none" (flush)."""
    W, D, H, T = 0.5, 0.35, 0.6, 0.018
    carcass = _carcass(W, D, H, T)
    dw, dh, dt = W - 0.004, H - 0.004, 0.018
    y0 = -D / 2 - 0.001 - dt / 2                       # door 1 mm proud of the carcass front
    door = [box((dw, dt, dh), (0, y0, H / 2))]
    hx = W / 2 - 0.06
    if handle == "bar":
        door += [box((0.012, 0.03, 0.012), (hx, y0 - dt / 2 - 0.015, H / 2 + 0.08)),
                 box((0.012, 0.03, 0.012), (hx, y0 - dt / 2 - 0.015, H / 2 - 0.08)),
                 cyl(0.007, 0.20, (hx, y0 - dt / 2 - 0.037, H / 2))]
    elif handle == "knob":
        door += [cyl(0.006, 0.025, (hx, y0 - dt / 2 - 0.0125, H / 2), axis="y"),
                 cyl(0.016, 0.018, (hx, y0 - dt / 2 - 0.034, H / 2), axis="y")]
    links = {"carcass": (carcass, (0, 0, 0)), "door": (union(*door), (-W / 2, y0, H / 2))}
    # negative: the same door with the axis flipped, so it opens towards q = -1.6 (Articraft's habit)
    joints = [{"name": "door_hinge", "type": "revolute", "parent": "carcass", "child": "door",
               "axis": "0 0 1" if negative else "0 0 -1", "lower": -1.6 if negative else 0, "upper": 0 if negative else 1.6}]
    return write_asset(root, links, joints)


def drawer_unit(root: Path, *, handle: str = "knob") -> Path:
    """One drawer in an open-front carcass.  handle: "knob" | "bar" | "none" (flush front)."""
    W, D, H, T = 0.45, 0.45, 0.20, 0.015
    carcass = _carcass(W, D, H, T)
    dw, dd, dh = W - 2 * T - 0.004, D - T - 0.006, H - 2 * T - 0.004
    yf = -D / 2 - 0.001                                  # drawer front face, 1 mm proud
    parts = [box((W - 0.004, 0.018, H - 0.004), (0, yf + 0.009, H / 2)),                        # front panel
             box((dw, dd - 0.018, 0.010), (0, yf + 0.018 + (dd - 0.018) / 2, T + 0.002 + 0.005)),  # bottom
             box((0.012, dd - 0.018, dh - 0.02), (-dw / 2 + 0.006, yf + 0.018 + (dd - 0.018) / 2, H / 2)),
             box((0.012, dd - 0.018, dh - 0.02), (dw / 2 - 0.006, yf + 0.018 + (dd - 0.018) / 2, H / 2))]
    if handle == "knob":
        parts += [cyl(0.006, 0.022, (0, yf - 0.011, H / 2), axis="y"), cyl(0.017, 0.018, (0, yf - 0.031, H / 2), axis="y")]
    elif handle == "bar":
        parts += [box((0.012, 0.03, 0.012), (-0.07, yf - 0.015, H / 2)), box((0.012, 0.03, 0.012), (0.07, yf - 0.015, H / 2)),
                  cyl(0.007, 0.18, (0, yf - 0.037, H / 2), axis="x")]
    links = {"carcass": (carcass, (0, 0, 0)), "drawer": (union(*parts), (0, yf, H / 2))}
    joints = [{"name": "drawer_slide", "type": "prismatic", "parent": "carcass", "child": "drawer", "axis": "0 -1 0",
               "lower": 0, "upper": 0.30}]
    return write_asset(root, links, joints)


def chest_lid(root: Path, *, lip: bool = True) -> Path:
    """A chest whose lid is hinged at the back top edge (opens up about -X); ``lip``: a 25 mm
    front lip overhanging the front face (the edge a hand — or a gripper — lifts)."""
    W, D, H, T = 0.6, 0.4, 0.4, 0.02
    walls = union(box((W, D, T), (0, 0, T / 2)), box((T, D, H), (-W / 2 + T / 2, 0, H / 2)),
                  box((T, D, H), (W / 2 - T / 2, 0, H / 2)), box((W - 2 * T, T, H), (0, -D / 2 + T / 2, H / 2)),
                  box((W - 2 * T, T, H), (0, D / 2 - T / 2, H / 2)))
    lid = [box((W, D, 0.02), (0, 0, H + 0.001 + 0.01))]
    if lip:
        lid.append(box((W * 0.5, 0.025, 0.02), (0, -D / 2 - 0.0125, H + 0.001 + 0.01)))
    links = {"chest": (walls, (0, 0, 0)), "lid": (union(*lid), (0, D / 2, H + 0.001))}
    joints = [{"name": "lid_hinge", "type": "revolute", "parent": "chest", "child": "lid", "axis": "-1 0 0",
               "lower": 0, "upper": 1.6}]
    return write_asset(root, links, joints)


def oven_knob(root: Path) -> Path:
    """An appliance front panel with one control knob turning about its own axis (Y, out of the
    panel towards -Y): a knob on a 10 mm stem, 36 mm across, 22 mm deep."""
    panel = box((0.5, 0.05, 0.2), (0, 0, 0.1))
    knob = union(cyl(0.005, 0.012, (0.1, -0.031, 0.12), axis="y"), cyl(0.018, 0.022, (0.1, -0.048, 0.12), axis="y"))
    links = {"panel": (panel, (0, 0, 0)), "knob": (knob, (0.1, -0.025, 0.12))}
    joints = [{"name": "knob_turn", "type": "revolute", "parent": "panel", "child": "knob", "axis": "0 -1 0",
               "lower": 0, "upper": 4.7}]
    return write_asset(root, links, joints)


def push_button(root: Path) -> Path:
    """An appliance panel with one push button: a 20 mm cap standing 12 mm proud, 6 mm of travel
    into the panel (towards +Y; the panel's face is at y = -0.025)."""
    panel = box((0.4, 0.05, 0.2), (0, 0, 0.1))
    cap = cyl(0.010, 0.012, (0.0, -0.031, 0.12), axis="y")
    links = {"panel": (panel, (0, 0, 0)), "button": (cap, (0.0, -0.031, 0.12))}
    joints = [{"name": "button_press", "type": "prismatic", "parent": "panel", "child": "button", "axis": "0 1 0",
               "lower": 0, "upper": 0.006}]
    return write_asset(root, links, joints)
