"""codeverse3d.sim: MuJoCo export + checks on synthetic assets (no Blender, no API).

Assets are written the way ``urdf_blender`` writes them: per-link GLB meshes holding WORLD
coordinates at rest, link frames at their pivots, visual origin = −pivot.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import trimesh

from codeverse3d.sim import params as P
from codeverse3d.sim.checks import findings, run_checks
from codeverse3d.sim.collision import decompose_link
from codeverse3d.sim.inertia import link_mass
from codeverse3d.sim.mjcf import SelfCollision
from codeverse3d.sim.package import export_sim_package
from codeverse3d.spatial.joints_model import load_urdf

mujoco = pytest.importorskip("mujoco")


def _box(size, center) -> trimesh.Trimesh:
    return trimesh.creation.box(extents=size, transform=trimesh.transformations.translation_matrix(center))


def _union(*meshes: trimesh.Trimesh) -> trimesh.Trimesh:
    """Disjoint pieces in one link mesh — what a script that builds a link from primitives exports."""
    return trimesh.util.concatenate(list(meshes))


def write_asset(root: Path, links: dict[str, tuple[trimesh.Trimesh, tuple[float, float, float]]],
                joints: list[dict]) -> Path:
    """links: name -> (world-coordinate mesh, pivot); joints: dicts with name/type/parent/child/axis/lower/upper/mimic."""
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
            if j["type"] != "continuous":
                s += f'<limit lower="{j["lower"]}" upper="{j["upper"]}" effort="10" velocity="1"/>'
            else:
                s += '<limit effort="10" velocity="1"/>'
        if j.get("mimic"):
            s += f'<mimic joint="{j["mimic"][0]}" multiplier="{j["mimic"][1]}" offset="0"/>'
        out.append(s + "</joint>")
    out.append("</robot>")
    (root / "robot.urdf").write_text("\n".join(out))
    return root / "robot.urdf"


def pedal_bin(root: Path) -> Path:
    """Body + lid hinged at the back top edge (opens up about -X) + knob fixed on the lid."""
    W, D, H, T = 0.25, 0.25, 0.35, 0.01
    walls = _union(_box((W, D, T), (0, 0, T / 2)),                                    # floor
                   _box((T, D, H), (-W / 2 + T / 2, 0, H / 2)), _box((T, D, H), (W / 2 - T / 2, 0, H / 2)),
                   _box((W - 2 * T, T, H), (0, -D / 2 + T / 2, H / 2)), _box((W - 2 * T, T, H), (0, D / 2 - T / 2, H / 2)))
    lid = _box((W, D, T), (0, 0, H + 0.001 + T / 2))
    knob = _box((0.03, 0.03, 0.02), (0, -D / 2 + 0.04, H + 0.001 + T + 0.0085))
    links = {"body": (walls, (0, 0, 0)), "lid": (lid, (0, D / 2, H + 0.001)),
             "knob": (knob, (0, -D / 2 + 0.04, H + 0.001 + T))}
    joints = [{"name": "lid_hinge", "type": "revolute", "parent": "body", "child": "lid", "axis": "-1 0 0",
               "lower": 0, "upper": 1.5},
              {"name": "knob_fix", "type": "fixed", "parent": "lid", "child": "knob"}]
    return write_asset(root, links, joints)


def drawer_cabinet(root: Path, *, stop_gap: float) -> Path:
    """An open-front carcass with one drawer; a fixed STOP bar sits ``stop_gap`` m in front of the
    drawer front (negative = the bar overlaps the drawer's path inside its range)."""
    W, D, H, T = 0.40, 0.40, 0.20, 0.012
    carcass = _union(_box((W, D, T), (0, 0, T / 2)), _box((W, D, T), (0, 0, H - T / 2)),
                     _box((T, D, H), (-W / 2 + T / 2, 0, H / 2)), _box((T, D, H), (W / 2 - T / 2, 0, H / 2)),
                     _box((W, T, H), (0, D / 2 - T / 2, H / 2)))
    dw, dd, dh = W - 2 * T - 0.004, D - T - 0.004, H - 2 * T - 0.004
    drawer = _union(_box((dw, T, dh), (0, -D / 2 + T / 2, H / 2)),                         # front
                    _box((dw, dd - T, 0.008), (0, -D / 2 + T + (dd - T) / 2, T + 0.002 + 0.004)))  # bottom
    stop = _box((0.08, 0.02, 0.02), (0, -D / 2 - 0.10 - stop_gap - 0.01, H / 2))        # bar in the drawer's path
    links = {"carcass": (carcass, (0, 0, 0)), "drawer": (drawer, (0, -D / 2, H / 2)),
             "stop": (stop, (0, -D / 2 - 0.10, H / 2))}
    joints = [{"name": "slide", "type": "prismatic", "parent": "carcass", "child": "drawer", "axis": "0 -1 0",
               "lower": 0, "upper": 0.25},
              {"name": "stop_fix", "type": "fixed", "parent": "carcass", "child": "stop"}]
    return write_asset(root, links, joints)


def door_and_bolt(root: Path) -> Path:
    """A cabinet door swinging out (about -Z at its left front edge) into a sliding bolt — a
    SIBLING link on its own prismatic joint, so the pair collides under every self-collision mode."""
    carcass = _union(_box((0.4, 0.4, 0.02), (0, 0, 0.01)), _box((0.02, 0.4, 0.4), (-0.19, 0, 0.2)),
                     _box((0.02, 0.4, 0.4), (0.19, 0, 0.2)))
    door = _box((0.4, 0.02, 0.38), (0.0, -0.212, 0.21))
    bolt = _box((0.04, 0.04, 0.04), (0.0, -0.45, 0.2))
    links = {"carcass": (carcass, (0, 0, 0)), "door": (door, (-0.2, -0.212, 0.21)), "bolt": (bolt, (0.0, -0.45, 0.2))}
    joints = [{"name": "door_hinge", "type": "revolute", "parent": "carcass", "child": "door", "axis": "0 0 -1",
               "lower": 0, "upper": 1.57},
              {"name": "bolt_slide", "type": "prismatic", "parent": "carcass", "child": "bolt", "axis": "1 0 0",
               "lower": 0, "upper": 0.02}]
    return write_asset(root, links, joints)


# ------------------------------------------------------------------ params / collision / inertia
@pytest.mark.parametrize("text,rho", [("polished yellow brass", 8500.0), ("quarter-sawn white oak", 700.0),
                                      ("brushed aluminium", 2700.0), ("dashboard trim", P.DEFAULT_DENSITY),
                                      ("tempered glass panels", 2500.0), ("", P.DEFAULT_DENSITY)])
def test_density_matches_whole_words(text, rho):
    assert P.density_for(text) == rho


def test_a_link_of_disjoint_primitives_gets_one_hull_per_piece():
    mesh = _union(_box((0.1, 0.1, 0.1), (0, 0, 0)), _box((0.1, 0.1, 0.1), (0.5, 0, 0)))
    mesh.merge_vertices()
    lc = decompose_link("two_boxes", mesh, decompose=False)
    assert len(lc.pieces) == 2 and all(p.source == "hull" for p in lc.pieces)
    # neither hull spans the gap between the boxes (the whole-link hull would)
    assert max(float(p.mesh.extents[0]) for p in lc.pieces) == pytest.approx(0.1, abs=1e-6)


def test_box_mass_properties_are_analytic():
    b = _box((0.2, 0.1, 0.4), (0.3, 0, 0))
    mp = link_mass([b], [], b, 1000.0)
    m = 1000.0 * 0.2 * 0.1 * 0.4
    assert mp.mass == pytest.approx(m)
    assert mp.com == pytest.approx([0.3, 0, 0], abs=1e-9)
    assert mp.inertia[0, 0] == pytest.approx(m * (0.1**2 + 0.4**2) / 12)
    assert mp.inertia[2, 2] == pytest.approx(m * (0.2**2 + 0.1**2) / 12)


# ------------------------------------------------------------------ export + checks
def test_pedal_bin_exports_exactly_and_is_operable(tmp_path):
    urdf = pedal_bin(tmp_path / "asset")
    pkg = export_sim_package(urdf, tmp_path / "sim")
    robot = load_urdf(urdf, urdf.parent / "meshes")
    rep = run_checks(pkg.model_xml, robot)
    assert rep.compiled, rep.compile_error
    assert rep.export_err_m is not None and rep.export_err_m < 1e-6
    assert rep.rest_contacts == []
    assert [t.joint for t in rep.traverse] == ["lid_hinge"] and rep.traverse[0].arrived
    assert rep.operable and rep.gravity_finite
    assert pkg.links["body"].collision["pieces"] == 5          # floor + four walls, not one solid block
    assert [f.data["kind"] for f in findings(rep)] == ["sim_pass"]


def test_a_drawer_with_2mm_clearance_slides_out_even_under_strict_self_collision(tmp_path):
    """No false positive: 2 mm all round, the stop beyond the stroke, every link pair colliding."""
    urdf = drawer_cabinet(tmp_path / "asset", stop_gap=0.20)
    pkg = export_sim_package(urdf, tmp_path / "sim", self_collision=SelfCollision.ALL)
    rep = run_checks(pkg.model_xml, load_urdf(urdf, urdf.parent / "meshes"))
    assert rep.rest_contacts == [] and rep.operable, [t.model_dump() for t in rep.traverse]


def test_a_stop_inside_the_stroke_jams_the_drawer_under_strict_self_collision(tmp_path):
    """The stop is welded to the carcass: under `adjacent` it belongs to the drawer's parent group
    (excluded, as in SAPIEN), under `all` it is a wall in the drawer's path."""
    urdf = drawer_cabinet(tmp_path / "asset", stop_gap=-0.05)    # the bar sits 5 cm inside the stroke
    robot = load_urdf(urdf, urdf.parent / "meshes")
    strict = run_checks(export_sim_package(urdf, tmp_path / "all", self_collision=SelfCollision.ALL).model_xml, robot)
    up = next(t for t in strict.traverse if t.side == "upper")
    assert not up.arrived and 0.1 < (up.frac or 0) < 0.9
    assert {up.blockers[0].a, up.blockers[0].b} == {"drawer", "stop"}
    assert run_checks(export_sim_package(urdf, tmp_path / "adj").model_xml, robot).operable


def test_a_door_swinging_into_a_sibling_jams_and_the_finding_names_both(tmp_path):
    urdf = door_and_bolt(tmp_path / "asset")
    pkg = export_sim_package(urdf, tmp_path / "sim")                # default: adjacent
    rep = run_checks(pkg.model_xml, load_urdf(urdf, urdf.parent / "meshes"))
    door = next(t for t in rep.traverse if t.joint == "door_hinge")
    assert not door.arrived and 0.2 < (door.frac or 0) < 0.8
    assert {door.blockers[0].a, door.blockers[0].b} == {"bolt", "door"}
    jam = [f for f in findings(rep) if f.data.get("kind") == "sim_collision_jam"]
    assert len(jam) == 1 and jam[0].target == "door_hinge" and "'bolt'" in jam[0].message


def test_self_collision_modes(tmp_path):
    """A drawer that rubs its own carcass (1 mm too wide) is legal under `adjacent` (the joint pair
    is excluded, as SAPIEN / MuJoCo-away-from-the-world do) and a rest contact under `all`."""
    urdf = drawer_cabinet(tmp_path / "asset", stop_gap=0.20)
    # widen the drawer front by rewriting its mesh: 6 mm wider than the opening allows
    W, D, H, T = 0.40, 0.40, 0.20, 0.012
    wide = _box((W - 2 * T + 0.006, T, H - 2 * T - 0.004), (0, -D / 2 + T / 2, H / 2))
    trimesh.Scene(wide).export(urdf.parent / "meshes" / "drawer.glb")
    robot = load_urdf(urdf, urdf.parent / "meshes")
    adj = run_checks(export_sim_package(urdf, tmp_path / "adj").model_xml, robot, traverse=False, gravity=False)
    strict = run_checks(export_sim_package(urdf, tmp_path / "all", self_collision=SelfCollision.ALL).model_xml,
                        robot, traverse=False, gravity=False)
    assert adj.rest_contacts == []
    assert any({c.a, c.b} == {"carcass", "drawer"} for c in strict.rest_contacts)


def test_mimic_becomes_a_joint_equality_and_the_follower_follows(tmp_path):
    """Two flaps on one box; the right flap mimics the left with multiplier 1."""
    base = _box((0.4, 0.2, 0.1), (0, 0, 0.05))
    left = _box((0.15, 0.2, 0.01), (-0.1, 0, 0.106))
    right = _box((0.15, 0.2, 0.01), (0.1, 0, 0.106))
    links = {"base": (base, (0, 0, 0)), "left": (left, (-0.175, 0, 0.101)), "right": (right, (0.175, 0, 0.101))}
    joints = [{"name": "left_hinge", "type": "revolute", "parent": "base", "child": "left", "axis": "0 -1 0",
               "lower": 0, "upper": 1.2},
              {"name": "right_hinge", "type": "revolute", "parent": "base", "child": "right", "axis": "0 1 0",
               "lower": 0, "upper": 1.2, "mimic": ("left_hinge", 1.0)}]
    urdf = write_asset(tmp_path / "asset", links, joints)
    pkg = export_sim_package(urdf, tmp_path / "sim")
    m = mujoco.MjModel.from_xml_path(pkg.model_xml)
    assert m.neq == 1
    rep = run_checks(pkg.model_xml, load_urdf(urdf, urdf.parent / "meshes"))
    assert [t.joint for t in rep.traverse] == ["left_hinge"]     # only the independent joint is driven
    assert rep.operable
