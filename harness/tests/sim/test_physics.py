"""Declared physical properties (codeverse3d.sim.physics) reach the simulator."""

from __future__ import annotations

import xml.etree.ElementTree as ET

import pytest

from codeverse3d.contracts.physics import JointPhysics, PartPhysics, PhysicsPlan
from codeverse3d.sim.package import export_sim_package

from . import assets as A

mujoco = pytest.importorskip("mujoco")


def _phys(**kw) -> PhysicsPlan:
    base = {"mounting": "floor", "total_mass_kg": 20.0, "parts": [], "joints": []}
    return PhysicsPlan.model_validate({**base, **kw})


def test_a_declared_mass_replaces_the_density_estimate(tmp_path):
    urdf = A.cabinet_door(tmp_path / "asset", handle="bar")
    guessed = export_sim_package(urdf, tmp_path / "a")
    pkg = export_sim_package(urdf, tmp_path / "b", physics=_phys(parts=[PartPhysics(part="Door", mass_kg=3.5)]))
    assert pkg.links["door"].mass_kg == pytest.approx(3.5)
    assert pkg.links["door"].mass_source == "declared"
    assert pkg.links["carcass"].mass_source == "density"
    assert pkg.links["carcass"].mass_kg == pytest.approx(guessed.links["carcass"].mass_kg)


def test_a_counterbalanced_door_carries_no_weight(tmp_path):
    urdf = A.cabinet_door(tmp_path / "asset", handle="bar")
    pkg = export_sim_package(urdf, tmp_path / "s",
                             physics=_phys(joints=[JointPhysics(joint="door_hinge", spring="counterbalance")]))
    body = ET.parse(pkg.model_xml).getroot().find(".//body[@name='door']")
    assert body is not None and body.get("gravcomp") == "1"
    assert pkg.joints["door_hinge"].spring == "counterbalance"


def test_a_return_spring_brings_a_button_back(tmp_path):
    urdf = A.push_button(tmp_path / "asset")
    joint = next(j for j in ET.parse(urdf).getroot().iter("joint") if j.get("type") == "prismatic").get("name")
    pkg = export_sim_package(urdf, tmp_path / "s", physics=_phys(joints=[JointPhysics(joint=joint, spring="return")]))
    assert pkg.joints[joint].stiffness > 0
    m = mujoco.MjModel.from_xml_path(pkg.model_xml)
    d = mujoco.MjData(m)
    k = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, joint)
    lo, hi = m.jnt_range[k]
    d.qpos[m.jnt_qposadr[k]] = hi if abs(hi) > abs(lo) else lo     # pressed all the way in
    for _ in range(int(2.0 / m.opt.timestep)):
        mujoco.mj_step(m, d)
    assert abs(d.qpos[m.jnt_qposadr[k]]) < 0.2 * max(abs(lo), abs(hi))


def test_a_wall_cabinet_hangs_above_the_test_floor(tmp_path):
    urdf = A.cabinet_door(tmp_path / "asset", handle="bar")
    pkg = export_sim_package(urdf, tmp_path / "s", physics=_phys(mounting="wall"))
    floor = ET.parse(pkg.model_xml).getroot().find(".//geom[@name='floor']")
    assert floor is not None and float(floor.get("pos").split()[2]) == pytest.approx(-1.2)
    assert pkg.mounting == "wall" and pkg.floor_z == pytest.approx(-1.2)
