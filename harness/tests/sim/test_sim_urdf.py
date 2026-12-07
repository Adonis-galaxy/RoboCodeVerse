"""robot_sim.urdf: the package for URDF importers keeps the delivered kinematics exactly and
carries the same mass as the MJCF (MuJoCo's own URDF importer; PyBullet when installed)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from codeverse3d.sim.package import export_sim_package
from codeverse3d.spatial.joints_model import fk, load_urdf

from . import assets as A

mujoco = pytest.importorskip("mujoco")


def test_sim_urdf_keeps_the_kinematics_and_the_mass(tmp_path):
    urdf = A.chest_lid(tmp_path / "asset", lip=True)
    pkg = export_sim_package(urdf, tmp_path / "sim")
    orig = load_urdf(urdf, urdf.parent / "meshes")
    sim = load_urdf(Path(pkg.sim_urdf), Path(pkg.out_dir) / "meshes")
    for q in ({}, {"lid_hinge": 1.2}):
        a, b = fk(orig, q), fk(sim, q)
        assert max(float(np.abs(a[k] - b[k]).max()) for k in a) < 1e-9
    assert float(np.abs(orig.links["lid"].mesh.bounds - sim.links["lid"].mesh.bounds).max()) < 1e-6
    m_urdf = mujoco.MjModel.from_xml_path(pkg.sim_urdf)
    m_mjcf = mujoco.MjModel.from_xml_path(pkg.model_xml)
    assert float(m_urdf.body_mass.sum()) == pytest.approx(float(m_mjcf.body_mass.sum()), rel=1e-4)


def test_pybullet_loads_and_drives_the_sim_urdf(tmp_path):
    pb = pytest.importorskip("pybullet")
    urdf = A.chest_lid(tmp_path / "asset", lip=True)
    pkg = export_sim_package(urdf, tmp_path / "sim")
    cid = pb.connect(pb.DIRECT)
    try:
        pb.setGravity(0, 0, -9.81, physicsClientId=cid)
        rid = pb.loadURDF(pkg.sim_urdf, useFixedBase=True, flags=pb.URDF_USE_INERTIA_FROM_FILE, physicsClientId=cid)
        assert pb.getNumJoints(rid, physicsClientId=cid) == 1
        pb.setJointMotorControl2(rid, 0, pb.POSITION_CONTROL, targetPosition=1.4, force=200, physicsClientId=cid)
        for _ in range(2400):
            pb.stepSimulation(physicsClientId=cid)
        assert pb.getJointState(rid, 0, physicsClientId=cid)[0] == pytest.approx(1.4, abs=0.02)
    finally:
        pb.disconnect(cid)
