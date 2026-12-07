"""Gripper interaction tests against synthetic controls with KNOWN answers.

Positive controls (a handle, a knob, a lip) must open by a grasp and close by a push with the
first candidate and modest force; negative controls (a flush door / drawer / lid) must FAIL to
open for the right reason — nothing on the moving part can be held — and still close by a push.
"""

from __future__ import annotations

import pytest

from codeverse3d.sim.gripper import MAX_PULL_N, affordance, run_gripper_suite, run_gripper_test
from codeverse3d.sim.package import export_sim_package
from codeverse3d.spatial.joints_model import load_urdf

from . import assets as A

pytest.importorskip("mujoco")


def _run(tmp_path, make, joint, direction):
    urdf = make(tmp_path / "asset")
    pkg = export_sim_package(urdf, tmp_path / "sim")
    return run_gripper_test(pkg.model_xml, load_urdf(urdf, urdf.parent / "meshes"), joint, direction)


@pytest.mark.parametrize("make,joint,kind", [
    (lambda r: A.cabinet_door(r, handle="bar"), "door_hinge", "handle"),
    (lambda r: A.cabinet_door(r, handle="knob"), "door_hinge", "handle"),
    (lambda r: A.drawer_unit(r, handle="knob"), "drawer_slide", "handle"),
    (lambda r: A.drawer_unit(r, handle="bar"), "drawer_slide", "handle"),
    (lambda r: A.chest_lid(r, lip=True), "lid_hinge", "edge"),
], ids=["door_bar", "door_knob", "drawer_knob", "drawer_bar", "lid_lip"])
def test_a_part_with_something_to_hold_opens_by_a_grasp(tmp_path, make, joint, kind):
    r = _run(tmp_path, make, joint, "open")
    assert r.ok, (r.note, r.attempts)
    assert r.contact is not None and r.contact.kind == kind
    assert r.frac >= 0.95 and r.peak_force_n < MAX_PULL_N and not r.slipped


@pytest.mark.parametrize("make,joint", [
    (lambda r: A.cabinet_door(r, handle="none"), "door_hinge"),
    (lambda r: A.drawer_unit(r, handle="none"), "drawer_slide"),
    (lambda r: A.chest_lid(r, lip=False), "lid_hinge"),
], ids=["door_flush", "drawer_flush", "lid_flush"])
def test_a_flush_part_cannot_be_opened_and_says_why(tmp_path, make, joint):
    r = _run(tmp_path, make, joint, "open")
    assert not r.ok and r.stage == "approach"
    assert r.attempts and all("no collision-free start pose" in a for a in r.attempts)


@pytest.mark.parametrize("make,joint", [
    (lambda r: A.cabinet_door(r, handle="none"), "door_hinge"),
    (lambda r: A.drawer_unit(r, handle="none"), "drawer_slide"),
    (lambda r: A.chest_lid(r, lip=False), "lid_hinge"),
    (lambda r: A.cabinet_door(r, handle="bar"), "door_hinge"),
], ids=["door_flush", "drawer_flush", "lid_flush", "door_bar"])
def test_an_open_part_closes_by_a_push(tmp_path, make, joint):
    r = _run(tmp_path, make, joint, "close")
    assert r.ok, (r.note, r.attempts)
    assert r.contact is not None and r.contact.kind == "push"


def test_a_knob_turns_by_a_twist_both_ways(tmp_path):
    """A knob's centre does not move when it turns, so only an along-axis twist grasp can turn it."""
    for direction in ("open", "close"):
        r = _run(tmp_path / direction, A.oven_knob, "knob_turn", direction)
        assert r.ok, (direction, r.note, r.attempts)
        assert r.contact is not None and r.contact.kind == "twist" and r.frac >= 0.95


def test_a_door_that_opens_towards_negative_q_is_grasped_from_outside(tmp_path):
    """Range [-1.6, 0]: the pull is along the motion for NEGATIVE dq; planning along +q's motion
    approached the handle from inside the door."""
    for direction in ("open", "close"):
        r = _run(tmp_path / direction, lambda root: A.cabinet_door(root, handle="bar", negative=True), "door_hinge", direction)
        assert r.ok, (direction, r.note, r.attempts)
        assert r.frac >= 0.95


def test_a_button_is_pressed_not_pulled_and_a_knob_is_a_knob(tmp_path):
    urdf = A.push_button(tmp_path / "button")
    pkg = export_sim_package(urdf, tmp_path / "button_sim")
    robot = load_urdf(urdf, urdf.parent / "meshes")
    assert affordance(robot, tmp_path / "button_sim", robot.joints["button_press"]) == "button"
    rep = run_gripper_suite(pkg.model_xml, robot)
    assert [(r.direction, r.affordance) for r in rep.results] == [("press", "button")]
    assert rep.ok, [(r.note, r.attempts) for r in rep.results]
    urdf = A.oven_knob(tmp_path / "knob")
    export_sim_package(urdf, tmp_path / "knob_sim")
    robot = load_urdf(urdf, urdf.parent / "meshes")
    assert affordance(robot, tmp_path / "knob_sim", robot.joints["knob_turn"]) == "knob"
