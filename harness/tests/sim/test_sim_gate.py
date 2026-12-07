"""C3D_SIM_GATE / C3D_SIM_GRIPPER: the gate on a built workspace, the switch-gated tool, and
byte-identical prompts with the switch off."""

from __future__ import annotations

import shutil

import pytest

from codeverse3d.sim.checks import SIM_GATE
from codeverse3d.sim.gate import SIM_GRIP_GATE, sim_gates
from codeverse3d.spatial.registry import list_tools

from . import assets as A

pytest.importorskip("mujoco")


def _built(tmp_ws, make):
    """A workspace whose artifacts/ hold a URDF build, as the urdf_blender runtime leaves them."""
    src = make(tmp_ws.root.parent / "asset")
    tmp_ws.artifacts.mkdir(parents=True, exist_ok=True)
    shutil.copy(src, tmp_ws.artifacts / "robot.urdf")
    shutil.copytree(src.parent / "meshes", tmp_ws.artifacts / "meshes", dirs_exist_ok=True)
    return tmp_ws


def test_a_door_with_a_bar_handle_passes_both_gates(tmp_ws):
    ws = _built(tmp_ws, lambda r: A.cabinet_door(r, handle="bar"))
    reports, summary = sim_gates(ws, None, gripper=True)
    by = {r.gate: r for r in reports}
    assert by[SIM_GATE].passed and by[SIM_GRIP_GATE].passed, [f.as_line() for r in reports for f in r.findings]
    assert summary["checks"]["operable"] and summary["gripper"] == {"ok": 2, "n": 2}
    assert (ws.artifacts / "sim" / "model.xml").is_file() and (ws.artifacts / "sim" / "sim_report.json").is_file()


def test_a_flush_door_fails_the_gripper_gate_with_an_affordance_finding(tmp_ws):
    ws = _built(tmp_ws, lambda r: A.cabinet_door(r, handle="none"))
    reports, _ = sim_gates(ws, None, gripper=True)
    by = {r.gate: r for r in reports}
    assert by[SIM_GATE].passed                                   # it moves fine ...
    grip = by[SIM_GRIP_GATE]
    assert not grip.passed                                       # ... but nothing can hold it
    [f] = grip.errors
    assert f.target == "door_hinge" and f.data["kind"] == "sim_grip_no_affordance"
    assert "25 mm" in f.fix_hint


def test_no_build_is_a_harness_warning_not_an_agent_error(tmp_ws):
    reports, _ = sim_gates(tmp_ws, None)
    [r] = reports
    assert r.passed and r.findings[0].data.get("harness_failure")


def test_sim_check_is_offered_only_with_the_switch_on(switch):
    switch("C3D_SIM_GATE", None)
    assert "sim_check" not in {t.name for t in list_tools(track="articulated_object")}
    switch("C3D_SIM_GATE", "1")
    names = {t.name for t in list_tools(track="articulated_object")}
    assert "sim_check" in names and "joint_sweep" in names
    assert "sim_check" not in {t.name for t in list_tools(track="static_object")}
