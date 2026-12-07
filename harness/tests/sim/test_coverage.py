"""End-effector coverage: the rule, the hints and the gate report (pure python, no MuJoCo)."""

from codeverse3d.sim.coverage import EEResult, TaskCoverage, coverage_ok, hint
from codeverse3d.sim.gate import coverage_gate_report


def _tc(oks: dict[str, bool], notes: dict[str, str] | None = None) -> TaskCoverage:
    notes = notes or {}
    return TaskCoverage(joint="door_hinge", direction="open", affordance="door",
                        results=[EEResult(ee=e, ok=v, note=notes.get(e, "")) for e, v in oks.items()])


def test_rule_needs_a_parallel_jaw_and_a_second_end_effector():
    assert coverage_ok(["franka", "suction"])
    assert coverage_ok(["slim", "wide"])
    assert not coverage_ok(["suction"])
    assert not coverage_ok(["franka"])
    assert not coverage_ok([])


def test_hints_name_real_product_features():
    assert "30 mm" in hint("no collision-free start pose for the gripper at this part")
    assert "flat" in hint("no flat face for a suction cup that the motion pulls along")
    assert hint("something unforeseen") == ""


def test_gate_fails_a_suction_only_task_with_hints_and_passes_a_covered_one():
    bad = _tc({"franka": False, "slim": False, "wide": False, "suction": True},
              {e: "no collision-free start pose for the gripper at this part" for e in ("franka", "slim", "wide")})
    good = _tc({"franka": True, "slim": False, "wide": False, "suction": True})
    rep = coverage_gate_report([bad, good])
    assert not rep.passed
    assert len(rep.errors) == 1
    f = rep.errors[0]
    assert "only suction" in f.message and "30 mm" in f.fix_hint and "do not add a handle" in f.fix_hint
    assert coverage_gate_report([good]).passed
