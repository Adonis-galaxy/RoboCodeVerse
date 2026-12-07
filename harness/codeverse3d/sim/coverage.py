"""End-effector coverage of an asset's tasks (owner 2026-10-08: an asset is a better sim asset the more
end-effectors can operate it; one that only a single tool can work is fitted to that tool).

``task_coverage`` tries each end-effector ON ITS OWN: three parallel jaws (``franka`` Franka-hand sized, ``slim`` long
thin fingers, ``wide`` 140 mm stroke) and a 40 mm ``suction`` cup.  Each may first open what blocks the part (the
declared operation order, else the parts the strict attempt was blocked by), push instead of pull (parallel jaws,
opening), or go at half speed; it covers the task if any of that works, under the same physics, force limits and
success rule as the interaction tests.

COVERAGE RULE (``sim_coverage`` gate): a task passes when a parallel jaw AND at least ``MIN_EES`` end-effectors in all
can do it.  The feedback names the end-effectors that fail, why, and what a REAL product has that would let them
(clearance around the grip feature, a flat panel patch, a clear swept path), never a test-only fixture.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from codeverse3d.sim import gripper as G
from codeverse3d.sim import portfolio as PF
from codeverse3d.spatial.joints_model import Robot

EES = ("franka", "slim", "wide", "suction")
PARALLEL = ("franka", "slim", "wide")
MIN_EES = 2

#: (substring of a failure note, what the real product has that lets the end-effector in)
HINTS = (
    ("no collision-free start pose", "leave room for fingers around the real grip feature: about 30 mm between it and "
                                     "the face and the neighbouring parts"),
    ("nothing to", "the real grip feature (pull, recess, lip) must stand clear of the face enough to pinch, about 15 mm"),
    ("no flat face", "real panels have a flat area: keep a flat patch of at least 40 mm on the moving part"),
    ("blocked by", "keep the swept path clear: the moving part hits the named part on its way"),
    ("let go", "too heavy or stiff for a vacuum cup: check the declared mass and springs against the real product"),
)


class EEResult(BaseModel):
    ee: str
    ok: bool = False
    how: str = ""
    note: str = ""


class TaskCoverage(BaseModel):
    joint: str
    direction: str
    affordance: str
    results: list[EEResult] = Field(default_factory=list)

    @property
    def ok_ees(self) -> list[str]:
        return [r.ee for r in self.results if r.ok]

    @property
    def passes(self) -> bool:
        return coverage_ok(self.ok_ees)


def coverage_ok(ok_ees: list[str]) -> bool:
    return any(e in PARALLEL for e in ok_ees) and len(set(ok_ees)) >= MIN_EES


def hint(note: str) -> str:
    n = (note or "").lower()
    return next((h for key, h in HINTS if key in n), "")


def _presets(robot: Robot, joint: str, strict: G.GripperResult, first_open: list[str] | None) -> list[tuple[str, dict]]:
    pre = [x for x in (first_open or []) if x in robot.joints and x != joint and robot.joints[x].movable]
    if not pre:
        own = set(G.moving_group(robot, robot.joints[joint]))
        for b in [*strict.blocked_by, *strict.jammed_against]:
            if b not in own:
                oj = PF._owner_joint(robot, b, {joint})
                if oj and oj not in pre:
                    pre.append(oj)
        pre = pre[:1]
    out = [("", {})]
    if pre:
        pose: dict[str, float] = {}
        for x in pre:
            pose.update(PF._open_pose(robot, x))
        out.append(("+first:" + ",".join(pre), pose))
    return out


def _try(model_xml: Path, robot: Robot, joint: str, direction: str, ee: str, presets, kind: str) -> EEResult:
    note = ""
    for pname, preset in presets:
        if ee == "suction":
            if direction == "press":
                return EEResult(ee=ee, note="a vacuum cup cannot press")
            r = PF.run_suction_test(model_xml, robot, joint, direction, preset=preset or None)
            if r.ok:
                return EEResult(ee=ee, ok=True, how="suction" + pname)
            note = r.note
            continue
        strategies: list[tuple[str, dict]] = [("", {}), ("+slow", {"speed": PF.SLOW})]
        if direction == "open" and kind not in ("knob", "button"):
            strategies.insert(1, ("+push", {"push_open": True}))
        for sname, kw in strategies:
            if ee == "franka":
                r = G.run_gripper_test(model_xml, robot, joint, direction, preset=preset or None, **kw)
            else:
                with G.gripper_profile(ee):
                    r = G.run_gripper_test(model_xml, robot, joint, direction, preset=preset or None, **kw)
            if r.ok:
                return EEResult(ee=ee, ok=True, how=ee + sname + pname)
            note = r.note
    return EEResult(ee=ee, note=note[:160])


def task_coverage(model_xml: Path | str, robot: Robot, joint: str, direction: str, kind: str,
                  first_open: list[str] | None = None) -> TaskCoverage:
    model_xml = Path(model_xml)
    strict = G.run_gripper_test(model_xml, robot, joint, direction)
    presets = _presets(robot, joint, strict, first_open)
    tc = TaskCoverage(joint=joint, direction=direction, affordance=kind)
    for ee in EES:
        if ee == "franka" and strict.ok:
            tc.results.append(EEResult(ee=ee, ok=True, how="franka"))
            continue
        tc.results.append(_try(model_xml, robot, joint, direction, ee, presets, kind))
    return tc


def coverage_suite(model_xml: Path | str, robot: Robot, first_open: dict[str, list[str]] | None = None) -> list[TaskCoverage]:
    """Every independent joint, the tasks its affordance calls for (spinners are not scored)."""
    pkg_dir = Path(model_xml).parent
    out = []
    for j in robot.independent_joints():
        kind = G.affordance(robot, pkg_dir, j)
        if kind == "spinner":
            continue
        for direction in G.TASKS[kind]:
            out.append(task_coverage(model_xml, robot, j.name, direction, kind, (first_open or {}).get(j.name)))
    return out
