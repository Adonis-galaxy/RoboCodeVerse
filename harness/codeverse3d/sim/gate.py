"""The ``sim_check`` / ``sim_gripper`` gates: one function behind the round's gate AND the agent's
tool, so the two can never disagree (the lesson of the 2026-09-22 joint_sweep tool rewrite).

Findings are typed so the rubric's existing rules see them: a traversal jam or a rest-pose
contact is ``sim_collision_*`` and meets the ``joint_collision`` cap like a swept-pose collision
does; a gripper failure is ``sim_grip_*`` (uncapped — it becomes a revision task and a gate
error the round selector counts).  A failure of the harness's own machinery is a
``harness_failure`` WARN, never an agent repair (D60).
"""

from __future__ import annotations

import json
import logging
import time

from codeverse3d.config import get_settings
from codeverse3d.contracts.artifacts import GateFinding, GateReport, Severity
from codeverse3d.contracts.plan import ArticulatedPlan, Plan
from codeverse3d.sim.checks import SIM_GATE, SIM_GRIP_GATE, SimReport, gate_report, run_checks
from codeverse3d.sim.gripper import MAX_PULL_N, GripperReport, GripperResult, run_gripper_suite
from codeverse3d.sim.package import export_sim_package, load_plan
from codeverse3d.sim.physics import load_physics
from codeverse3d.spatial.joints_model import load_urdf
from codeverse3d.spatial.joints_sweep import find_urdf
from codeverse3d.workspace import Workspace

log = logging.getLogger(__name__)

SIM_DIR = "sim"
REPORT_JSON = "sim_report.json"


def _harness_failure(gate: str, msg: str) -> GateReport:
    return GateReport.of(gate, [GateFinding(gate=gate, severity=Severity.WARN, target="harness", message=msg,
                                            data={"kind": "sim_harness", "harness_failure": True})])


def _grip_finding(r: GripperResult) -> GateFinding | None:
    if r.ok:
        return None
    if r.affordance == "spinner":   # reported, never a task (a turntable inside a closed oven)
        return GateFinding(gate=SIM_GRIP_GATE, severity=Severity.INFO, target=r.joint,
                           message=f"joint '{r.joint}' spins freely and is not a manipulation task ({r.note})",
                           data={"kind": "sim_grip_spinner", "direction": r.direction})
    verb = {"open": "open", "close": "close", "press": "press"}[r.direction]
    c = r.contact
    where = f" (held at '{c.link}' piece {c.piece}, {c.kind})" if c else ""
    if r.stage in ("no_contact", "approach", "close") and r.direction in ("open", "press"):
        return GateFinding(
            gate=SIM_GRIP_GATE, severity=Severity.ERROR, target=r.joint,
            message=f"a parallel-jaw gripper cannot {verb} joint '{r.joint}': nothing on the moving part can be held "
                    "(no handle, knob, pull or lip the fingers can close around without hitting the object)",
            fix_hint="give the part that moves a handle, knob, pull or lip standing >= 25 mm proud with >= 25 mm "
                     "clear behind and around it for 18 mm-thick fingers — far from the hinge on a door or lid, "
                     "centred on a drawer front",
            data={"kind": "sim_grip_no_affordance", "direction": r.direction, "attempts": r.attempts[:4]})
    if r.stage in ("no_contact", "approach", "close"):
        return GateFinding(
            gate=SIM_GRIP_GATE, severity=Severity.ERROR, target=r.joint,
            message=f"a gripper cannot {verb} joint '{r.joint}' from 90 % open: no surface of the moving part can be "
                    "pushed or held without hitting the object",
            fix_hint="leave the moving part's outer face reachable when open (nothing in front of it within 60 mm)",
            data={"kind": "sim_grip_no_contact", "direction": r.direction, "attempts": r.attempts[:4]})
    if r.frac < 0.8:
        why = "the grasp slipped" if r.slipped else "the part did not follow"
        return GateFinding(
            gate=SIM_GRIP_GATE, severity=Severity.ERROR, target=r.joint,
            message=f"{verb}ing joint '{r.joint}' with a gripper{where}: it moved {r.frac:.0%} of the stroke and {why} "
                    f"(peak {r.peak_force_n:.0f} N)",
            fix_hint="check sim_check for a jam on this joint; otherwise give the handle a shape fingers can hold "
                     "(a bar on standoffs, a knob with a neck) rather than a flat plate",
            data={"kind": "sim_grip_failed", "direction": r.direction, "frac": r.frac, "force_n": r.peak_force_n})
    return GateFinding(
        gate=SIM_GRIP_GATE, severity=Severity.ERROR, target=r.joint,
        message=f"{verb}ing joint '{r.joint}'{where} needs {r.peak_force_n:.0f} N at the gripper (an arm sustains "
                f"~{MAX_PULL_N:.0f} N)",
        fix_hint="move the handle farther from the hinge, lighten the moving part, or remove rubbing along its path",
        data={"kind": "sim_grip_too_stiff", "direction": r.direction, "force_n": r.peak_force_n})


def gripper_gate_report(rep: GripperReport, duration_ms: int = 0) -> GateReport:
    fs = [f for f in (_grip_finding(r) for r in rep.results) if f is not None]
    if not any(f.severity == Severity.ERROR for f in fs):
        n = len({r.joint for r in rep.scored})
        fs.append(GateFinding(gate=SIM_GRIP_GATE, severity=Severity.INFO, target="model",
                              message=f"gripper check passed: every task on {n} joint(s) (open by a grasp, close by "
                                      "a push, press a button, turn a knob)", data={"kind": "sim_grip_pass"}))
    return GateReport.of(SIM_GRIP_GATE, fs, duration_ms=duration_ms)


def sim_gates(ws: Workspace, plan: Plan | None = None, *, gripper: bool = False,
              record_reference: bool = False) -> tuple[list[GateReport], dict]:
    """Export the round's URDF build to MuJoCo under ``artifacts/sim/`` and run the checks."""
    t0 = time.time()
    urdf = find_urdf(ws)
    if urdf is None:
        return [_harness_failure(SIM_GATE, "sim_check skipped: no artifacts/robot.urdf (the build did not export)")], {}
    try:
        import mujoco  # noqa: F401
    except ImportError:
        return [_harness_failure(SIM_GATE, "sim_check skipped: mujoco is not installed (pip install '3dcodeverse[sim]')")], {}
    art_plan = plan if isinstance(plan, ArticulatedPlan) else load_plan(ws.root)
    out = ws.artifacts / SIM_DIR
    robot = load_urdf(urdf, urdf.parent / "meshes")
    physics = load_physics(ws.root) if get_settings().sim_physics else None
    pkg = export_sim_package(urdf, out, plan=art_plan, cache_dir=get_settings().cache_dir / "sim_coacd", physics=physics)
    rep: SimReport = run_checks(pkg.model_xml, robot)
    reports = [gate_report(rep)]
    summary: dict = {"checks": rep.summary(), "duration_ms": rep.duration_ms}
    realism = get_settings().sim_realism
    if gripper and rep.compiled and realism:
        from codeverse3d.sim.portfolio import run_interaction_suite

        t1 = time.time()
        ops = declared_operations(physics, robot)
        if get_settings().sim_coverage:
            from codeverse3d.sim.coverage import coverage_suite

            covs = coverage_suite(pkg.model_xml, robot, first_open=declared_first_open(ops, robot))
            reports.append(coverage_gate_report(covs, duration_ms=int((time.time() - t1) * 1000)))
            summary["gripper"] = {"ok": sum(c.passes for c in covs), "n": len(covs), "coverage": True,
                                  "ee_per_task": round(sum(len(c.ok_ees) for c in covs) / max(1, len(covs)), 2)}
            (out / "coverage.json").write_text(json.dumps([c.model_dump() for c in covs], indent=1))
        else:
            prep = run_interaction_suite(pkg.model_xml, robot, first_open=declared_first_open(ops, robot))
            reports.append(portfolio_gate_report(prep, ops, duration_ms=int((time.time() - t1) * 1000)))
            scored = [r for r in prep.results if r.affordance != "spinner"]
            summary["gripper"] = {"ok": sum(r.ok for r in scored), "n": len(scored), "portfolio": True}
            (out / "portfolio.json").write_text(prep.model_dump_json(indent=1))
    elif gripper and rep.compiled:
        t1 = time.time()
        grep = run_gripper_suite(pkg.model_xml, robot)
        reports.append(gripper_gate_report(grep, duration_ms=int((time.time() - t1) * 1000)))
        summary["gripper"] = {"ok": sum(r.ok for r in grep.scored), "n": len(grep.scored)}
        (out / "gripper.json").write_text(grep.model_dump_json(indent=1))
    if realism and rep.compiled:
        try:
            reports.append(structure_gate(ws, out, robot, art_plan, record_reference=record_reference))
        except Exception as e:  # noqa: BLE001 — the harness's machinery, never an agent repair (D60)
            from codeverse3d.sim.checks import SIM_STRUCT_GATE

            reports.append(_harness_failure(SIM_STRUCT_GATE, f"sim_structure could not run: {type(e).__name__}: {e}"[:300]))
    (out / REPORT_JSON).write_text(json.dumps({"report": rep.model_dump(), "summary": summary}, indent=1))
    summary["total_ms"] = int((time.time() - t0) * 1000)
    return reports, summary


def report_text(reports: list[GateReport]) -> str:
    """Plain lines for a tool observation."""
    lines: list[str] = []
    for r in reports:
        lines.append(f"{r.gate}: {'PASS' if r.passed else 'FAIL'} — {len(r.errors)} error(s)")
        for f in r.findings:
            lines.append(f"  [{f.severity.value}] {f.as_line()}")
    return "\n".join(lines)



# ---------------------------------------------------------------------- Settings.sim_realism
REF_STRUCTURE = "sim_reference_structure.json"   # the run's first round-gate build, under artifacts/


def _by_snake(names) -> dict[str, str]:
    from codeverse3d.conventions import to_snake

    return {to_snake(n): n for n in names}


def declared_operations(physics, robot) -> dict[str, object]:
    """Robot joint name → its JointPhysics declaration (names matched like the plan's: snake case)."""
    from codeverse3d.conventions import to_snake

    if physics is None:
        return {}
    names = _by_snake(robot.joints)
    return {names[to_snake(jp.joint)]: jp for jp in physics.joints if to_snake(jp.joint) in names}


def declared_first_open(ops: dict[str, object], robot) -> dict[str, list[str]]:
    from codeverse3d.conventions import to_snake

    names = _by_snake(robot.joints)
    return {j: [names[to_snake(x)] for x in getattr(op, "first_open", []) if to_snake(x) in names] for j, op in ops.items()}


def portfolio_gate_report(rep, ops: dict[str, object], duration_ms: int = 0) -> GateReport:
    """sim_realism's gripper gate: a task fails only when EVERY tool of the portfolio fails it; the feedback names
    the real product's way of operating the part, never a gripper geometry (that is what made builders bolt bars
    onto doors)."""
    fs: list[GateFinding] = []
    for r in rep.results:
        if r.affordance == "spinner" or r.ok:
            continue
        op = ops.get(r.joint)
        how = (f" the way the real product is operated ({op.action}" + (f": {op.grip}" if op.grip else "") + ")"
               if op is not None else " the way the real product is operated")
        tried = "; ".join(f"{a.method}: {a.note[:70]}" for a in r.attempts[:5])
        fs.append(GateFinding(
            gate=SIM_GRIP_GATE, severity=Severity.ERROR, target=r.joint,
            message=f"no robot tool could {r.direction} joint '{r.joint}'{how} — tried {tried}",
            fix_hint="make the part operable the way the REAL product is: its real grip feature at the real size and "
                     "place, nothing in the way of the motion, a realistic weight. Do not add a handle, block or tab "
                     "the real product does not have, and do not remove or hollow out real features to pass",
            data={"kind": "sim_grip_portfolio_fail", "direction": r.direction,
                  "attempts": [a.model_dump() for a in r.attempts][:6]}))
    if not fs:
        n = len({r.joint for r in rep.results if r.affordance != "spinner"})
        fs.append(GateFinding(gate=SIM_GRIP_GATE, severity=Severity.INFO, target="model",
                              message=f"every task on {n} joint(s) is done by some robot tool", data={"kind": "sim_grip_pass"}))
    return GateReport.of(SIM_GRIP_GATE, fs, duration_ms=duration_ms)


def coverage_gate_report(covs, duration_ms: int = 0) -> GateReport:
    """sim_coverage's gripper gate: a task fails unless a parallel jaw AND another end-effector can do it
    (codeverse3d.sim.coverage.coverage_ok).  The feedback names the end-effectors that fail, why, and what the REAL
    product has that would let them in; never a test-only fixture."""
    from codeverse3d.sim.coverage import MIN_EES, hint

    fs: list[GateFinding] = []
    for c in covs:
        if c.passes:
            continue
        ok = c.ok_ees
        fails = [r for r in c.results if not r.ok]
        detail = "; ".join(f"{r.ee}: {r.note[:70]}" for r in fails[:4])
        hints = sorted({h for h in (hint(r.note) for r in fails) if h})
        fs.append(GateFinding(
            gate=SIM_GRIP_GATE, severity=Severity.ERROR, target=c.joint,
            message=(f"only {', '.join(ok) if ok else 'no end-effector'} can {c.direction} joint '{c.joint}'; a sim asset "
                     f"should work for a parallel gripper and {MIN_EES - 1}+ other end-effector(s) — {detail}"),
            fix_hint=("; ".join(hints) + ". " if hints else "") +
                     "Change only what the real product has (clearance, flat panel areas, a clear path, real weight); do "
                     "not add a handle, block or tab the real product does not have, and do not remove real features",
            data={"kind": "sim_coverage_fail", "direction": c.direction, "ok_ees": ok,
                  "results": [r.model_dump() for r in c.results]}))
    if not fs:
        n = len(covs)
        mean = sum(len(c.ok_ees) for c in covs) / max(1, n)
        fs.append(GateFinding(gate=SIM_GRIP_GATE, severity=Severity.INFO, target="model",
                              message=f"all {n} task(s) are done by a parallel jaw and another end-effector "
                                      f"({mean:.1f} end-effectors per task)", data={"kind": "sim_coverage_pass"}))
    return GateReport.of(SIM_GRIP_GATE, fs, duration_ms=duration_ms)


def structure_gate(ws: Workspace, pkg_dir, robot, plan, *, record_reference: bool) -> GateReport:
    """Compare this build's geometry with the run's first round-gate build and the plan; a judge flags the edits a
    real product would not have (codeverse3d.sim.structure)."""
    from codeverse3d.sim import structure as ST
    from codeverse3d.sim.checks import SIM_STRUCT_GATE

    ref = ws.artifacts / REF_STRUCTURE
    if not ref.is_file():
        if record_reference:
            ST.save(pkg_dir, robot, ref)
            return GateReport.of(SIM_STRUCT_GATE, [GateFinding(
                gate=SIM_STRUCT_GATE, severity=Severity.INFO, target="model",
                message="first build recorded as the structural reference", data={"kind": "sim_struct_reference"})])
        return GateReport.of(SIM_STRUCT_GATE, [GateFinding(
            gate=SIM_STRUCT_GATE, severity=Severity.INFO, target="model",
            message="no structural reference yet (it is recorded at the end of the first round)",
            data={"kind": "sim_struct_no_reference"})])
    art_plan = plan if isinstance(plan, ArticulatedPlan) else None
    changes = ST.group(ST.diff(ST.load(ref), ST.structure(pkg_dir, robot), art_plan))
    if not changes:
        return GateReport.of(SIM_STRUCT_GATE, [GateFinding(gate=SIM_STRUCT_GATE, severity=Severity.INFO, target="model",
                                                           message="no structural change since the first build",
                                                           data={"kind": "sim_struct_pass"})])
    prompt = f"{art_plan.object_name}: {art_plan.summary}" if art_plan else ""
    verdict, err = ST.judge(art_plan, prompt, changes, get_settings().default_judge)
    if verdict is None:
        return _harness_failure(SIM_STRUCT_GATE, f"structure judge failed: {err[:200]}")
    bad = [(changes[v.change], v.why) for v in verdict.verdicts if not v.realistic and 0 <= v.change < len(changes)]
    fs = [GateFinding(gate=SIM_STRUCT_GATE, severity=Severity.ERROR, target=c.link,
                      message=f"unrealistic edit: {c.text} — {why}",
                      fix_hint=verdict.summary or "restore what the real product has; undo edits made only to pass a test",
                      data={"kind": "sim_struct_unrealistic", "change": c.model_dump()}) for c, why in bad[:8]]
    if not fs:
        fs = [GateFinding(gate=SIM_STRUCT_GATE, severity=Severity.INFO, target="model",
                          message=f"{len(changes)} structural change(s) since the first build, all judged realistic",
                          data={"kind": "sim_struct_pass", "changes": len(changes)})]
    return GateReport.of(SIM_STRUCT_GATE, fs)
