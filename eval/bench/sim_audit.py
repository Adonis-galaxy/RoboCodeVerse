"""Audit RECORDED articulated deliverables for physics readiness (MuJoCo).

Every articulated run keeps ``deliverable/robot.urdf`` + ``meshes/`` and its ``plan.json``.
This exports each one with ``codeverse3d.sim`` (OBJ meshes, per-piece convex collision,
inertials from the plan's materials, joint dynamics) under one or more self-collision
modes, runs the MuJoCo checks, and sets the result beside the harness's own ``joint_sweep``
verdict for the delivered round.  No API spend: geometry only.

    python bench/sim_audit.py ../harness/bench/out/compare_art_v4_pf --modes adjacent,all --out /tmp/sim_audit

A deliverable counts once however many paths reach it (bench outputs are often symlinked).
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import hashlib
import json
import sys
import traceback
from pathlib import Path

for _p in (Path(__file__).resolve().parents[2] / "harness", Path(__file__).resolve().parents[1]):
    sys.path.insert(0, str(_p))  # this tree's codeverse3d (harness/) + the `bench` package (eval/)

from codeverse3d.sim.checks import findings, run_checks  # noqa: E402
from codeverse3d.sim.gripper import run_gripper_suite  # noqa: E402
from codeverse3d.sim.mjcf import SelfCollision  # noqa: E402
from codeverse3d.sim.package import export_sim_package, load_plan  # noqa: E402
from codeverse3d.sim.portfolio import run_interaction_suite  # noqa: E402
from codeverse3d.spatial.joints_model import load_urdf  # noqa: E402


def discover(roots: list[Path]) -> list[tuple[str, str, Path]]:
    """(prompt slug, arm, run dir) for every run with a deliverable URDF, deduplicated by real path.
    ``arm`` is the A/B rig's ``arms/<arm>/`` component, else the cell's backend directory."""
    seen: set[Path] = set()
    out: list[tuple[str, str, Path]] = []
    for root in roots:
        for urdf in sorted(root.rglob("deliverable/robot.urdf")):
            run = urdf.parent.parent.resolve()
            if run in seen:
                continue
            seen.add(run)
            parts = urdf.parts
            slug = parts[parts.index("cells") + 1] if "cells" in parts else run.name
            if "arms" in parts:
                arm = parts[parts.index("arms") + 1]
            elif "cells" in parts and len(parts) > parts.index("cells") + 2:
                arm = parts[parts.index("cells") + 2]
            else:
                arm = "-"
            out.append((slug, arm, run))
    return out


def harness_sweep(run: Path) -> str:
    """The delivered round's own joint_sweep verdict: clean | errors | unknown."""
    try:
        best = json.loads((run / "deliverable" / "manifest.json").read_text())["best_round"]
        g = json.loads((run / "artifacts" / "gates" / f"r{int(best):02d}" / "joint_sweep.json").read_text())
        return "errors" if any(f.get("severity") == "error" for f in g.get("findings", [])) else "clean"
    except Exception:  # noqa: BLE001
        return "unknown"


def physics_key(run: Path | str) -> str:
    """The file name a run's declared physics is stored under in a --physics-dir (bench/physics_offline.py)."""
    return hashlib.sha1(str(Path(run).resolve()).encode()).hexdigest()[:16] + ".json"


def load_physics_for(physics_dir: Path, run: Path | str):
    from codeverse3d.contracts.physics import PhysicsPlan

    f = Path(physics_dir) / physics_key(run)
    if not f.is_file():
        return None
    d = json.loads(f.read_text())
    return PhysicsPlan.model_validate(d["physics"]) if d.get("physics") else None


def spec_first_open(spec_dir: Path | None, run: Path | str, robot) -> dict[str, list[str]] | None:
    """joint → joints to open first, from an operation spec that did not come from the generator (bench/op_spec.py)."""
    if spec_dir is None:
        return None
    f = Path(spec_dir) / physics_key(run)
    if not f.is_file():
        return None
    d = json.loads(f.read_text()).get("joints", {})
    return {j: [x for x in v.get("first_open", []) if x in robot.joints] for j, v in d.items() if j in robot.joints}


def audit_one(slug: str, arm: str, run: Path, modes: list[str], out: Path, cache: Path, gripper: bool = False,
              urdf: Path | None = None, collision: str = "pieces", portfolio: bool = False,
              mass_model: str = "shell", physics_dir: Path | None = None, spec_dir: Path | None = None) -> dict:
    """One asset: a harness run (``run/deliverable/robot.urdf`` + ``run/plan.json``) or, with
    ``urdf``, any URDF on disk (an external system's output — no plan, default densities)."""
    rec: dict = {"slug": slug, "arm": arm, "run": str(run),
                 "harness_sweep": harness_sweep(run) if urdf is None else "external", "modes": {}}
    try:
        if urdf is None:
            deliv = run / "deliverable"
            urdf_path, meshes = deliv / "robot.urdf", deliv / "meshes"
            plan = load_plan(run)
        else:
            urdf_path, meshes, plan = urdf, urdf.parent, None
        robot = load_urdf(urdf_path, meshes)
        rec["has_plan"] = plan is not None
        physics = None
        if physics_dir is not None:
            physics = load_physics_for(physics_dir, run)
        elif urdf is None:                         # declared in the loop (Settings.sim_physics)
            from codeverse3d.sim.physics import load_physics
            physics = load_physics(run)
        if physics is not None:
            rec["physics"] = physics.model_dump()
        tag = f"{slug}__{abs(hash(str(run))) % 10**8}"
        for mode in modes:
            pkg = export_sim_package(urdf_path, out / "pkgs" / tag / mode, meshes_dir=meshes, plan=plan,
                                     self_collision=SelfCollision(mode), cache_dir=cache, collision=collision,
                                     mass_model=mass_model, physics=physics)
            rep = run_checks(pkg.model_xml, robot)
            rec["modes"][mode] = {"summary": rep.summary(), "report": rep.model_dump(),
                                  "findings": [f.model_dump(mode="json") for f in findings(rep)],
                                  "mass_kg": round(sum(lr.mass_kg for lr in pkg.links.values()), 4),
                                  "pieces": sum(lr.collision.get("pieces", 0) for lr in pkg.links.values()),
                                  "decomposed": sum(lr.collision.get("decomposed", 0) for lr in pkg.links.values())}
            if gripper and mode == "adjacent":
                rec["gripper"] = run_gripper_suite(pkg.model_xml, robot).model_dump()
            if portfolio and mode == "adjacent":
                rec["portfolio"] = run_interaction_suite(pkg.model_xml, robot,
                                                         first_open=spec_first_open(spec_dir, run, robot)).model_dump()
    except Exception as e:  # noqa: BLE001 — one bad record must not stop the audit
        rec["error"] = f"{type(e).__name__}: {e}"
        rec["tb"] = traceback.format_exc()[-1500:]
    return rec


def report(rows: list[dict], modes: list[str]) -> str:
    lines = [f"{len(rows)} deliverables, {len({r['slug'] for r in rows})} prompts; "
             f"errors: {sum('error' in r for r in rows)}"]
    for mode in modes:
        ok = [r for r in rows if mode in r.get("modes", {})]
        s = [r["modes"][mode]["summary"] for r in ok]
        tr = [t for r in ok for t in r["modes"][mode]["report"]["traverse"]]
        lines.append(f"\n[{mode}] n={len(ok)}")
        lines.append(f"  compiles                       {sum(x['compiled'] for x in s)}/{len(s)}")
        errs = [x["export_err_mm"] for x in s if x["export_err_mm"] is not None]
        lines.append(f"  export error (max over links)  max {max(errs, default=0):.3f} mm")
        lines.append(f"  rest interpenetration          {sum(x['rest_contacts'] > 0 for x in s)}/{len(s)} assets")
        lines.append(f"  joint drives arriving          {sum(t['arrived'] for t in tr)}/{len(tr)}"
                     f" = {sum(t['arrived'] for t in tr) / max(len(tr), 1):.0%}")
        lines.append(f"  OPERABLE (every drive arrives) {sum(x['operable'] for x in s)}/{len(s)}"
                     f" = {sum(x['operable'] for x in s) / max(len(s), 1):.0%}")
        lines.append(f"  stable under gravity           {sum(bool(x['gravity_finite']) for x in s)}/{len(s)}")
        by = collections.defaultdict(list)
        for r in ok:
            by[r["harness_sweep"]].append(r["modes"][mode]["summary"]["operable"])
        for k, v in sorted(by.items()):
            lines.append(f"     harness joint_sweep {k:8s} → operable {sum(v)}/{len(v)}")
        per = collections.defaultdict(list)
        for r in ok:
            per[r["slug"]].append(r["modes"][mode]["summary"]["operable"])
        lines.append("  per prompt (operable / runs): " + ", ".join(
            f"{k.replace('art_', '')} {sum(v)}/{len(v)}" for k, v in sorted(per.items())))
    g = [r for r in rows if "gripper" in r]
    if g:
        res = [x for r in g for x in r["gripper"]["results"]]
        scored = [x for x in res if x.get("affordance") != "spinner"]
        lines.append(f"\n[gripper, adjacent] n={len(g)} assets, {len(scored)} scored tasks "
                     f"(+{len(res) - len(scored)} spinner tasks reported, not scored)")
        by = collections.defaultdict(list)
        for x in res:
            by[(x.get("affordance", "?"), x["direction"])].append(x["ok"])
        for (aff, task), v in sorted(by.items()):
            lines.append(f"  {aff:8s} {task:6s} {sum(v):4d}/{len(v):<4d} = {sum(v) / len(v):.0%}")
        why = collections.Counter((f"{x['stage']}: {x['note'].split(' (')[0][:60]}") for x in scored if not x["ok"])
        lines.append("  failures (scored tasks):")
        for k, v in why.most_common(6):
            lines.append(f"      {v:4d}  {k}")
        lines.append(f"  task success (scored)                        {sum(x['ok'] for x in scored)}/{len(scored)}"
                     f" = {sum(x['ok'] for x in scored) / max(len(scored), 1):.0%}")
        inter = [bool(sc) and all(x["ok"] for x in sc)
                 for sc in ([x for x in r["gripper"]["results"] if x.get("affordance") != "spinner"] for r in g)]
        lines.append(f"  INTERACTABLE (every scored task passes)      {sum(inter)}/{len(inter)} = "
                     f"{sum(inter) / max(len(inter), 1):.0%}")
        both = [r["modes"]["adjacent"]["summary"]["operable"] and i for r, i in zip(g, inter, strict=True)]
        lines.append(f"  operable AND interactable                    {sum(both)}/{len(both)}")
        per = collections.defaultdict(list)
        for r, i in zip(g, inter, strict=True):
            per[r["slug"]].append(i)
        lines.append("  per prompt (interactable / runs): " + ", ".join(
            f"{k.replace('art_', '')} {sum(v)}/{len(v)}" for k, v in sorted(per.items())))
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("roots", nargs="*", type=Path, help="bench output roots holding harness runs")
    ap.add_argument("--urdf-list", type=Path, default=None,
                    help="TSV of external assets: slug<TAB>arm<TAB>record<TAB>/abs/model.urdf (e.g. Articraft-10K)")
    ap.add_argument("--modes", default="adjacent", help="comma list of adjacent,all,none")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--gripper", action="store_true", help="also run the gripper open/close suite (adjacent mode)")
    ap.add_argument("--by-arm", action="store_true", help="one report per arm (A/B rig output: arms/<arm>/...)")
    ap.add_argument("--collision", default="pieces", choices=("pieces", "link_hull", "coacd_link"),
                    help="collision model (ablation; default = one hull per primitive)")
    ap.add_argument("--portfolio", action="store_true",
                    help="also run the manipulation portfolio (codeverse3d.sim.portfolio; adjacent mode)")
    ap.add_argument("--spec-dir", type=Path, default=None,
                    help="operation specs per run (bench/op_spec.py): the portfolio opens their first_open joints first")
    ap.add_argument("--physics-dir", type=Path, default=None,
                    help="declared physical properties per run (bench/physics_offline.py); none = density estimates")
    ap.add_argument("--mass-model", default="shell", choices=("shell", "solid"),
                    help="shell (default, evaluator v5) or solid (evaluator v3 and earlier)")
    args = ap.parse_args()
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    for m in modes:
        SelfCollision(m)
    args.out.mkdir(parents=True, exist_ok=True)
    cache = args.out / "coacd_cache"
    jobs: list[tuple[str, str, Path, Path | None]] = [(s_, a_, r_, None) for s_, a_, r_ in discover(args.roots)]
    if args.urdf_list is not None:
        for line in args.urdf_list.read_text().splitlines():
            cols = line.split("\t")
            if len(cols) >= 4 and cols[3].strip():
                u = Path(cols[3].strip())
                jobs.append((cols[0], cols[1], u.parent, u))
    rows: list[dict] = []
    with cf.ProcessPoolExecutor(max_workers=args.workers) as ex, open(args.out / "audit.jsonl", "w") as fh:
        futs = [ex.submit(audit_one, slug, arm, run, modes, args.out, cache, args.gripper, u, args.collision,
                          args.portfolio, args.mass_model, args.physics_dir, args.spec_dir)
                for slug, arm, run, u in jobs]
        for f in cf.as_completed(futs):
            r = f.result()
            rows.append(r)
            fh.write(json.dumps(r) + "\n")
            fh.flush()
    arms = sorted({r.get("arm", "-") for r in rows})
    if args.by_arm and len(arms) > 1:
        text = "\n\n".join(f"===== arm {a}\n" + report([r for r in rows if r.get("arm") == a], modes) for a in arms)
    else:
        text = report(rows, modes)
    (args.out / "report.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
