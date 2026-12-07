"""Evaluator v6, every round of every harness run: usable (strict gripper / any realistic method, the independent
operation spec's order first) AND realistic (the round's geometry against round 0, judged per planned part).

Per run (one job, rounds in order — round 0 is the structural reference):
* export the round's package with the run's declared physics (physics.json) when there is one;
* run_checks, the strict gripper suite and the portfolio with ``first_open`` from bench/op_spec.py's spec;
* codeverse3d.sim.structure: diff against round 0, grouped per planned part, judged (Pro, Flash on failure).

    PYTHONPATH=harness python robocodeverse/evaluator/rounds_v6.py --out <jsonl> --spec-dir <dir> [--workers 16] SPEC...
    SPEC = LABEL|<results.jsonl glob>|<arm regex>|<workspace base>
"""

from __future__ import annotations

import os

import argparse
import glob
import hashlib
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
EXCLUDE = {"infra_failed", "error"}
# structure judges, tried in order (the paper's: Pro, Flash on failure); RCV_STRUCTURE_JUDGES=<id>,<id> overrides
JUDGES = tuple(m.strip() for m in os.environ.get("RCV_STRUCTURE_JUDGES", "").split(",") if m.strip()) or (
    "gemini:gemini-3.1-pro-preview", "gemini:gemini-3.7-flash")


def key(run: str) -> str:
    return hashlib.sha1(str(Path(run).resolve()).encode()).hexdigest()[:16]


def first_open(spec_dir: Path, run: str, robot) -> dict[str, list[str]]:
    f = spec_dir / (key(run) + ".json")
    if not f.is_file():
        return {}
    d = json.loads(f.read_text()).get("joints", {})
    return {j: [x for x in v.get("first_open", []) if x in robot.joints] for j, v in d.items() if j in robot.joints}


def judge(plan, prompt, changes, cache: Path):
    from codeverse3d.sim import structure as ST

    if cache.is_file():
        return json.loads(cache.read_text())
    last = ""
    for m in JUDGES:
        v, err = ST.judge(plan, prompt, changes, m)
        if v is not None:
            out = {"model": m, "verdicts": [x.model_dump() for x in v.verdicts], "summary": v.summary}
            cache.write_text(json.dumps(out))
            return out
        last = err
    return {"error": last[:300]}


def score_run(job: tuple[str, str, str, list[int], str, str]) -> list[dict]:
    from bench.simready_table import asset_metrics
    from codeverse3d.sim import structure as ST
    from codeverse3d.sim.checks import run_checks
    from codeverse3d.sim.gripper import run_gripper_suite
    from codeverse3d.sim.mjcf import SelfCollision
    from codeverse3d.sim.package import export_sim_package, load_plan
    from codeverse3d.sim.physics import load_physics
    from codeverse3d.sim.portfolio import run_interaction_suite
    from codeverse3d.spatial.joints_model import load_urdf

    label, pid, run_s, ks, spec_dir, out_dir = job
    run, spec_dir, out_dir = Path(run_s), Path(spec_dir), Path(out_dir)
    plan, physics = load_plan(run), load_physics(run)
    prompt = f"{plan.object_name}: {plan.summary}" if plan else pid
    ref = None
    rows = []
    for k in ks:
        a = run / "artifacts" / f"r{k:02d}"
        row: dict = {"label": label, "prompt": pid, "run": run_s, "round": k}
        rec = run / "rounds" / f"r{k:02d}.json"
        if rec.is_file():
            j = json.loads(rec.read_text()).get("judgment") or {}
            row["judge"] = j.get("score")
        gates = {}
        for g in ("sim_check", "sim_gripper", "sim_structure"):
            f = run / "artifacts/gates" / f"r{k:02d}" / f"{g}.json"
            if f.is_file():
                gates[g] = json.loads(f.read_text()).get("passed")
        row["gates"] = gates
        if not (a / "robot.urdf").is_file():
            rows.append({**row, "built": 0, "simready": 0, "simready_any": 0, "task": 0, "task_any": 0, "fails": [],
                         "note": "no build this round"})
            continue
        try:
            robot = load_urdf(a / "robot.urdf", a / "meshes")
            pkg_dir = out_dir / "pkgs" / f"{label}_{pid}_{key(run_s)}_r{k:02d}"
            pkg = export_sim_package(a / "robot.urdf", pkg_dir, meshes_dir=a / "meshes", plan=plan,
                                     self_collision=SelfCollision("adjacent"), cache_dir=out_dir / "cache", physics=physics)
            chk = run_checks(pkg.model_xml, robot)
            g = run_gripper_suite(pkg.model_xml, robot)
            p = run_interaction_suite(pkg.model_xml, robot, first_open=first_open(spec_dir, run_s, robot))
            m = asset_metrics({"modes": {"adjacent": {"summary": chk.summary(), "report": chk.model_dump()}},
                               "gripper": g.model_dump(), "portfolio": p.model_dump()})
            row.update({x: m[x] for x in ("built", "operable", "simready", "simready_any", "task", "task_any")})
            row["fails"] = [{"joint": t.joint, "direction": t.direction, "note": t.note[:120]}
                            for t in g.results if not t.ok and t.affordance != "spinner"]
            row["any"] = [{"joint": t.joint, "direction": t.direction, "ok": t.ok, "passed_by": t.passed_by,
                           "attempts": [(x.method, x.ok, x.note[:90]) for x in t.attempts]}
                          for t in p.results if t.affordance != "spinner"]
            row["model_xml"] = pkg.model_xml
            row["urdf"], row["meshes"] = str(a / "robot.urdf"), str(a / "meshes")
            cur = ST.structure(pkg_dir, robot)
            if ref is None:
                ref = cur
                row["structure"] = {"reference": True, "changes": 0, "unrealistic": []}
            else:
                ch = ST.group(ST.diff(ref, cur, plan))
                if not ch:
                    row["structure"] = {"changes": 0, "unrealistic": []}
                else:
                    v = judge(plan, prompt, ch, pkg_dir / "structure_judge.json")
                    bad = [ch[x["change"]].text + " — " + x["why"] for x in v.get("verdicts", [])
                           if not x["realistic"] and 0 <= x["change"] < len(ch)]
                    row["structure"] = {"changes": len(ch), "unrealistic": bad, "summary": v.get("summary", ""),
                                        "error": v.get("error", ""), "texts": [c.text for c in ch][:20]}
        except Exception as e:  # noqa: BLE001
            row.update({"built": 0, "simready": 0, "simready_any": 0, "task": 0, "task_any": 0, "fails": [],
                        "error": f"{type(e).__name__}: {e}"[:300]})
        rows.append(row)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("specs", nargs="+")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--spec-dir", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    sys.path.insert(0, str(REPO / "eval"))
    jobs, meta = [], []
    for spec in args.specs:
        label, rglob, armre, base = spec.split("|")
        latest = {}
        for f in sorted(glob.glob(rglob)):
            for line in Path(f).read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    if re.search(armre, r.get("arm", "")):
                        latest[(f.split("/bench/out/")[-1].split("/")[0].rsplit("_p", 1)[0], r["prompt_id"])] = r
        for (_rig, pid), r in sorted(latest.items()):
            if r.get("status") in EXCLUDE:
                continue
            ws = Path(r["workspace"]) if Path(r["workspace"]).is_absolute() else Path(base) / r["workspace"]
            run = (ws / "run").resolve()
            ks = sorted(int(x.stem[1:]) for x in run.glob("rounds/r*.json"))
            sel = json.loads((run / "selection.json").read_text()) if (run / "selection.json").is_file() else {}
            meta.append({"label": label, "prompt": pid, "run": str(run), "status": r.get("status"), "rounds": ks,
                         "delivered": sel.get("round"), "cost": float(r.get("gen_cost_usd") or 0),
                         "minutes": r.get("minutes")})
            if ks:
                jobs.append((label, pid, str(run), ks, str(args.spec_dir), str(args.out.parent)))
    print(f"{len(meta)} runs, {sum(len(j[3]) for j in jobs)} rounds", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as ex, open(args.out, "w") as fh:
        for rows in ex.map(score_run, jobs):
            for row in rows:
                fh.write(json.dumps(row) + "\n")
            fh.flush()
    args.out.with_name(args.out.stem + "_runs.json").write_text(json.dumps(meta, indent=1))
    print("done", flush=True)


if __name__ == "__main__":
    main()
