"""The simready comparison: every system on the battery's prompts, one evaluator.

    python bench/simready_table.py --battery bench/prompts/simready_v1.yaml \\
        --audit <sim_audit out dir> [--audit ...] --results '<results.jsonl glob>' [--results ...] \\
        --system 'harness=control,control' --system 'harness+sim=variant,variant' \\
        --system 'one-shot=^oneshot_gemini,^oneshot:gemini' --pair 'harness,harness+sim' \\
        [--external 'Articraft-10K=<audit dir>'] [--out table.md]

``--system LABEL=AUDIT_ARM_RE,RESULTS_ARM_RE`` picks the audit rows whose ``arm`` matches the first
regex and the CellResult rows (A/B rig, compare_backends) whose ``arm`` matches the second.  Per
prompt: a prompt with no audited URDF is NOT built (and fails everything downstream — it is never
dropped); a cell lost to a provider outage (status ``infra_failed``) leaves the prompt out of that
system and, in a ``--pair``, out of both.  ``--external`` is a set of assets on other prompts
(Articraft-10K): reported per asset, never paired.

Metrics (per prompt, then the mean): built · operable (every joint servo-driven to both limits,
adjacent self-collision) · operable-strict (all-pairs self-collision) · task success (gripper tasks
that pass / scored tasks) · interactable (every scored task passes) · sim-ready (operable AND
interactable) · fixed-judge score · cost per run.
"""

from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from pathlib import Path

for _p in (Path(__file__).resolve().parents[2] / "harness", Path(__file__).resolve().parents[1]):
    sys.path.insert(0, str(_p))

import yaml  # noqa: E402

from bench.stats import mean_ci, sign_test  # noqa: E402


def _audit_rows(dirs: list[Path]) -> list[dict]:
    rows = []
    for d in dirs:
        p = d / "audit.jsonl"
        if p.is_file():
            rows += [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    return rows


def _result_rows(globs: list[str]) -> list[dict]:
    latest: dict[tuple[str, str], dict] = {}
    for g in globs:
        for f in sorted(glob.glob(g)):
            for line in Path(f).read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    latest[(r.get("prompt_id", ""), r.get("arm", ""))] = r     # the last row per cell wins
    return list(latest.values())


def asset_metrics(a: dict | None) -> dict:
    """Simulator metrics of one audited asset (None = never built)."""
    if a is None or "error" in a or "adjacent" not in a.get("modes", {}):
        return {"built": 0.0, "operable": 0.0, "operable_strict": 0.0, "task": 0.0, "interactable": 0.0,
                "simready": 0.0, "n_tasks": 0, "task_any": 0.0, "interactable_any": 0.0, "simready_any": 0.0}
    adj = a["modes"]["adjacent"]["summary"]
    strict = a["modes"].get("all", {}).get("summary", {})
    tasks = [x for x in a.get("gripper", {}).get("results", []) if x.get("affordance") != "spinner"]
    ok = sum(x["ok"] for x in tasks)
    inter = bool(tasks) and ok == len(tasks)
    # the manipulation portfolio (codeverse3d.sim.portfolio): a task counts when SOME method does it;
    # without a portfolio the strict gripper numbers stand in
    pt = [x for x in a.get("portfolio", {}).get("results", []) if x.get("affordance") != "spinner"]
    if pt:
        ok_any = sum(x["ok"] for x in pt)
        inter_any = ok_any == len(pt)
        task_any = ok_any / len(pt)
    else:
        inter_any, task_any = inter, (ok / len(tasks) if tasks else 0.0)
    return {"built": float(adj["compiled"]), "operable": float(adj["operable"]),
            "operable_strict": float(strict.get("operable", False)), "task": ok / len(tasks) if tasks else 0.0,
            "interactable": float(inter), "simready": float(adj["operable"] and inter), "n_tasks": len(tasks),
            "task_any": task_any, "interactable_any": float(inter_any),
            "simready_any": float(adj["operable"] and inter_any)}


METRICS = ("built", "operable", "operable_strict", "task", "interactable", "simready")
#: the portfolio's counterparts (any method does the task)
METRICS_ANY = ("task_any", "interactable_any", "simready_any")


def system_table(prompts: list[str], audits: list[dict], results: list[dict], audit_re: str, res_re: str) -> dict[str, dict]:
    """prompt -> metrics (+ judge, cost) for one system; infra-failed prompts omitted."""
    ar, rr = re.compile(audit_re), re.compile(res_re)
    by_audit = {}
    for a in audits:
        if ar.search(a.get("arm", "")):
            by_audit.setdefault(a["slug"], a)
    by_res = {r["prompt_id"]: r for r in results if rr.search(r.get("arm", ""))}
    out = {}
    for pid in prompts:
        r = by_res.get(pid)
        if r is not None and r.get("status") == "infra_failed":
            continue
        m = asset_metrics(by_audit.get(pid))
        if r is not None:
            m["judge"] = float(r.get("score") or 0.0)
            m["cost"] = float(r.get("gen_cost_usd") or 0.0) + float(r.get("judge_cost_usd") or 0.0)
        out[pid] = m
    return out


def _fmt_ci(xs: list[float], pct: bool) -> str:
    if not xs:
        return "–"
    c = mean_ci(xs)
    f = (lambda v: f"{100 * v:.0f}") if pct else (lambda v: f"{v:.3f}")
    return f"{f(c.mean)}" + (f" ± {f(c.half)}" if c.half is not None else "")


def render(systems: dict[str, dict[str, dict]], pairs: list[tuple[str, str]], external: dict[str, list[dict]]) -> str:
    lines = ["| system | prompts | built % | operable % | operable-strict % | task success % | interactable % | "
             "**sim-ready %** | judge | $/run |", "|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|"]
    for name, rows in systems.items():
        v = list(rows.values())
        cells = [_fmt_ci([m[k] for m in v], True) for k in METRICS]
        judge = _fmt_ci([m["judge"] for m in v if "judge" in m], False)
        cost = f"{sum(m.get('cost', 0) for m in v) / max(len(v), 1):.2f}" if any("cost" in m for m in v) else "–"
        cells[-1] = f"**{cells[-1]}**"
        lines.append(f"| {name} | {len(v)} | " + " | ".join(cells) + f" | {judge} | {cost} |")
    for name, assets in external.items():
        ms = [asset_metrics(a) for a in assets]
        cells = [_fmt_ci([m[k] for m in ms], True) for k in METRICS]
        cells[-1] = f"**{cells[-1]}**"
        lines.append(f"| {name} (per asset) | {len(ms)} | " + " | ".join(cells) + " | – | – |")
    for a, b in pairs:
        A, B = systems[a], systems[b]
        common = sorted(set(A) & set(B))
        lines.append(f"\n**{b} − {a}**, {len(common)} paired prompts:")
        for k in ("simready", "interactable", "operable", "task", "judge"):
            d = [B[p][k] - A[p][k] for p in common if k in A[p] and k in B[p]]
            if not d:
                continue
            c = mean_ci(d)
            up, down, pv = sign_test(d)
            half = f" ± {c.half:.3f}" if c.half is not None else ""
            lines.append(f"- {k}: Δ {c.mean:+.3f}{half} (95 % t) · better/worse {up}/{down} · sign p {pv}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--battery", type=Path, required=True)
    ap.add_argument("--audit", type=Path, action="append", default=[])
    ap.add_argument("--results", action="append", default=[], help="glob of CellResult jsonl files")
    ap.add_argument("--system", action="append", default=[], help="LABEL=AUDIT_ARM_RE,RESULTS_ARM_RE")
    ap.add_argument("--pair", action="append", default=[], help="A,B: paired deltas of B over A")
    ap.add_argument("--external", action="append", default=[], help="LABEL=<audit dir> (per asset, unpaired)")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    prompts = [p["id"] for p in yaml.safe_load(args.battery.read_text())["prompts"]]
    audits, results = _audit_rows(args.audit), _result_rows(args.results)
    systems: dict[str, dict[str, dict]] = {}
    for spec in args.system:
        label, _, res = spec.partition("=")
        audit_re, _, res_re = res.partition(",")
        systems[label] = system_table(prompts, audits, results, audit_re, res_re or audit_re)
    external = {}
    for spec in args.external:
        label, _, d = spec.partition("=")
        external[label] = _audit_rows([Path(d)])
    pairs = [tuple(p.split(",", 1)) for p in args.pair]
    text = render(systems, pairs, external)  # type: ignore[arg-type]
    if args.out:
        args.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
