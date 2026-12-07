"""Final sim-ready analysis: replicates pooled, every number from the FINAL attempt of each cell.

    python bench/simready_final.py --rep 'text1=<results glob>|<audit dir>' --rep 'text2=...' \\
        --pool 'text=text1,text2' [--kinematic 'img1=<kinematic.jsonl>'] --out FINAL.md

Why not simready_table.py on the raw audits: an A/B redo archives the previous attempt next to the
new one (``<slug>.attempt1``) and an audit of the rig directory finds both, so a table keyed on
the prompt alone can pair the OLD attempt's simulator metrics with the NEW attempt's judge score.
Here each (prompt, arm) is the CellResult's latest row and its metrics come from the audit row of
exactly ``<CellResult.workspace>/run``.

Exclusion: a pair is dropped when either arm's final status is ``infra_failed`` (a blocked prompt)
or ``error`` (gemini-cli returned an empty response through its stream retries — the provider, not
the arm).  ``no_code`` (the planner's plan never validated) is the system failing: it counts, as an
asset that was never built.
"""

from __future__ import annotations

import argparse
import glob
import json
import statistics
import sys
from pathlib import Path

for _p in (Path(__file__).resolve().parents[2] / "harness", Path(__file__).resolve().parents[1]):
    sys.path.insert(0, str(_p))

from bench.simready_table import METRICS, METRICS_ANY, asset_metrics  # noqa: E402
from bench.stats import mean_ci, sign_test  # noqa: E402

EXCLUDE = {"infra_failed", "error"}
ARMS = ("control", "variant")


def load_rep(results_glob: str, audit_dir: Path) -> dict[str, dict[str, dict]]:
    """prompt -> arm -> {status, metrics..., judge, cost, workspace}."""
    latest: dict[tuple[str, str], dict] = {}
    for f in sorted(glob.glob(results_glob)):
        for line in Path(f).read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                latest[(r["prompt_id"], r["arm"])] = r
    audits = {}
    p = audit_dir / "audit.jsonl"
    for line in p.read_text().splitlines() if p.is_file() else []:
        if line.strip():
            a = json.loads(line)
            audits[str(Path(a["run"]).resolve())] = a
    out: dict[str, dict[str, dict]] = {}
    for (pid, arm), r in latest.items():
        run = str((Path(r.get("workspace") or "/nonexistent") / "run").resolve())
        m = asset_metrics(audits.get(run))
        m.update(status=r.get("status", ""), judge=float(r.get("score") or 0.0),
                 cost=float(r.get("gen_cost_usd") or 0.0) + float(r.get("judge_cost_usd") or 0.0),
                 workspace=r.get("workspace", ""), audited=run in audits)
        out.setdefault(pid, {})[arm] = m
    return out


def pairs_of(rep: dict[str, dict[str, dict]]) -> tuple[list[tuple[str, dict, dict]], list[str]]:
    pairs, dropped = [], []
    for pid, arms in sorted(rep.items()):
        if not all(a in arms for a in ARMS):
            dropped.append(f"{pid} (an arm missing)")
            continue
        c, v = arms["control"], arms["variant"]
        if c["status"] in EXCLUDE or v["status"] in EXCLUDE:
            dropped.append(f"{pid} (control {c['status']}, variant {v['status']})")
            continue
        pairs.append((pid, c, v))
    return pairs, dropped


def block(title: str, pairs: list[tuple[str, dict, dict]], dropped: list[str], cluster: list[str] | None = None) -> list[str]:
    n = len(pairs)
    lines = [f"\n### {title}: {n} paired prompts" + (f" (dropped {len(dropped)}: {'; '.join(dropped)})" if dropped else ""),
             "", "| | built % | operable % | operable-strict % | task success % | interactable % | **sim-ready %** "
             "| task (any method) % | interactable (any) % | sim-ready (any) % | judge | $/run |",
             "|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|"]
    for k, arm in ((1, "harness"), (2, "harness + physics gate")):
        rows = [p[k] for p in pairs]
        cells = [f"{100 * statistics.fmean([m[x] for m in rows]):.0f}" for x in METRICS]
        cells[-1] = f"**{cells[-1]}**"
        cells += [f"{100 * statistics.fmean([m[x] for m in rows]):.0f}" for x in METRICS_ANY]
        lines.append(f"| {arm} | " + " | ".join(cells) + f" | {statistics.fmean([m['judge'] for m in rows]):.3f} | "
                     f"{statistics.fmean([m['cost'] for m in rows]):.2f} |")
    lines.append("")
    for x in ("simready", "simready_any", "interactable", "interactable_any", "operable", "operable_strict", "task",
              "task_any", "judge"):
        d = [v[x] - c[x] for _, c, v in pairs]
        ci = mean_ci(d)
        up, down, pv = sign_test(d)
        half = f" ± {ci.half:.3f}" if ci.half is not None else ""
        line = f"- **{x}**: Δ {ci.mean:+.3f}{half} (95 % t) · better/worse {up}/{down} · sign p {pv}"
        if cluster is not None:          # prompt-level: average each prompt's deltas over its replicates first
            by: dict[str, list[float]] = {}
            for (_pid, c, v), key in zip(pairs, cluster, strict=True):
                by.setdefault(key, []).append(v[x] - c[x])
            dp = [statistics.fmean(vs) for vs in by.values()]
            u2, d2, p2 = sign_test(dp)
            line += f" · per prompt (reps averaged, n={len(dp)}): better/worse {u2}/{d2}, sign p {p2}"
        lines.append(line)
    return lines


def kinematic_block(title: str, files: list[Path], finals: set[str]) -> list[str]:
    rows = []
    for f in files:
        for line in f.read_text().splitlines() if f.is_file() else []:
            if line.strip():
                r = json.loads(line)
                if "error" in r:
                    continue
                if any(r["pred"].startswith(w + "/") for w in finals):
                    rows.append(r)
    lines = [f"\n### {title} (final attempts only)", "",
             "| arm | assets | joint-count error | type accuracy | axis error (deg) | position error (mm) | AA success per GT joint |",
             "|---|--:|--:|--:|--:|--:|--:|"]
    for arm in ARMS:
        rs = [r for r in rows if r["tag"].startswith(arm + ":")]
        if not rs:
            continue
        def mean(k, rs=rs):
            xs = [r[k] for r in rs if r.get(k) is not None]
            return statistics.fmean(xs) if xs else float("nan")
        label = "harness" if arm == "control" else "harness + physics gate"
        lines.append(f"| {label} | {len(rs)} | {mean('count_err'):.2f} | {mean('type_acc'):.2f} | {mean('axis_deg'):.1f} | "
                     f"{mean('dist_mm'):.0f} | {mean('aa_success'):.2f} |")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rep", action="append", default=[], help="NAME=<results glob>|<audit dir>")
    ap.add_argument("--pool", action="append", default=[], help="NAME=rep1,rep2")
    ap.add_argument("--kinematic", action="append", default=[], help="NAME=<kinematic.jsonl>[,<more>]|rep1,rep2")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    reps = {}
    for spec in args.rep:
        name, _, rest = spec.partition("=")
        g, _, a = rest.partition("|")
        reps[name] = load_rep(g, Path(a))
    lines = ["# Sim-ready: final paired results (latest attempt per cell, provider failures excluded)"]
    for name, rep in reps.items():
        pairs, dropped = pairs_of(rep)
        unaudited = [f"{pid}/{arm}" for pid, arms in rep.items() for arm, m in arms.items()
                     if m["status"] == "scored" and not m["audited"]]
        lines += block(f"{name}", pairs, dropped)
        if unaudited:
            lines.append(f"- note: scored but no audited URDF (counted as not built): {', '.join(unaudited)}")
    for spec in args.pool:
        name, _, members = spec.partition("=")
        allp, alld, keys = [], [], []
        for m in members.split(","):
            p, d = pairs_of(reps[m])
            allp += p
            alld += [f"{m}:{x}" for x in d]
            keys += [pid for pid, _, _ in p]
        lines += block(f"{name} (pooled {members})", allp, alld, cluster=keys)
    for spec in args.kinematic:
        name, _, rest = spec.partition("=")
        files, _, members = rest.partition("|")
        finals = {str(Path(m["workspace"]).resolve()) for r in members.split(",") for arms in reps[r].values()
                  for m in arms.values() if m["workspace"]}
        lines += kinematic_block(name, [Path(f) for f in files.split(",")], finals)
    text = "\n".join(lines)
    if args.out:
        args.out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
