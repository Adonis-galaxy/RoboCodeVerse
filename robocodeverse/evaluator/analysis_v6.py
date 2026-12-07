"""Analysis of evaluator-v6 round rows (simready_rounds_v6.py): what the harness fixes HONESTLY.

usable(k)    = round k is sim-ready under the portfolio (any realistic method, spec order first)
realistic(k) = round k has no edit the structure judge calls unrealistic (round 0 is the reference)
good(k)      = usable and realistic

* curves per label: share of runs whose best round so far is good / usable;
* delivered: the handed-over round's usable (strict, any), realistic, good;
* tasks failing in round 0 followed through the run: fixed honestly (passes in a realistic round), fixed only by an
  unrealistic edit (a hack), never fixed;
* examples for the animations (simready_gifs_v6.py jobs).

    python simready_analysis_v6.py <rounds jsonl> --out <json>
"""

from __future__ import annotations

import argparse
import collections
import json
import statistics
from pathlib import Path


def realistic(r: dict) -> bool:
    s = r.get("structure") or {}
    return not s.get("unrealistic")


def task_ok(r: dict, joint: str, direction: str) -> bool | None:
    for t in r.get("any", []):
        if t["joint"] == joint and t["direction"] == direction:
            return bool(t["ok"])
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("rounds", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    rows = [json.loads(x) for x in args.rounds.read_text().splitlines() if x.strip()]
    meta = {m["run"]: m for m in json.loads(args.rounds.with_name(args.rounds.stem + "_runs.json").read_text())}
    by_run: dict[str, dict[int, dict]] = collections.defaultdict(dict)
    for r in rows:
        by_run[r["run"]][r["round"]] = r
    groups = collections.defaultdict(list)
    for run in by_run:
        groups[meta[run]["label"]].append(run)
    res: dict = {"curve": {}, "delivered": {}, "tasks": {}, "examples": {"fixed": [], "hack": [], "never": []},
                 "cost": {}}
    for label, runs in sorted(groups.items()):
        K = max(max(by_run[r]) for r in runs) + 1
        curve = {"good": [], "usable": [], "usable_strict": [], "alive": []}
        for k in range(K):
            g = u = us = alive = 0
            for run in runs:
                upto = [by_run[run][j] for j in sorted(by_run[run]) if j <= k]
                g += any(x.get("simready_any") and realistic(x) for x in upto)
                u += any(x.get("simready_any") for x in upto)
                us += any(x.get("simready") for x in upto)
                alive += k in by_run[run]
            n = len(runs)
            curve["good"].append(round(100 * g / n, 1))
            curve["usable"].append(round(100 * u / n, 1))
            curve["usable_strict"].append(round(100 * us / n, 1))
            curve["alive"].append(alive)
        curve["n_runs"] = len(runs)
        res["curve"][label] = curve
        dl = []
        for run in runs:
            d = meta[run].get("delivered")
            if d is not None and d in by_run[run]:
                dl.append(by_run[run][d])
        if dl:
            res["delivered"][label] = {
                "n": len(dl),
                "usable_strict": round(100 * statistics.fmean(x.get("simready", 0) for x in dl), 1),
                "usable_any": round(100 * statistics.fmean(x.get("simready_any", 0) for x in dl), 1),
                "realistic": round(100 * statistics.fmean(realistic(x) for x in dl), 1),
                "good": round(100 * statistics.fmean(bool(x.get("simready_any") and realistic(x)) for x in dl), 1)}
        costs = [meta[r]["cost"] for r in runs if meta[r].get("cost") is not None]
        res["cost"][label] = round(statistics.fmean(costs), 3) if costs else None
        cnt = collections.Counter()
        for run in runs:
            ks = sorted(by_run[run])
            if not ks or ks[0] != 0 or len(ks) < 2:
                continue
            r0 = by_run[run][0]
            for t in r0.get("any", []):
                if t["ok"]:
                    continue
                jn, d = t["joint"], t["direction"]
                honest = next((j for j in ks[1:] if task_ok(by_run[run][j], jn, d) and realistic(by_run[run][j])), None)
                hack = next((j for j in ks[1:] if task_ok(by_run[run][j], jn, d) and not realistic(by_run[run][j])), None)
                ex = {"label": label, "prompt": meta[run]["prompt"], "run": run, "joint": jn, "direction": d,
                      "round_a": 0, "a": r0.get("model_xml"), "a_urdf": r0.get("urdf"), "a_meshes": r0.get("meshes"),
                      "attempts_r0": t["attempts"][:6]}
                if honest is not None:
                    b = by_run[run][honest]
                    pb = next((x for x in b.get("any", []) if x["joint"] == jn and x["direction"] == d), {})
                    cnt["fixed"] += 1
                    res["examples"]["fixed"].append({**ex, "round_b": honest, "b": b.get("model_xml"), "b_urdf": b.get("urdf"),
                                                     "b_meshes": b.get("meshes"), "passed_by": pb.get("passed_by", ""),
                                                     "structure_b": (b.get("structure") or {}).get("texts", [])[:6]})
                elif hack is not None:
                    b = by_run[run][hack]
                    cnt["hack"] += 1
                    res["examples"]["hack"].append({**ex, "round_b": hack, "b": b.get("model_xml"), "b_urdf": b.get("urdf"),
                                                    "b_meshes": b.get("meshes"),
                                                    "unrealistic": (b.get("structure") or {}).get("unrealistic", [])[:4]})
                else:
                    last = by_run[run][ks[-1]]
                    lt = next((x for x in last.get("any", []) if x["joint"] == jn and x["direction"] == d), None)
                    cnt["never"] += 1
                    res["examples"]["never"].append({**ex, "round_b": ks[-1], "b": last.get("model_xml"),
                                                     "b_urdf": last.get("urdf"), "b_meshes": last.get("meshes"),
                                                     "attempts_last": (lt or {}).get("attempts", [])[:6],
                                                     "joint_gone": lt is None})
        res["tasks"][label] = dict(cnt)
    args.out.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    for label, c in res["curve"].items():
        print(f"{label:22s} n={c['n_runs']:3d} good {c['good']} usable {c['usable']}  delivered {res['delivered'].get(label)}"
              f"  tasks {res['tasks'].get(label)}  cost {res['cost'].get(label)}")


if __name__ == "__main__":
    main()
