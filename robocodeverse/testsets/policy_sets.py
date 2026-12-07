
import os
"""Policy main experiment (2026-10-17, goal: policy success vs generation cost; docs/simready/next/policy2/PLAN.md).
Builds the training sets and the held-out RoboCasa test split under policy/main2/.

  test       RoboCasa v2 fixtures split in half per fixture group (by model, seed 0): the TEST half's door/slider
             tasks (v2 oracle_tasks.jsonl, with their presets) are every arm's test; the other half is "native".
  arms       ours_N        final delivered rounds of the scale-up (3.7 + 3.8, text + image), nested N = 50..800
             round0_300    round 0 of the SAME prompts as ours_300 (the generator without the sim loop)
             partnet_300 / articraft_300   the reference libraries
             native        RoboCasa's own train half (Artisan's "native" arm)
             native_ours   native + ours_300 (Artisan's augmentation arm)
  cost       list-price generation $ per arm: the cells that produced the assets, plus the failed cells of the same
             batteries spread over the usable assets (telemetry gen_cost_usd from results.jsonl)

    python3 scripts/simready_policy_sets.py  -> policy/main2/{<arm>.txt, test_tasks.jsonl, sets.json}
"""
import collections
import json
import random
from pathlib import Path

L = Path(os.environ.get("RCV_WORK", "work"))
N = L / "docs/simready/next"
W = L / "policy/main2"
OUT = L / "worktrees/sim_ab6/eval/bench/out"
OURS = ("scale2_text", "scale2_text38", "scale2_img", "scale2_img38")
SIZES = (50, 100, 200, 300, 400, 800)


def main() -> None:
    W.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(x) for x in (N / "coverage/assets.jsonl").read_text().splitlines() if x.strip()]
    by = collections.defaultdict(list)
    for r in rows:
        if r.get("pkg"):
            by[r["group"]].append(r)
    rng = random.Random(0)
    ours = [r for g in OURS for r in by[g]]
    rng.shuffle(ours)
    arms = {f"ours_{n}": [r["pkg"] for r in ours[:n]] for n in SIZES if n <= len(ours)}
    r0 = {(g, r["prompt"]): r["pkg"] for g in OURS for r in by[g + "_round0"]}
    arms["round0_300"] = [r0[(r["group"], r["prompt"])] for r in ours[:300] if (r["group"], r["prompt"]) in r0]
    pn = [r["pkg"] for r in by["partnet"]]
    ac = [r["pkg"] for r in by["articraft2"] + by["articraft"]]
    rng.shuffle(pn)
    rng.shuffle(ac)
    arms["partnet_300"], arms["articraft_300"] = pn[:300], ac[:300]
    # RoboCasa split by model, per group
    v2 = N / "policy2/v2"
    tasks = [json.loads(x) for x in (v2 / "oracle_tasks.jsonl").read_text().splitlines()]
    pkgs_by_group = collections.defaultdict(set)
    audit = Path(os.environ.get("RCV_DATA", "data") + "/robocasa_audit2/audit.jsonl")
    for ln in audit.read_text().splitlines():
        a = json.loads(ln)
        ad = (a.get("modes") or {}).get("adjacent") or {}
        if (ad.get("summary") or {}).get("compiled"):
            pkgs_by_group[a["slug"].removeprefix("rc_")].add(str(Path(ad["report"]["model_xml"]).parent))
    test_pkgs, native = set(), []
    for g, ps in sorted(pkgs_by_group.items()):
        ps = sorted(ps)
        random.Random(f"split-{g}").shuffle(ps)
        half = len(ps) // 2
        test_pkgs |= set(ps[:half])
        native += ps[half:]
    arms["native"] = native
    arms["native_ours"] = native + arms["ours_300"]
    test = [t for t in tasks if t["pkg"] in test_pkgs]
    (W / "test_tasks.jsonl").write_text("".join(json.dumps(t) + "\n" for t in test))
    # oracle outcome on the test tasks (the executor's ceiling on exactly this test)
    orc = {(r["pkg"], r["joint"]): r["ok"] for r in map(json.loads, (v2 / "oracle.jsonl").read_text().splitlines())}
    for name, ps in arms.items():
        (W / f"{name}.txt").write_text("\n".join(ps) + "\n")
    # generation cost per arm (list price), ours and round 0 only
    cost = {}
    for g, out in (("scale2_text", "scale2_text"), ("scale2_text38", "scale2_text38"), ("scale2_img", "scale2_img"), ("scale2_img38", "scale2_img38")):
        res = [json.loads(x) for x in (OUT / out / "results.jsonl").read_text().splitlines() if x.strip()]
        tot = sum(float(r.get("gen_cost_usd") or 0) for r in res)
        cost[g] = {"total_usd": round(tot, 2), "cells": len(res), "usable_assets": len(by[g]),
                   "usd_per_usable_asset": round(tot / max(len(by[g]), 1), 3)}
    per_asset = {g: cost[g]["usd_per_usable_asset"] for g in cost}
    grp_of = {r["pkg"]: r["group"] for r in ours}
    arm_cost = {name: round(sum(per_asset.get(grp_of.get(p, ""), 0.0) for p in ps), 2)
                for name, ps in arms.items() if name.startswith("ours_")}
    info = {"arms": {k: len(v) for k, v in arms.items()}, "test_tasks": len(test),
            "test_oracle_ok": sum(orc.get((t["pkg"], t["joint"]), False) for t in test),
            "test_fixtures": len(test_pkgs), "native_fixtures": len(native), "cost_by_battery": cost,
            "arm_generation_usd": arm_cost}
    (W / "sets.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
