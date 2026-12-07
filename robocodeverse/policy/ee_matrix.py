"""End-effector compatibility per task (2026-10-17, Ziyao: what we deliver is each asset together with the end-effectors
it is VERIFIED for).  Every task is tried, from the same start state, with each end-effector family independently:
  jaw      parallel gripper: the Franka hand, then the slim and the wide jaw (any of them counts)
  suction  the 40 mm suction cup
  hand     the LEAP Hand (dexhand.py: hook / wrap / pinch)
Same stroke, speed and effort limits for all (the evaluator's gripper test), so the three are comparable.

    python ee_matrix.py run <tasks.jsonl> --out <jsonl> [--workers 16]      tasks: pkg, joint (+ init, group, kind, ...)
    python ee_matrix.py report <jsonl> [--title T] > EE_MATRIX.md
"""

from __future__ import annotations

import os

import os as _os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    _os.environ.setdefault(_v, "1")    # one thread per worker process (2026-10-17 load incident)

import argparse
import collections
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


def one(job: dict) -> dict:
    import codeverse3d.sim.gripper as G
    from codeverse3d.sim import portfolio as PF
    from codeverse3d.spatial.joints_model import load_urdf

    import dexhand as DH

    out = {k: job.get(k) for k in ("pkg", "joint", "group", "model", "kind", "prompt", "label")}
    try:
        pkg = Path(job["pkg"])
        mx = pkg / "model.xml"
        robot = load_urdf(pkg / "robot_sim.urdf", pkg / "meshes")
        jn = job["joint"]
        preset = {}
        for pj in dict.fromkeys([*(job.get("init") or {}), *(job.get("first_open") or [])]):
            j = robot.joints.get(pj)
            if j is None or pj == jn or not j.movable or j.lower is None or j.upper is None:
                continue
            preset.update(G._mimic_pose(robot, pj, float(j.upper if abs(j.upper) >= abs(j.lower) else j.lower)))
        jaw = {"ok": False, "by": "", "note": ""}
        for prof in ("franka", "slim", "wide"):
            if prof == "franka":
                r = G.run_gripper_test(mx, robot, jn, "open", preset=preset or None)
            else:
                with G.gripper_profile(prof):
                    r = G.run_gripper_test(mx, robot, jn, "open", preset=preset or None)
            if r.ok:
                jaw = {"ok": True, "by": prof, "note": "", "force_n": r.peak_force_n}
                break
            jaw["note"] = jaw["note"] or (r.note or "")[:120]
        r = PF.run_suction_test(mx, robot, jn, "open", preset=preset or None)
        suction = {"ok": bool(r.ok), "note": "" if r.ok else (r.note or "")[:120], "force_n": r.peak_force_n}
        h = DH.run_hand_test(mx, robot, jn, preset)
        hand = {"ok": bool(h["ok"]), "prim": h.get("prim", ""), "note": "" if h["ok"] else (h.get("note") or "")[:120],
                "force_n": h.get("peak_force_n")}
        out.update({"preset": preset, "jaw": jaw, "suction": suction, "hand": hand})
    except Exception as e:  # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {e}"[:300]
    return out


def run(tasks: Path, out: Path, workers: int) -> None:
    jobs = [json.loads(x) for x in tasks.read_text().splitlines() if x.strip()]
    done = set()
    if out.is_file():
        done = {(json.loads(x)["pkg"], json.loads(x)["joint"]) for x in out.read_text().splitlines() if x.strip()}
    jobs = [j for j in jobs if (j["pkg"], j["joint"]) not in done]
    print(len(jobs), "tasks", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex, open(out, "a") as fh:
        for r in ex.map(one, jobs, chunksize=1):
            fh.write(json.dumps(r) + "\n")
            fh.flush()


def combo(r: dict) -> str:
    s = [n for n, k in (("夹爪", "jaw"), ("吸盘", "suction"), ("灵巧手", "hand")) if r[k]["ok"]]
    return " + ".join(s) if s else "都不行"


def report(f: Path, title: str) -> None:
    rows = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
    ok = [r for r in rows if "error" not in r]
    n = len(ok)
    md = [f"# 末端执行器兼容表：{title}", "",
          f"{n} 个任务（另有 {len(rows) - n} 个出错）。每个任务从相同的初始状态出发，三类末端执行器各自独立测试；"
          "同样的行程、速度和受力上限。夹爪 = Franka / 窄 / 宽任一成功。", "",
          "| 末端执行器 | 能完成的任务 |", "|---|---|"]
    for name, k in (("平行夹爪", "jaw"), ("吸盘", "suction"), ("LEAP 灵巧手", "hand")):
        c = sum(r[k]["ok"] for r in ok)
        md.append(f"| {name} | {c} ({100 * c / max(n, 1):.0f}%) |")
    any_ = sum(r["jaw"]["ok"] or r["suction"]["ok"] or r["hand"]["ok"] for r in ok)
    md.append(f"| 至少一种 | {any_} ({100 * any_ / max(n, 1):.0f}%) |")
    cc = collections.Counter(combo(r) for r in ok)
    md += ["", "## 每个任务能用哪些末端执行器", "", "| 组合 | 任务数 | 占比 |", "|---|---|---|"]
    for k, v in cc.most_common():
        md.append(f"| {k} | {v} | {100 * v / max(n, 1):.0f}% |")
    groups = sorted({(r.get("group") or r.get("label") or "?", r.get("kind") or "?") for r in ok})
    md += ["", "## 按器件和类型", "", "| 器件 | 类型 | 任务 | 夹爪 | 吸盘 | 灵巧手 | 只有灵巧手能做 |", "|---|---|---|---|---|---|---|"]
    for g, kd in groups:
        rs = [r for r in ok if (r.get("group") or r.get("label") or "?") == g and (r.get("kind") or "?") == kd]
        pc = lambda k: f"{100 * sum(r[k]['ok'] for r in rs) / len(rs):.0f}%"
        only_hand = sum(r["hand"]["ok"] and not r["jaw"]["ok"] and not r["suction"]["ok"] for r in rs)
        md.append(f"| {g} | {kd} | {len(rs)} | {pc('jaw')} | {pc('suction')} | {pc('hand')} | {only_hand} |")
    prims = collections.Counter(r["hand"]["prim"] for r in ok if r["hand"]["ok"])
    md += ["", "灵巧手成功时用的手势：" + ", ".join(f"{k} {v}" for k, v in prims.most_common()),
           "灵巧手失败原因：" + ", ".join(f"{k} {v}" for k, v in collections.Counter(
               r["hand"]["note"].split("(")[0].strip() for r in ok if not r["hand"]["ok"]).most_common(5))]
    print("\n".join(md))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("run")
    a.add_argument("tasks", type=Path)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--workers", type=int, default=16)
    b = sub.add_parser("report")
    b.add_argument("file", type=Path)
    b.add_argument("--title", default="")
    args = ap.parse_args()
    if args.cmd == "run":
        run(args.tasks, args.out, args.workers)
    else:
        report(args.file, args.title)


if __name__ == "__main__":
    sys.exit(main())
