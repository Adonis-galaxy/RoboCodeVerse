"""Which way does an asset's front face? (2026-10-24)

Every training camera (data.camera_rays) sits in the front hemisphere of -y, and to_partnet.py turns -y toward
ArticuBot's robot.  That holds for our generated assets and for the RoboCasa fixtures, but not for every library:
PartNet's conversion faces -x and Articraft faces any way.  This estimates the front of any asset from its kinematics
alone, so every library can be put in the same canonical frame (front = -y) before any data is made.

Rule: open every movable joint a little (15 % of its stroke, the direction the grasp test opens it) and see where its
moving group's centroid goes.  Drawers slide out of the front, doors and drop-down doors swing out of it; lids move
mostly up and knobs barely move, so only joints whose centroid moves mostly horizontally vote, weighted by how far it
moves times the group's area.  The vote is snapped to the nearest of -y, +y, -x, +x.  "unknown" when nothing votes.

    python asset_front.py <pkg list> --out <jsonl>   -> {"pkg", "front", "votes", "rot_deg"} (rot_deg turns it to -y)
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

CARD = {"-y": np.array([0.0, -1.0]), "+y": np.array([0.0, 1.0]), "-x": np.array([-1.0, 0.0]), "+x": np.array([1.0, 0.0])}
ROT = {"-y": 0, "+x": -90, "+y": 180, "-x": 90}        # degrees about z that take this front to -y


def front(pkg_s: str) -> dict:
    import codeverse3d.sim.gripper as G
    from codeverse3d.spatial.joints_model import link_world_meshes, load_urdf

    try:
        pkg = Path(pkg_s)
        robot = load_urdf(pkg / "robot_sim.urdf", pkg / "meshes")
        rest = {jn: 0.0 for jn, jj in robot.joints.items() if jj.movable}
        base = link_world_meshes(robot, rest)
        vote, votes = np.zeros(2), []
        for jn, j in robot.joints.items():
            if not j.movable or j.mimic is not None:
                continue
            q0, q1 = G._stroke(j, "open")
            q = dict(rest)
            q[jn] = q0 + 0.15 / 0.9 * (q1 - q0)              # 15 % of the full range (q1 is 90 % of it)
            moved = link_world_meshes(robot, q)
            group = [n for n in G.moving_group(robot, j) if base.get(n) is not None and len(base[n].faces)]
            if not group:
                continue
            area = sum(base[n].area for n in group)
            c0 = sum(base[n].center_mass * base[n].area for n in group) / area
            c1 = sum(moved[n].center_mass * moved[n].area for n in group) / area
            d = c1 - c0
            h = np.linalg.norm(d[:2])
            if h < 1e-4 or h < 0.7 * np.linalg.norm(d):
                continue
            vote += d[:2] / h * h * area
            votes.append([jn, j.type, [round(float(x), 3) for x in d]])
        if np.linalg.norm(vote) < 1e-9:
            return {"pkg": pkg_s, "front": "unknown", "votes": votes, "rot_deg": 0}
        f = max(CARD, key=lambda k: float(CARD[k] @ vote))
        return {"pkg": pkg_s, "front": f, "votes": votes, "rot_deg": ROT[f],
                "agreement": round(float(CARD[f] @ vote / np.linalg.norm(vote)), 3)}
    except Exception as e:                                     # noqa: BLE001
        return {"pkg": pkg_s, "front": "error", "error": f"{type(e).__name__}: {e}"[:200], "rot_deg": 0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pkgs", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    pk = [p for p in a.pkgs.read_text().split() if p]
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(front, pk, chunksize=4))
    a.out.write_text("".join(json.dumps(r) + "\n" for r in rows))


if __name__ == "__main__":
    main()
