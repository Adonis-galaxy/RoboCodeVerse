"""Front of an asset = the side from which its movable parts are most visible (2026-10-24).

The training camera (data.camera_rays) always sits in the -y hemisphere, so an asset whose doors and drawers face
another way is trained on from the side or the back.  Two cheaper estimates disagreed too often to fix that per asset
(asset_front.py's joint motion vs the grasp labels' approach directions: 72-85 % agreement).  This one asks the
question the camera needs answered: rendered from each of the four horizontal sides (the training camera's elevation
and distance, azimuth fixed at that side), which side shows the most surface of parts that move?  Ties keep -y.

    python asset_front_vis.py <pkg list> --out <jsonl>  -> {"pkg", "front", "rot_deg", "moving_hits": {side: n}}
rot_deg turns the chosen side to -y (counter-clockwise about z).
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

SIDES = {"-y": 0.0, "+x": 90.0, "+y": 180.0, "-x": -90.0}     # camera azimuth from -y, counter-clockwise
ROT = {"-y": 0, "+x": -90, "+y": 180, "-x": 90}              # yaw that takes that side to -y
N = 64


def rays(center, radius, az_deg, el_deg=20.0, dist=2.6, fov_deg=40.0):
    az, el = np.radians(az_deg), np.radians(el_deg)
    d = np.array([np.sin(az) * np.cos(el), -np.cos(az) * np.cos(el), np.sin(el)])   # az 0 = -y, as data.camera_rays
    eye = center + d * radius * dist
    fwd = (center - eye) / np.linalg.norm(center - eye)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    t = np.tan(np.radians(fov_deg) / 2)
    u, v = np.meshgrid(np.linspace(-t, t, N), np.linspace(-t, t, N))
    dirs = fwd[None] + u.reshape(-1, 1) * right[None] + v.reshape(-1, 1) * up[None]
    return np.repeat(eye[None], len(dirs), 0), dirs / np.linalg.norm(dirs, axis=1, keepdims=True)


def front(pkg_s: str) -> dict:
    import trimesh

    import codeverse3d.sim.gripper as G
    from codeverse3d.spatial.joints_model import link_world_meshes, load_urdf

    try:
        pkg = Path(pkg_s)
        robot = load_urdf(pkg / "robot_sim.urdf", pkg / "meshes")
        ms = link_world_meshes(robot, {})
        names = [n for n, m in ms.items() if m is not None and len(m.faces)]
        moving = set()
        for j in robot.joints.values():
            if j.movable and j.mimic is None:
                moving |= set(G.moving_group(robot, j))
        sc = trimesh.util.concatenate([ms[n] for n in names])
        own = np.concatenate([np.full(len(ms[n].faces), names[k] in moving) for k, n in enumerate(names)])
        lo, hi = sc.bounds
        c, r = (lo + hi) / 2, float(np.linalg.norm(hi - lo)) / 2
        hits = {}
        for side, az in SIDES.items():
            o, d = rays(c, r, az)
            _loc, _ray, tri = sc.ray.intersects_location(o, d, multiple_hits=False)
            hits[side] = int(own[tri].sum())
        best = max(SIDES, key=lambda s: (hits[s], s == "-y"))
        return {"pkg": pkg_s, "front": best if hits[best] > 0 else "-y", "rot_deg": ROT[best] if hits[best] > 0 else 0,
                "moving_hits": hits}
    except Exception as e:                                      # noqa: BLE001
        return {"pkg": pkg_s, "front": "-y", "rot_deg": 0, "error": f"{type(e).__name__}: {e}"[:200]}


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
