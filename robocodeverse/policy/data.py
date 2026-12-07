"""Training samples for an articulation-flow policy (FlowBot3D-style) from sim packages.

Per asset and per openable joint (revolute / prismatic with a real stroke; buttons and spinners skipped):
random joint states along the opening stroke, a random camera in the front hemisphere, a ray-cast partial point
cloud of the posed visual meshes, and per point the unit-normalised direction it moves when the joint OPENS
(axis x r for hinges, the axis for slides; normalised by the part's largest speed; 0 for points not on the
moving part).

    python data.py <list of sim package dirs> --out <dir> [--per-joint 24] [--points 2048] [--workers 16]
writes <out>/<asset id>.npz  (points [S,N,3] object frame, flow [S,N,3], joint index per sample, meta json)
"""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import os

import numpy as np

N_POINTS = 2048
IMG = 128             # rays per side of the virtual camera


def asset_id(pkg: Path) -> str:
    return hashlib.sha1(str(pkg.resolve()).encode()).hexdigest()[:16]


def _cam_range(env: str, x: float, lo0: float, hi0: float) -> float:
    """2026-11-07 (real-robot camera): JAW_CAM_EL / JAW_CAM_DIST = "lo,hi" map the draw linearly from the training range
    onto [lo, hi] without another rng draw (unset = the training camera, every earlier number)."""
    v = os.environ.get(env)
    if not v:
        return x
    lo, hi = (float(t) for t in v.split(","))
    return lo + (x - lo0) / (hi0 - lo0) * (hi - lo)


def camera_rays(center: np.ndarray, radius: float, rng: np.random.Generator, fov_deg: float = 40.0):
    """A pinhole camera on a sphere around the object, front hemisphere (-y), slightly above."""
    az = rng.uniform(-70, 70) * np.pi / 180          # around z, 0 = straight in front (-y)
    el = _cam_range("JAW_CAM_EL", rng.uniform(5, 40), 5, 40) * np.pi / 180
    d = np.array([np.sin(az) * np.cos(el), -np.cos(az) * np.cos(el), np.sin(el)])
    eye = center + d * radius * _cam_range("JAW_CAM_DIST", rng.uniform(2.2, 3.0), 2.2, 3.0)
    fwd = (center - eye) / np.linalg.norm(center - eye)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    t = np.tan(np.radians(fov_deg) / 2)
    u, v = np.meshgrid(np.linspace(-t, t, IMG), np.linspace(-t, t, IMG))
    dirs = fwd[None] + u.reshape(-1, 1) * right[None] + v.reshape(-1, 1) * up[None]
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    return np.repeat(eye[None], len(dirs), axis=0), dirs


def sample_asset(job: tuple[str, str, int, int, int]) -> str:
    import trimesh

    import codeverse3d.sim.gripper as G
    from codeverse3d.spatial.joints_model import fk, link_world_meshes, load_urdf

    pkg_s, out_s, per_joint, n_points, seed = job
    pkg, out = Path(pkg_s), Path(out_s)
    f = out / f"{asset_id(pkg)}.npz"
    if f.is_file():
        return "cached"
    try:
        robot = load_urdf(pkg / "robot_sim.urdf", pkg / "meshes")
    except Exception as e:  # noqa: BLE001
        return f"load: {e}"[:120]
    rng = np.random.default_rng(seed)
    joints = []
    for jn, j in robot.joints.items():
        if j.type not in ("revolute", "prismatic") or j.mimic is not None:
            continue
        try:
            kind = G.affordance(robot, pkg, j)
        except Exception:  # noqa: BLE001
            kind = "grasp"
        if kind in ("button", "spinner", "knob"):
            continue
        q_from, q_to = G._stroke(j, "open")
        if abs(q_to - q_from) < (0.05 if j.type == "revolute" else 0.02):
            continue
        joints.append((jn, j, q_from, q_to))
    if not joints:
        return "no openable joint"
    P, F, J = [], [], []
    for ji, (jn, j, q_from, q_to) in enumerate(joints):
        group = set(G.moving_group(robot, j))
        for _ in range(per_joint):
            q = {jn: q_from + (q_to - q_from) * rng.uniform(0.0, 0.85)}
            meshes = link_world_meshes(robot, q)
            names = [n for n, m in meshes.items() if m is not None and len(m.faces)]
            if not names:
                break
            scene = trimesh.util.concatenate([meshes[n] for n in names])
            owner = np.concatenate([np.full(len(meshes[n].faces), k) for k, n in enumerate(names)])
            lo, hi = scene.bounds
            center, radius = (lo + hi) / 2, float(np.linalg.norm(hi - lo)) / 2
            origins, dirs = camera_rays(center, radius, rng)
            locs, ray_idx, tri = scene.ray.intersects_location(origins, dirs, multiple_hits=False)
            if len(locs) < 256:
                continue
            pick = rng.choice(len(locs), n_points, replace=len(locs) < n_points)
            pts, tri = locs[pick], tri[pick]
            moving = np.array([names[owner[t]] in group for t in tri])
            T = fk(robot, q)
            axis, pivot = G._world_axis(j, T)
            sgn = 1.0 if q_to >= q_from else -1.0
            v = np.zeros_like(pts)
            if j.type == "prismatic":
                v[moving] = sgn * axis
            else:
                v[moving] = sgn * np.cross(axis, pts[moving] - pivot)
            m = np.linalg.norm(v, axis=1).max()
            if m < 1e-9:
                continue
            P.append(pts.astype(np.float32))
            F.append((v / m).astype(np.float32))
            J.append(ji)
    if not P:
        return "no samples"
    meta = {"pkg": str(pkg), "joints": [{"name": jn, "type": j.type, "q_from": qf, "q_to": qt} for jn, j, qf, qt in joints]}
    np.savez_compressed(f, points=np.stack(P), flow=np.stack(F), joint=np.array(J), meta=json.dumps(meta))
    return "ok"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pkgs", type=Path, help="text file: one sim package dir per line")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-joint", type=int, default=24)
    ap.add_argument("--points", type=int, default=N_POINTS)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    pkgs = [p for p in args.pkgs.read_text().split() if p]
    jobs = [(p, str(args.out), args.per_joint, args.points, int(asset_id(Path(p))[:8], 16)) for p in pkgs]
    import collections

    cnt = collections.Counter()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for r in ex.map(sample_asset, jobs, chunksize=1):
            cnt[r.split(":")[0]] += 1
    print(dict(cnt))


if __name__ == "__main__":
    main()
