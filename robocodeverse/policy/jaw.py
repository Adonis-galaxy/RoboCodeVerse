"""Parallel-jaw policy: articulation FLOW + GRASPABILITY from a partial point cloud, its data, training and a
closed-loop parallel-jaw executor in MuJoCo.  Graspability labels are physics-grounded (grasp_labels.py: the
planner's grasps each executed alone; a point within LABEL_R of a grasp that OPENED the part is positive), so an
asset whose grip feature a parallel jaw cannot use teaches no positives.

    python jaw.py data  <pkg list> --labels <grasp label dir> --out <npz dir>
    python jaw.py train <npz list> --out <ckpt>  [--seed 0]
    python jaw.py roll  <task jsonl> --ckpt <ckpt> | --oracle  --out <jsonl>
Executor: top-graspability point (on a part the flow says moves), approach along its normal, close the Franka-hand
pads across the thinnest local direction, then pull compliantly (capped spring-damper on the free hand, fingers
squeezing) along the predicted flow at the grasp; re-observe every step, re-grasp <= 2 after a slip.  Success: the
joint opened >= 50 % of its stroke.  Oracle: the planner's grasps + kinematic flow (the executor's upper bound).
"""

from __future__ import annotations

# one thread per worker process (2026-10-17: 24 workers x ~190 BLAS/OpenMP threads drove our server load to
# 1,300 on 128 cores); must be set before numpy / torch are imported
import os as _os
import sys as _sys

if len(_sys.argv) > 1 and _sys.argv[1] in ("data", "roll"):
    for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        _os.environ.setdefault(_v, "1")
# 2026-11-29 (release step 50): no madvise(MADV_HUGEPAGE) on numpy's large arrays (read at numpy import).  On our server NUMA node 0
# every huge-page fault took ~1 s of kernel time (40 npz files: 41.6 s system time with it, 0.1 s without; node 1 0.2 s), which made
# the 10k loader crawl and added to our server memory pressure.  The numbers are unchanged.
_os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")

import argparse
import collections
import json
import os
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from data import asset_id, camera_rays
from rollout import frame_from_approach, observe, oracle_flow

# 2026-10-17 tuning knobs (defaults = the runs before): label radius (data step; use a separate --out dir per value)
# and the cap on the positive weight of the grasp loss (positives are ~0.15 % of points; the old cap 50 under-weights them)
LABEL_R = float(os.environ.get("JAW_LABEL_R", "0.02"))
POS_W_MAX = float(os.environ.get("JAW_POS_W_MAX", "50"))
ONESHOT_W = float(os.environ.get("JAW_ONESHOT_W", "0.0"))   # --one-shot: weight kept on the first predicted direction
CLICK_SIGMA_M = float(os.environ.get("JAW_CLICK_SIGMA", "0.05"))   # --target-channel: heat-map width around the click
N_POINTS = 2048
STEPS, STEP_M, STEP_S, REGRASPS = 50, 0.02, 0.25, 2
# 2026-11-08 (default off, every earlier number unchanged): JAW_PLAN_K = grasp candidates per observation (default 6);
# JAW_REOBS=1: a round in which every candidate failed uses one of the 1 + REGRASPS observations instead of ending the trial.
PLAN_K = int(os.environ.get("JAW_PLAN_K") or 6)
REOBS = int(os.environ.get("JAW_REOBS") or 0)
KP, KD, ARM_MAX_N = 2000.0, 60.0, 100.0
SUCCESS_FRAC = 0.5


# ------------------------------------------------------------------------------------------------ data
_FRONTS = None
_PINNED = False


def _pin_tbb(k: int = 2) -> None:
    """2026-10-24: trimesh's ray engine (embree4) sizes its TBB pool by the CPUs the process may use: 128 threads in
    every worker, ~4,600 threads for two data steps, load 1,600 on our server.  Restrict each worker to k CPUs (chosen
    by pid) before embree loads; it then starts k threads.  Speed only: the ray hits do not change."""
    global _PINNED
    if _PINNED or not hasattr(os, "sched_setaffinity"):
        return
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) > k:
        start = (os.getpid() * k) % len(cpus)
        os.sched_setaffinity(0, {cpus[(start + i) % len(cpus)] for i in range(k)})
    _PINNED = True


def _front_rotation(pkg_s: str):
    """4x4 rotation about z from JAW_FRONT_FILE for this package, or None (no file, or 0 degrees)."""
    global _FRONTS
    f = os.environ.get("JAW_FRONT_FILE")
    if not f:
        return None
    if _FRONTS is None:
        _FRONTS = {r["pkg"]: float(r["rot_deg"]) for r in map(json.loads, open(f))}
    deg = _FRONTS.get(pkg_s, 0.0)
    if not deg:
        return None
    c, s_ = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    R = np.eye(4)
    R[:2, :2] = [[c, -s_], [s_, c]]
    return R


def sample_asset(job) -> str:
    import trimesh

    import codeverse3d.sim.gripper as G
    from codeverse3d.spatial.joints_model import fk, link_world_meshes, load_urdf

    _pin_tbb()
    pkg_s, labels_s, out_s, per_joint, *rest = job
    real_obs = bool(rest and rest[0])           # 2026-10-22: realobs.py depth noise / holes (no calibration error)
    pkg, out = Path(pkg_s), Path(out_s)
    f = out / f"{asset_id(pkg)}.npz"
    if f.is_file():
        return "cached"
    lab_f = Path(labels_s) / f"{asset_id(pkg)}.json"
    if not lab_f.is_file():
        return "no labels"
    labels = {t["joint"]: [np.asarray(c["point"]) for c in t["candidates"] if c["ok"]]
              for t in json.loads(lab_f.read_text())["tasks"]}
    # 2026-10-22: JAW_EXCLUDE_JOINTS = a jsonl of {pkg, joint} left out of the data (the joints that open with nobody
    # touching them: their "opening" grasps are not evidence of a grasp)
    ex_f = os.environ.get("JAW_EXCLUDE_JOINTS")
    if ex_f:
        ex = {(r["pkg"], r["joint"]) for r in map(json.loads, open(ex_f))}
        labels = {jn: v for jn, v in labels.items() if (pkg_s, jn) not in ex}
        if not labels:
            return "all joints excluded"
    robot = load_urdf(pkg / "robot_sim.urdf", pkg / "meshes")
    rng = np.random.default_rng(int(asset_id(pkg)[:8], 16))
    # 2026-10-24: JAW_FRONT_FILE = a jsonl of {pkg, rot_deg} (asset_front_vis.py).  The training camera always sits in
    # the -y hemisphere; this turns every asset about z so the side showing most of its movable parts faces it (PartNet
    # and many Articraft assets faced the camera sideways or backwards).  Meshes, labels and joint axes turn together.
    Rz = _front_rotation(pkg_s)
    # 2026-10-26: JAW_PREOPEN_FILE (asset_preopen.py): parts that hide a target joint are opened in that joint's samples
    pre_all = {}
    if os.environ.get("JAW_PREOPEN_FILE"):
        pre_all = {r["joint"]: r["preopen"] for r in map(json.loads, open(os.environ["JAW_PREOPEN_FILE"]))
                   if r["pkg"] == pkg_s and r.get("preopen")}
    if Rz is not None:
        labels = {jn: [Rz[:3, :3] @ p for p in pos] for jn, pos in labels.items()}
    P, F, Gs = [], [], []
    for jn, pos in labels.items():
        j = robot.joints[jn]
        q_from, q_to = G._stroke(j, "open")
        group = set(G.moving_group(robot, j))
        sgn = 1.0 if q_to >= q_from else -1.0
        for k in range(per_joint):
            rest = k % 2 == 0
            q = {**pre_all.get(jn, {}), jn: q_from if rest else q_from + (q_to - q_from) * rng.uniform(0.0, 0.85)}
            meshes = link_world_meshes(robot, q)
            if Rz is not None:
                meshes = {n: (m.apply_transform(Rz) if m is not None else None) for n, m in meshes.items()}
            names = [n for n, m in meshes.items() if m is not None and len(m.faces)]
            scene = trimesh.util.concatenate([meshes[n] for n in names])
            owner = np.concatenate([np.full(len(meshes[n].faces), i) for i, n in enumerate(names)])
            lo, hi = scene.bounds
            o, d = camera_rays((lo + hi) / 2, float(np.linalg.norm(hi - lo)) / 2, rng)
            locs, _ray, tri = scene.ray.intersects_location(o, d, multiple_hits=False)
            _sp = os.environ.get("JAW_STEREO_PX")                       # 11-07: D435 matching window, px at 512 ("k" or
            if _sp:                                                      # "lo,hi" drawn per sample); unset = off
                import data as _D
                import realobs as _RO
                _lo, _hi = (float(t) for t in (_sp.split(",") if "," in _sp else (_sp, _sp)))
                _k = (rng.uniform(_lo, _hi) if _hi > _lo else _lo) * _D.IMG / 512
                locs, _kp = _RO.stereo_smooth(locs, _ray, d, o[0], _D.IMG, _k)
                locs, _ray, tri = locs[_kp], _ray[_kp], tri[_kp]
            if len(locs) < 256:
                continue
            if real_obs:
                import realobs

                pts, own, _n, _pk = realobs.corrupt(locs, d[_ray], o[0], scene.face_normals[tri], owner[tri], rng,
                                                    N_POINTS, realobs.episode(rng, **{"calib_deg": 0.0, "calib_m": 0.0,   # 11-07: JAW_REALOBS_TRAIN overrides
                                                    **json.loads(os.environ.get("JAW_REALOBS_TRAIN") or "{}")}))
                mov = np.array([names[t] in group for t in own])
            else:
                pick = rng.choice(len(locs), N_POINTS, replace=len(locs) < N_POINTS)
                pts = locs[pick]
                mov = np.array([names[owner[t]] in group for t in tri[pick]])
            axis, pivot = G._world_axis(j, fk(robot, q))
            if Rz is not None:
                axis, pivot = Rz[:3, :3] @ axis, Rz[:3, :3] @ pivot
            v = np.zeros_like(pts)
            v[mov] = sgn * axis if j.type == "prismatic" else sgn * np.cross(axis, pts[mov] - pivot)
            m = np.linalg.norm(v, axis=1).max()
            if m < 1e-9:
                continue
            g = np.full(len(pts), -1.0, dtype=np.float32)        # unknown away from rest
            if rest:
                g[:] = 0.0
                for p in pos:
                    g[np.linalg.norm(pts - p, axis=1) < LABEL_R] = 1.0
            P.append(pts.astype(np.float32))
            F.append((v / m).astype(np.float32))
            Gs.append(g)
    if not P:
        return "no samples"
    np.savez_compressed(f, points=np.stack(P), flow=np.stack(F), grasp=np.stack(Gs))
    return "ok"


# ------------------------------------------------------------------------------------------------ model
def _target_net():
    """2026-10-22: ArtFlowNet with a 4th input channel that says which part the task means: a heat map
    exp(-d^2 / 2 sigma^2) around ONE clicked point on the target part (an operator's click on the real robot; in
    simulation a random visible point of the part).  The k-NN graph of the first EdgeConv still uses xyz only."""
    import torch
    import torch.nn as nn

    from flownet import ArtFlowNet, edge_features, knn

    class TargetFlowNet(ArtFlowNet):
        def __init__(self):
            super().__init__()
            self.e1 = nn.Sequential(nn.Conv2d(8, 64, 1, bias=False), nn.BatchNorm2d(64), nn.LeakyReLU(0.2))

        def forward(self, pts):                     # [B, N, 4] -> [B, N, out]
            x = pts.transpose(1, 2)
            B, C, N = x.shape
            idx = (knn(x[:, :3], self.k) + torch.arange(B, device=x.device).view(-1, 1, 1) * N).view(-1)
            xt = x.transpose(2, 1).contiguous()
            nb = xt.view(B * N, -1)[idx].view(B, N, self.k, C)
            ce = xt.view(B, N, 1, C).expand(-1, -1, self.k, -1)
            x1 = self.e1(torch.cat([nb - ce, ce], dim=3).permute(0, 3, 1, 2).contiguous()).max(dim=-1)[0]
            x2 = self.e2(edge_features(x1, self.k)).max(dim=-1)[0]
            x3 = self.e3(edge_features(x2, self.k)).max(dim=-1)[0]
            loc = torch.cat([x1, x2, x3], dim=1)
            g = self.glob(loc).max(dim=-1, keepdim=True)[0].expand(-1, -1, loc.shape[-1])
            return self.head(torch.cat([loc, g], dim=1)).transpose(1, 2)

    return TargetFlowNet()


def click_heat(pts: np.ndarray, click) -> np.ndarray:
    """Per-point target channel: a Gaussian bump (metres) around the clicked point; all zero without a click."""
    if click is None:
        return np.zeros(len(pts), dtype=np.float32)
    return np.exp(-((pts - click) ** 2).sum(1) / (2 * CLICK_SIGMA_M ** 2)).astype(np.float32)


def make_net(mask_head: bool = False, target: bool = False, width: float = 1.0, pose: bool = False):
    import torch.nn as nn

    from flownet import ArtFlowNet

    net = _target_net() if target else ArtFlowNet()
    if width != 1.0:   # 2026-10-27 (default 1 = the original network): every hidden width times `width`, model-capacity scaling
        c, g, h1, h2 = (int(round(v * width)) for v in (64, 512, 256, 128))

        def conv2(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 1, bias=False), nn.BatchNorm2d(o), nn.LeakyReLU(0.2))

        def conv1(i, o):
            return nn.Sequential(nn.Conv1d(i, o, 1, bias=False), nn.BatchNorm1d(o), nn.LeakyReLU(0.2))
        net.e1, net.e2, net.e3 = conv2(8 if target else 6, c), conv2(2 * c, c), conv2(2 * c, c)
        net.glob = conv1(3 * c, g)
        net.head = nn.Sequential(conv1(3 * c + g, h1), conv1(h1, h2), nn.Conv1d(h2, 3, 1))
    # flow (3) + grasp logit (1) [+ moving-part logit (1): 2026-10-21, the flow magnitude alone missed 90 % of drawer
    # points on the held-out test, so a dedicated, class-weighted segmentation output decides what moves]
    # [+ grasp pose (6): 2026-10-31, approach (3) + closing axis (3) of the planner grasp that opened the part, learned
    # at the positive points (pose_labels.py), instead of the fixed -normal / local-PCA rule]
    net.head[-1] = nn.Conv1d(net.head[-1].in_channels, (5 if mask_head else 4) + (6 if pose else 0), 1)
    return net


def _npz_headers(fp) -> dict:
    """{member: (shape, dtype)} of an .npz from the .npy headers alone (no decompression); {} if a member cannot be read so."""
    import zipfile

    from numpy.lib import format as npf
    out = {}
    try:
        with zipfile.ZipFile(fp) as z:
            for nm in z.namelist():
                with z.open(nm) as f:
                    v = npf.read_magic(f)
                    rd = {(1, 0): npf.read_array_header_1_0, (2, 0): npf.read_array_header_2_0}.get(v)
                    if rd is None:
                        return {}
                    sh, _fo, dt = rd(f)
                    out[nm[:-4] if nm.endswith(".npy") else nm] = (tuple(sh), np.dtype(dt))
    except Exception:
        return {}
    return out


def _numa_local_cpus() -> None:
    """2026-11-29 (release step 50; JAW_NUMA_LOCAL=0 turns it off): pin this process to the CPUs of its GPU's NUMA node before
    the data are loaded, so first-touch puts them on that node.  On our server cards 0-3 sit on node 0 (~300 GB free) while other
    users keep node 1 at its watermark; the 10k generic run, scheduled there, pushed node 1 into reclaim (memory PSI full 37).
    Best effort: any failure (no nvidia-smi answer, as on our server) leaves the affinity alone.  The numbers are unchanged."""
    import subprocess
    vis = (os.environ.get("CUDA_VISIBLE_DEVICES") or "").split(",")[0].strip()
    if os.environ.get("JAW_NUMA_LOCAL", "1") == "0" or not vis.startswith("GPU-"):   # a UUID names one card unambiguously
        return
    try:
        bus = subprocess.run(["nvidia-smi", "--query-gpu=pci.bus_id", "--format=csv,noheader", "-i", vis], capture_output=True,
                             text=True, timeout=60).stdout.strip().splitlines()[0].strip().lower()
        spec = Path(f"/sys/bus/pci/devices/{bus[-12:]}/local_cpulist").read_text().strip()
        cpus = set()
        for part in spec.split(","):
            a, _, b = part.partition("-")
            cpus.update(range(int(a), int(b or a) + 1))
        cpus &= os.sched_getaffinity(0)
        if cpus:
            os.sched_setaffinity(0, cpus)
            print(json.dumps({"numa_local_cpus": spec, "gpu_bus": bus}), flush=True)
    except Exception:
        return


def train(files: list[str], out: Path, epochs: int, bs: int, seed: int, mask_head: bool = False, target: bool = False) -> dict:
    import torch
    import torch.nn.functional as Fn

    from flownet import normalise

    torch.manual_seed(seed)
    np.random.seed(seed)
    _numa_local_cpus()
    pose_dir = os.environ.get("JAW_POSE_DIR")      # 2026-10-31 (default off): train the grasp-pose head (pose_labels.py)
    # 2026-11-29 (release step 50): fill preallocated arrays instead of growing per-sample lists and np.stack-ing them (peak
    # ~2x the data: the 10k generic run, 76 GiB of arrays, reached 150 GB on our server while still loading).  Same arrays: same
    # order, the dtypes np.stack would give (np.result_type of the per-file dtypes), Rad cast to float32 as before; a file
    # whose headers cannot be read alone is loaded once more to size it.
    def _pose_file(fp):
        return Path(pose_dir) / Path(fp).name

    hd, n_s, n_z, dts = [], 0, 0, {"flow": [], "grasp": [], "pose": [np.dtype(np.float16)]}
    for fp in files:
        h = _npz_headers(fp)
        if not all(k in h for k in ("points", "flow", "grasp")):
            d = np.load(fp)
            h = {k: (d[k].shape, d[k].dtype) for k in ("points", "flow", "grasp")}
        hd.append(h)
        n_s += min(h[m][0][0] for m in ("points", "flow", "grasp"))   # zip() below stops at the shortest
        dts["flow"].append(h["flow"][1])
        dts["grasp"].append(h["grasp"][1])
        if pose_dir:
            pf = _pose_file(fp)
            if pf.is_file():
                hz = _npz_headers(pf).get("pose")
                if hz is None:
                    z = np.load(pf)["pose"]
                    hz = (z.shape, z.dtype)
                n_z += hz[0][0]
                dts["pose"].append(hz[1])
            else:
                n_z += h["points"][0][0]
    h0 = hd[0]
    P = np.empty((n_s,) + h0["points"][0][1:], np.float32)
    Fl = np.empty((n_s,) + h0["flow"][0][1:], np.result_type(*dts["flow"]))
    Gr = np.empty((n_s,) + h0["grasp"][0][1:], np.result_type(*dts["grasp"]))
    Rad = np.empty(n_s, np.float32)
    Pz = np.empty((n_z,) + h0["points"][0][1:2] + (6,), np.result_type(*dts["pose"])) if pose_dir else None
    k = kz = 0
    for fp in files:
        d = np.load(fp)
        if pose_dir:
            pf = _pose_file(fp)
            z = np.load(pf)["pose"] if pf.is_file() else np.zeros(d["points"].shape[:2] + (6,), np.float16)
            Pz[kz:kz + len(z)] = z
            kz += len(z)
        for p, fl, g in zip(d["points"], d["flow"], d["grasp"]):
            pn, _c, r = normalise(p)
            P[k] = pn.astype(np.float32)
            Rad[k] = r
            Fl[k] = fl
            Gr[k] = g
            k += 1
    assert k == n_s and kz == (n_z if pose_dir else 0), (k, n_s, kz, n_z)
    if pose_dir:   # a missing pose directory (e.g. not synced to a remote host) must not train a pose head on zeros
        miss = sum(not (Path(pose_dir) / Path(fp).name).is_file() for fp in files)
        if miss > 0.2 * len(files):
            raise SystemExit(f"JAW_POSE_DIR={pose_dir}: {miss} of {len(files)} pose files missing")
        print(json.dumps({"pose_dir": pose_dir, "missing": miss, "pose_points": int((np.abs(Pz[..., 0]) > 0).sum())}), flush=True)
    pose_w = float(os.environ.get("JAW_POSE_W") or 1.0)
    # 2026-10-27 (default off): JAW_TRAIN_STEPS = a fixed gradient-step budget, so arms with more assets do not also get
    # more optimisation (the asset-count scaling curve); the number of epochs follows from it, the schedule as before
    if os.environ.get("JAW_TRAIN_STEPS"):
        epochs = max(1, round(int(os.environ["JAW_TRAIN_STEPS"]) / max(1, len(P) // bs)))
        print(json.dumps({"train_steps": int(os.environ["JAW_TRAIN_STEPS"]), "samples": len(P), "epochs": epochs}), flush=True)
    # the sample's target part (its joint's moving group); 2026-11-29: in chunks of rows (the same values: each row's norm is its own
    # reduction over the last axis), so the full-size float32 temporaries (x*x, 23 GiB for the 10k list) never exist
    movm = np.concatenate([np.linalg.norm(Fl[i:i + 65536], axis=-1) > 1e-6 for i in range(0, len(Fl), 65536)])
    pos = float((Gr == 1).sum()) / max(1.0, float((Gr >= 0).sum()))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    width = float(os.environ.get("JAW_WIDTH") or 1.0)          # 2026-10-27: model-capacity scaling (default 1)
    net = make_net(mask_head, target, width, pose=Pz is not None).to(dev)
    c0 = 5 if mask_head else 4                         # first pose channel
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    mfrac = float(movm.mean())                         # = (np.linalg.norm(Fl, axis=-1) > 1e-6).mean(): the same array
    pw_m = torch.tensor(min(50.0, (1 - mfrac) / max(mfrac, 1e-4)), device=dev)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    # 2026-11-08 (default off): JAW_POS_SAMPLE = share of each batch drawn from samples with at least one positive grasp point
    # (28 % of the samples; the pos_weight follows the resulting positive rate); JAW_FLOW_COS = weight of the cosine term of
    # the flow loss on the moving part (default 0.5)
    pos_share = float(os.environ.get("JAW_POS_SAMPLE") or 0.0)
    cos_w = float(os.environ.get("JAW_FLOW_COS") or 0.5)
    if pos_share > 0:
        has_pos = (Gr == 1).any(axis=1)
        pos_i, neg_i = np.flatnonzero(has_pos), np.flatnonzero(~has_pos)
        pos_eff = pos * pos_share / max(1e-6, float(has_pos.mean()))
        print(json.dumps({"pos_sample": pos_share, "samples_with_pos": round(float(has_pos.mean()), 4), "pos_rate": round(pos, 5), "pos_rate_effective": round(pos_eff, 5)}), flush=True)
        pw = torch.tensor(min(POS_W_MAX, (1 - pos_eff) / max(pos_eff, 1e-4)), device=dev)
    else:
        pw = torch.tensor(min(POS_W_MAX, (1 - pos) / max(pos, 1e-4)), device=dev)
    for _ep in range(epochs):
        net.train()
        perm = np.random.permutation(len(P))
        ep_loss, ep_n = torch.zeros((), device=dev), 0          # one loss line per epoch (read once, no per-step sync)
        for i in range(0, len(P) - bs + 1, bs):
            b = perm[i:i + bs]
            if pos_share > 0:
                n_pos = max(1, int(round(pos_share * bs)))
                b = np.concatenate([np.random.choice(pos_i, n_pos), np.random.choice(neg_i, bs - n_pos)])
            if target:   # a fresh click on the target part for every sample, every epoch
                pb = P[b]
                ch = np.stack([pb[i][np.random.choice(np.flatnonzero(movm[j]))] if movm[j].any() else np.full(3, np.inf, np.float32)
                               for i, j in enumerate(b)])
                d2 = ((pb - ch[:, None, :]) ** 2).sum(-1) * (Rad[b][:, None] ** 2)        # back to metres
                heat = np.exp(-d2 / (2 * CLICK_SIGMA_M ** 2)).astype(np.float32)
                pin = np.concatenate([pb, heat[..., None]], axis=-1)
            else:
                pin = P[b]
            p = torch.from_numpy(pin).to(dev)
            fl, g = (torch.from_numpy(x[b]).to(dev) for x in (Fl, Gr))
            o = net(p)
            mov = fl.norm(dim=-1) > 1e-6
            lf = Fn.mse_loss(o[..., :3], fl) + (cos_w * (1 - Fn.cosine_similarity(o[..., :3][mov], fl[mov], dim=-1)).mean()
                                                  if mov.any() else 0.0)
            known = g >= 0
            lg = Fn.binary_cross_entropy_with_logits(o[..., 3][known], g[known], pos_weight=pw) if known.any() else 0.0
            loss = lf + lg
            if mask_head:
                loss = loss + Fn.binary_cross_entropy_with_logits(o[..., 4], mov.float(), pos_weight=pw_m)
            if Pz is not None:
                pz = torch.from_numpy(Pz[b].astype(np.float32)).to(dev)
                ps = (g == 1) & (pz[..., :3].norm(dim=-1) > 0.5)
                if ps.any():
                    la = 1 - Fn.cosine_similarity(o[..., c0:c0 + 3][ps], pz[..., :3][ps], dim=-1)
                    lc = 1 - Fn.cosine_similarity(o[..., c0 + 3:c0 + 6][ps], pz[..., 3:][ps], dim=-1).abs()   # an axis
                    loss = loss + pose_w * (la.mean() + lc.mean())
            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_loss, ep_n = ep_loss + loss.detach(), ep_n + 1
        sched.step()
        print(json.dumps({"epoch": _ep + 1, "loss": round(float(ep_loss) / max(1, ep_n), 6)}), flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": net.state_dict(), "samples": len(P), "files": len(files), "pos_rate": pos, "mask_head": mask_head,
                "target": target, "epochs": epochs, "width": width, "pose": Pz is not None}, out)
    return {"samples": len(P), "files": len(files), "pos_rate": round(pos, 4)}


def fit_rigid_flow(pts: np.ndarray, fl: np.ndarray, thresh: float = 0.15) -> np.ndarray:
    """2026-10-21: the flow head predicts every point's motion on its own and the directions disagree; a door or a
    drawer moves rigidly.  Fit one rigid motion to the predicted flow on the moving points, a translation v = t or a
    rotation v = w x p + b (linear least squares, one pass dropping the worst 20 % of points), keep the model with the
    smaller residual (the rotation has to beat the translation by 20 %, it has twice the parameters), and return the
    flow that model gives, with the predicted magnitudes' scale."""
    mov = np.linalg.norm(fl, axis=1) > thresh
    if mov.sum() < 12:
        return fl
    P, V = pts[mov], fl[mov]

    def fit_t(P_, V_):
        t = V_.mean(axis=0)
        return (lambda X: np.tile(t, (len(X), 1))), ((V_ - t) ** 2).sum(axis=1)

    def fit_r(P_, V_):
        n = len(P_)
        A = np.zeros((3 * n, 6))
        A[0::3, 1], A[0::3, 2] = P_[:, 2], -P_[:, 1]        # w x p = -[p]x w
        A[1::3, 0], A[1::3, 2] = -P_[:, 2], P_[:, 0]
        A[2::3, 0], A[2::3, 1] = P_[:, 1], -P_[:, 0]
        A[0::3, 3] = A[1::3, 4] = A[2::3, 5] = 1.0
        sol = np.linalg.lstsq(A, V_.reshape(-1), rcond=None)[0]
        w, b = sol[:3], sol[3:]
        return (lambda X: np.cross(w, X) + b), ((V_ - (np.cross(w, P_) + b)) ** 2).sum(axis=1)

    best = None
    for fit, pen in ((fit_t, 1.0), (fit_r, 1.2)):
        f, r = fit(P, V)
        keep = r <= np.quantile(r, 0.8)
        f, r = fit(P[keep], V[keep])
        score = pen * r.mean()
        if best is None or score < best[0]:
            best = (score, f)
    out = fl.copy()
    model = best[1](P)
    scale = np.linalg.norm(V, axis=1).mean() / (np.linalg.norm(model, axis=1).mean() + 1e-9)
    out[mov] = model * scale
    return out


# ------------------------------------------------------------------------------------------------ executor
def run_task(job: dict) -> dict:
    import mujoco as mj
    import torch

    import codeverse3d.sim.gripper as G
    from codeverse3d.spatial.joints_model import load_urdf
    from flownet import normalise

    torch.set_num_threads(1)
    _pin_tbb()
    pkg = Path(job["pkg"])
    out = {"pkg": str(pkg), "joint": job["joint"], "ok": False, "frac": 0.0, "grasps": 0}
    rng = np.random.default_rng(job.get("seed", 0))
    try:
        robot = load_urdf(pkg / "robot_sim.urdf", pkg / "meshes")
        j = robot.joints[job["joint"]]
        # 2026-12-02 (Ziyao): a task row may fix its own stroke [q_from, q_to] (the PartNet laptop fix: open from the folded
        # screen); rows without "stroke" use the default stroke exactly as before
        q_from, q_to = (float(job["stroke"][0]), float(job["stroke"][1])) if job.get("stroke") else G._stroke(j, "open")
        sgn = 1.0 if q_to >= q_from else -1.0
        m = mj.MjModel.from_xml_string(G.composite_xml(pkg / "model.xml"),
                                       {f"meshes/{p.name}": p.read_bytes() for p in (pkg / "meshes").glob("*.obj")})
        d = mj.MjData(m)
        act = {n: mj.mj_name2id(m, mj.mjtObj.mjOBJ_ACTUATOR, n) for n in ("finger_l", "finger_r")}
        fq = [int(m.jnt_qposadr[mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, n)]) for n in ("finger_l", "finger_r")]
        s = G._Sim(m, d, act, fq)
        init = {k: float(v) for k, v in (job.get("init") or {}).items() if k != j.name}   # e.g. the door before a rack
        jadr = {}
        for jn, jj in robot.joints.items():
            k = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, jn)
            if jj.movable and k >= 0:
                jadr[jn] = int(m.jnt_qposadr[k])
                if jn != j.name:
                    s.hold.append((int(m.jnt_qposadr[k]), int(m.jnt_dofadr[k]), init.get(jn, 0.0)))
        for jn, v in init.items():
            if jn in jadr:
                d.qpos[jadr[jn]] = v
        if job.get("stroke") and j.name in jadr:   # 2026-12-02: a fixed stroke starts the task joint at its own q_from
            d.qpos[jadr[j.name]] = q_from
        mj.mj_forward(m, d)
        # 2026-10-20 diagnosis: the two halves of the policy can each be swapped for the oracle (flow = the asset's
        # true kinematics; grasp = the planner's grasps, the interaction test's own grasp first)
        flow_src = job.get("flow_src") or ("oracle" if job.get("oracle") else "policy")
        grasp_src = job.get("grasp_src") or ("oracle" if job.get("oracle") else "policy")
        net = None
        scorer = None
        if grasp_src == "scorer":                     # 2026-10-21: candidates scored by grasp_scorer.py (sim-outcome labels)
            import grasp_scorer as GS
            scorer = GS.load(job["scorer"])
        if "policy" in (flow_src, grasp_src) or grasp_src in ("scorer", "geom"):
            zc = torch.load(job["ckpt"], map_location="cpu")
            mask_head = bool(zc.get("mask_head", False))
            target_ch = bool(zc.get("target", False))
            pose_head = bool(zc.get("pose", False))
            net = make_net(mask_head, target_ch, float(zc.get("width", 1.0)), pose=pose_head)
            net.load_state_dict(zc["state"])
            net.eval()
        hand = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "gripper")
        weld = mj.mj_name2id(m, mj.mjtObj.mjOBJ_EQUALITY, "grip_weld")
        gdof = int(m.jnt_dofadr[mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, "gripper_free")])
        pads = {mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, n) for n in ("pad_l", "pad_r")}
        qa = jadr[j.name]
        open_w = G.FINGER_TRAVEL_M

        def q_now():
            return {jn: float(d.qpos[a]) for jn, a in jadr.items()}

        mask_state = {"m": None}                         # the segmentation head's moving probability (if any)
        # 2026-10-22 real-robot hand-off: --real-obs = a realobs.py camera (noise, holes, one calibration error for the
        # episode, PCA normals); --one-shot = observe only before grasping (on a real robot the hand hides the handle),
        # then pull along where the held hand actually went
        real = None
        if job.get("real_obs"):
            import realobs
            real = realobs.episode(rng, **json.loads(os.environ.get("JAW_REALOBS_CFG") or "{}"))   # overrides, e.g. ablations
        seen = {}

        tgroup = set(G.moving_group(robot, j))
        # 2026-10-31 diagnostics only (never read by the policy): which candidate held, and whether it held the target part
        tbodies = {mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, ln) for ln in tgroup} - {-1}
        GGK = __import__("grasp_geom") if grasp_src == "geom" else None
        click = {"p": None}

        def predict(pts, lk):
            fl = gl = None
            if net is not None:
                x, _c, _r = normalise(pts)
                if net is not None and getattr(net, "e1", None) is not None and net.e1[0].in_channels == 8:
                    # --target-channel checkpoint: one click on a visible point of the target part, then tracked to
                    # the nearest visible target point on later observations (none needed with --one-shot)
                    tm = np.array([ln in tgroup for ln in lk])
                    if tm.any():
                        tp = pts[tm]
                        click["p"] = tp[rng.integers(len(tp))] if click["p"] is None else tp[np.argmin(((tp - click["p"]) ** 2).sum(1))]
                    x = np.concatenate([x, click_heat(pts, click["p"])[:, None]], axis=1)
                with torch.no_grad():
                    o = net(torch.from_numpy(x[None].astype(np.float32)))[0].numpy()
                fl, gl = o[:, :3], o[:, 3]
                if mask_head:
                    mask_state["m"] = 1.0 / (1.0 + np.exp(-o[:, 4]))
                if pose_head:                            # 2026-10-31: the learned grasp pose
                    c0 = 5 if mask_head else 4
                    mask_state["pose"] = o[:, c0:c0 + 6]
            if flow_src == "oracle":
                fl = oracle_flow(robot, j, q_now(), pts, lk, sgn)
            elif job.get("flow_fit") and fl is not None:
                fl = fit_rigid_flow(pts, fl)
            return fl, gl

        def pad_bodies():
            out_ = collections.defaultdict(set)
            for c in d.contact[:d.ncon]:
                for g1, g2 in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                    if g1 in pads and m.geom_bodyid[g2] != hand and g2 not in pads:
                        out_[g1].add(int(m.geom_bodyid[g2]))
            return out_

        def candidates(pts, lk, nrm, fl, gl):
            if grasp_src == "oracle":
                cs = G.plan_grasps(robot, pkg, j, {**init, **G._mimic_pose(robot, j.name, float(d.qpos[qa]))}, sgn)[:10]
                if out["grasps"] == 0:                    # the grasp the interaction test itself succeeded with, first
                    t = G.run_gripper_test(pkg / "model.xml", robot, j.name, "open", preset=init or None)
                    if t.ok and t.contact is not None and t.contact.kind != "push":
                        cs = [t.contact] + cs
                return [(np.asarray(c.point), np.asarray(c.approach), np.asarray(c.closing), c.width_m, c.depth_m)
                        for c in cs]
            moving = mask_state["m"] > 0.5 if mask_state["m"] is not None else np.linalg.norm(fl, axis=1) > 0.15
            if scorer is not None:
                extra = np.argsort(-np.where(moving, gl, -1e9))[:12] if job.get("scorer_hybrid") else None
                return [c[:5] for c in GS.rank(scorer, pts, nrm, fl, GS.candidates(pts, nrm, moving, rng, G.FINGER_TRAVEL_M,
                                                                                  extra_idx=extra, **scorer.cfg))[:6]]
            score = np.where(moving, gl, -1e9)
            out_ = []
            for i in np.argsort(-score)[:200]:
                if len(out_) >= PLAN_K or score[i] < -1e8:
                    break
                p = pts[i]
                if any(np.linalg.norm(p - q[0]) < 0.03 for q in out_):
                    continue
                a = -nrm[i]
                if mask_state.get("pose") is not None:     # 2026-10-31: the learned approach instead of -normal
                    a = mask_state["pose"][i, :3] / (np.linalg.norm(mask_state["pose"][i, :3]) + 1e-9)
                nb = pts[np.linalg.norm(pts - p, axis=1) < 0.03] - p
                nb = nb - np.outer(nb @ a, a)
                if len(nb) < 5:
                    continue
                w, v = np.linalg.eigh(nb.T @ nb)
                close = v[:, int(np.argsort(w)[1])]          # thinnest in-plane direction (the smallest is ~a)
                if mask_state.get("pose") is not None:     # 2026-10-31: the learned closing axis instead of local PCA
                    close = mask_state["pose"][i, 3:].astype(np.float64)
                close = close - (close @ a) * a
                close /= np.linalg.norm(close) + 1e-9
                width = float(np.ptp(nb @ close)) if len(nb) else 0.02
                depth = float(np.ptp(nb @ a)) if len(nb) else 0.02
                out_.append((p, a, close, min(width, 2 * G.FINGER_TRAVEL_M), max(depth, 0.02)))
            if grasp_src == "geom":   # 2026-10-31: the planner's grasp kinds on the observed points (grasp_geom.py)
                import grasp_geom as GG
                return GG.candidates(pts, fl, gl, moving, out_, click=click["p"])
            return out_

        def grasp() -> bool:
            d.xfrc_applied[hand] = 0
            d.eq_active[weld] = 1
            mj.mj_forward(m, d)
            pts, lk, nrm = observe(robot, q_now(), rng, real=real)
            fl, gl = predict(pts, lk)
            seen["pts"], seen["fl"] = pts, fl
            for ci, (p, a, close, width, depth) in enumerate(candidates(pts, lk, nrm, fl, gl)):
                R = np.column_stack([close, np.cross(a, close), a])
                ow = min(open_w, width / 2.0 + 0.015)               # as the interaction test opens the hand
                G._set_fingers(s, ow)
                max_back = max(0.0, G.PAD[2] + depth / 2.0 - G.MIN_PAD_OVERLAP_M)
                start = None
                for b in np.arange(0.0, max_back + 1e-9, G.GRASP_BACKOFF_STEP_M):   # a shallower grasp if needed
                    G._set_gripper(s, p - a * b, R)
                    mj.mj_forward(m, d)
                    if G._gripper_penetration(s) <= 0.001:
                        start = p - a * b
                        break
                if start is None:
                    out.setdefault("why", collections.Counter())["penetration"] += 1
                    continue
                p = start
                G._set_gripper(s, p - a * G.PREGRASP_BACKOFF_M, R)
                mj.mj_forward(m, d)
                if not G._step(s, G.APPROACH_S, fingers=ow,
                               path=lambda t, p=p, a=a, R=R: (p - a * G.PREGRASP_BACKOFF_M * (1 - t), R)):
                    continue
                if not G._step(s, G.CLOSE_S, fingers=0.0):
                    continue
                pb = pad_bodies()
                out.setdefault("why", collections.Counter())[f"pads touching {len(pb)}"] += 1
                if len(pb) == 2 and set.intersection(*pb.values()):
                    out["grasps"] += 1
                    out.setdefault("held_by", []).append(GGK.LAST_KINDS[ci] if GGK is not None else ci)
                    out.setdefault("held_target", []).append(bool(set.intersection(*pb.values()) & tbodies))
                    d.eq_active[weld] = 0
                    return True
            return False

        steps_left, tries = STEPS, 0
        while steps_left > 0 and tries < 1 + REGRASPS:
            tries += 1
            if not grasp():
                out["note"] = "no grasp held"
                if REOBS:
                    continue
                break
            if REOBS and out.get("note") == "no grasp held":   # a later round held
                out["note"] = ""
            slipped = False
            prev_dir = None                           # --follow: where the held hand actually went last step
            v0 = None
            while steps_left > 0:
                steps_left -= 1
                cp = np.asarray(d.xpos[hand])
                if job.get("one_shot") and v0 is not None:
                    v = v0 if prev_dir is None else ONESHOT_W * v0 + (1 - ONESHOT_W) * prev_dir
                    v = v / (np.linalg.norm(v) + 1e-9)
                else:
                    if job.get("one_shot"):
                        pts, fl = seen["pts"], seen["fl"]
                    else:
                        pts, lk, _n = observe(robot, q_now(), rng, real=real)
                        fl, _gl = predict(pts, lk)
                    near = np.argsort(np.linalg.norm(pts - cp, axis=1))[:16]
                    v = fl[near].mean(axis=0)
                    if np.linalg.norm(v) < 1e-3:
                        out["note"] = "no flow at the grasp"
                        break
                    v /= np.linalg.norm(v)
                    v0 = v.copy()
                if job.get("follow") and prev_dir is not None and not job.get("one_shot"):
                    # 2026-10-21: the capped spring-damper is compliant, so a held part leads the hand along its own path;
                    # follow that path (proprioception only), keeping 30 % of the predicted direction
                    v = 0.3 * v + 0.7 * prev_dir
                    v /= np.linalg.norm(v) + 1e-9
                start = cp.copy()
                nsub = int(STEP_S / m.opt.timestep)
                for k in range(nsub):
                    tgt = start + v * STEP_M * (k + 1) / nsub
                    f = KP * (tgt - np.asarray(d.xpos[hand])) - KD * np.asarray(d.qvel[gdof:gdof + 3])
                    nf = float(np.linalg.norm(f))
                    if nf > ARM_MAX_N:
                        f *= ARM_MAX_N / nf
                    d.xfrc_applied[hand, :3] = f
                    d.ctrl[act["finger_l"]] = d.ctrl[act["finger_r"]] = 0.0
                    mj.mj_step(m, d)
                    for qa_, da_, val in s.hold:
                        d.qpos[qa_], d.qvel[da_] = val, 0.0
                    if not np.all(np.isfinite(d.qpos)):
                        raise RuntimeError("diverged")
                disp = np.asarray(d.xpos[hand]) - start
                if np.linalg.norm(disp) > 0.004:
                    prev_dir = disp / np.linalg.norm(disp)
                frac = (float(d.qpos[qa]) - q_from) / (q_to - q_from)
                out["frac"] = round(max(out["frac"], frac), 4)
                if frac >= 0.9:
                    steps_left = 0
                    break
                if len(pad_bodies()) < 2:
                    slipped = True
                    out["note"] = "slipped"
                    break
            if not slipped:
                break
        out["ok"] = out["frac"] >= SUCCESS_FRAC
        out["why"] = dict(out.get("why", {}))
    except Exception as e:  # noqa: BLE001
        out["note"] = f"{type(e).__name__}: {e}"[:200]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("data")
    a.add_argument("pkgs", type=Path)
    a.add_argument("--labels", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--per-joint", type=int, default=24)
    a.add_argument("--workers", type=int, default=24)
    a.add_argument("--real-obs", action="store_true", help="realobs.py depth noise and holes on every sample")
    b = sub.add_parser("train")
    b.add_argument("files", type=Path)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--epochs", type=int, default=40)
    b.add_argument("--bs", type=int, default=16)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--mask-head", action="store_true", help="add a class-weighted moving-part segmentation output")
    b.add_argument("--target-channel", action="store_true", help="4th input channel: a click on the target part")
    c = sub.add_parser("roll")
    c.add_argument("tasks", type=Path)
    c.add_argument("--ckpt", type=Path)
    c.add_argument("--oracle", action="store_true")
    c.add_argument("--flow-src", choices=("policy", "oracle"), default=None)
    c.add_argument("--grasp-src", choices=("policy", "oracle", "scorer", "geom"), default=None)
    c.add_argument("--scorer", type=Path, default=None, help="grasp_scorer.py checkpoint for --grasp-src scorer")
    c.add_argument("--scorer-hybrid", action="store_true", help="also offer the grasp head's 12 best points to the scorer")
    c.add_argument("--flow-fit", action="store_true", help="replace the predicted flow by one rigid motion fitted to it")
    c.add_argument("--follow", action="store_true", help="pull along where the held hand actually moved (70 %%) after the first step")
    c.add_argument("--real-obs", action="store_true", help="realobs.py camera: noise, holes, calibration error, PCA normals")
    c.add_argument("--one-shot", action="store_true", help="observe once before grasping, then follow the held hand")
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--workers", type=int, default=24)
    c.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.cmd == "data":
        args.out.mkdir(parents=True, exist_ok=True)
        jobs = [(p, str(args.labels), str(args.out), args.per_joint, args.real_obs) for p in args.pkgs.read_text().split() if p]
        cnt = collections.Counter()
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for r in ex.map(sample_asset, jobs, chunksize=1):
                cnt[r] += 1
        print(dict(cnt))
    elif args.cmd == "train":
        random.seed(args.seed)
        print(json.dumps(train([x for x in args.files.read_text().split() if x], args.out, args.epochs, args.bs, args.seed,
                               args.mask_head, args.target_channel)))
    else:
        jobs = [{**json.loads(x), "ckpt": str(args.ckpt) if args.ckpt else None, "oracle": args.oracle, "seed": args.seed,
                 "flow_src": args.flow_src, "grasp_src": args.grasp_src, "scorer": str(args.scorer) if args.scorer else None, "scorer_hybrid": args.scorer_hybrid, "flow_fit": args.flow_fit, "follow": args.follow,
                 "real_obs": args.real_obs, "one_shot": args.one_shot}
                for x in args.tasks.read_text().splitlines() if x.strip()]
        ok = 0
        with ProcessPoolExecutor(max_workers=args.workers) as ex, open(args.out, "w") as fh:
            for r in ex.map(run_task, jobs, chunksize=1):
                fh.write(json.dumps(r) + "\n")
                ok += r["ok"]
        print(f"success {ok}/{len(jobs)}")


if __name__ == "__main__":
    main()
