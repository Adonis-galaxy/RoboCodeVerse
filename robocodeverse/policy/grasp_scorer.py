"""Grasp candidates + a scorer learned from simulated outcomes, for the parallel-jaw policy (2026-10-21).

Why: on the held-out RoboCasa test the policy's failures are mostly the GRASP (kitchen arms: sliders "closed on
nothing" 31%, "slipped while pulling" 35%, "no collision-free start" 16%), and the oracle-grasp diagnosis lifts success
most.  The old grasp head scores single points (0.15% positives) and derives approach / closing from local geometry.
Here a grasp is a full candidate on the moving part, enumerated from the partial point cloud (farthest-point samples,
approach = -normal, the jaw closing axis at N_ROT angles), and its quality is learned from what happened when the very
same executor TRIED it in simulation on training assets: close, then pull 6 cm along the part's true motion; label =
the part moved >= 4% of its stroke with both pads still on it.  At test time the policy's own flow picks the moving
part and orients the features; the top-scored candidates are tried in order.

    python grasp_scorer.py data  <ee rows .jsonl> --pkgs <pkg list> --out <dir>   (one npz per task; resumable)
    python grasp_scorer.py train <npz list> --out <ckpt> [--epochs 30]
"""
from __future__ import annotations

import os

# one thread per worker process (2026-10-17 load incident); set before numpy / torch are imported
import os as _os
import sys as _sys

if len(_sys.argv) > 1 and _sys.argv[1] == "data":
    for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        _os.environ.setdefault(_v, "1")

import argparse
import collections
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

N_PTS, N_ROT, PATCH_R, PATCH_N = 24, 4, 0.04, 64
PULL_STEPS, MOVED_FRAC = 3, 0.04
LONG_STEPS = 40                       # label "long": up to 40 x 2 cm along the true motion


# ------------------------------------------------------------------------------------------------ candidates
def fps(x: np.ndarray, n: int, rng) -> np.ndarray:
    if len(x) <= n:
        return np.arange(len(x))
    sel = [int(rng.integers(len(x)))]
    dmin = np.linalg.norm(x - x[sel[0]], axis=1)
    for _ in range(n - 1):
        i = int(np.argmax(dmin))
        sel.append(i)
        dmin = np.minimum(dmin, np.linalg.norm(x - x[i], axis=1))
    return np.asarray(sel)


# candidate generator configs: v1 = approach along -normal only (first test); v2 adds approaches tilted about the closing
# axis (+-45, +-80 degrees) so the jaws can pinch a door's free edge from the side, and samples more points.  The config
# a scorer was trained with is stored in its labels and checkpoint and used again at test time.
CFG_V1 = {"n_pts": N_PTS, "n_rot": N_ROT, "tilts": [0.0]}
CFG_V2 = {"n_pts": 40, "n_rot": 4, "tilts": [0.0, 45.0, -45.0, 80.0, -80.0], "true_depth": True}


def candidates(pts: np.ndarray, nrm: np.ndarray, mask: np.ndarray, rng, travel: float, n_pts: int = N_PTS,
               n_rot: int = N_ROT, tilts=(0.0,), true_depth: bool = False, extra_idx=None, **_ignored) -> list[tuple]:
    """(point, approach, closing, width, depth, point index) on the masked points."""
    idx = np.where(mask)[0]
    if not len(idx):
        return []
    out = []
    pick = list(idx[fps(pts[idx], n_pts, rng)])
    if extra_idx is not None:                                           # e.g. the grasp head's best points
        pick += [int(i) for i in extra_idx if mask[int(i)] and int(i) not in set(pick)]
    for i in pick:
        p, a0 = pts[i], -nrm[i]
        near = pts[np.linalg.norm(pts - p, axis=1) < 0.03] - p
        if len(near) < 5:
            continue
        nb0 = near - np.outer(near @ a0, a0)
        w, v = np.linalg.eigh(nb0.T @ nb0)
        base = v[:, int(np.argsort(w)[1])]
        base = base - (base @ a0) * a0
        base /= np.linalg.norm(base) + 1e-9
        for k in range(n_rot):
            th = np.pi * k / n_rot
            c = np.cos(th) * base + np.sin(th) * np.cross(a0, base)
            c /= np.linalg.norm(c) + 1e-9
            for tdeg in tilts:
                t = np.radians(tdeg)
                a = np.cos(t) * a0 + np.sin(t) * np.cross(c, a0)          # a0 turned about the closing axis
                a /= np.linalg.norm(a) + 1e-9
                nb = near - np.outer(near @ a, a)
                width = float(np.ptp(nb @ c))
                # v1 (jaw.py's own rule) measured depth on points already projected off the approach axis, so it is
                # always the 0.02 floor; v2 measures the real extent along the approach
                depth = float(np.ptp(near @ a)) if true_depth else float(np.ptp(nb @ a))
                out.append((p, a, c, min(width, 2 * travel), max(depth, 0.02), int(i)))
    return out


def features(pts: np.ndarray, nrm: np.ndarray, flow: np.ndarray, cand: tuple) -> tuple[np.ndarray, np.ndarray]:
    """Local patch in the candidate's jaw frame (x = closing, z = approach) + the pull direction there, width, depth."""
    p, a, c, width, depth, i = cand
    R = np.column_stack([c, np.cross(a, c), a])
    dist = np.linalg.norm(pts - p, axis=1)
    nb = np.argsort(dist)[:PATCH_N]
    nb = nb[dist[nb] < PATCH_R] if (dist[nb] < PATCH_R).sum() >= 4 else nb[:4]
    nb = np.resize(nb, PATCH_N)
    patch = np.hstack([(pts[nb] - p) @ R / PATCH_R, nrm[nb] @ R]).astype(np.float32)
    f = flow[i]
    fn = float(np.linalg.norm(f))
    extra = np.array([*((f / fn) @ R if fn > 1e-9 else np.zeros(3)), width / 0.08, depth / 0.08], dtype=np.float32)
    return patch, extra


# ------------------------------------------------------------------------------------------------ simulated labels
class Rig:
    """The jaw policy's own MuJoCo rig for one task (same scene, holds, gripper and executor primitives as jaw.py)."""

    def __init__(self, pkg: Path, joint: str, init: dict):
        import mujoco as mj

        import codeverse3d.sim.gripper as G
        from codeverse3d.spatial.joints_model import load_urdf

        self.mj, self.G = mj, G
        self.pkg, self.robot = pkg, load_urdf(pkg / "robot_sim.urdf", pkg / "meshes")
        self.j = self.robot.joints[joint]
        self.q_from, self.q_to = G._stroke(self.j, "open")
        self.sgn = 1.0 if self.q_to >= self.q_from else -1.0
        m = mj.MjModel.from_xml_string(G.composite_xml(pkg / "model.xml"),
                                       {f"meshes/{p.name}": p.read_bytes() for p in (pkg / "meshes").glob("*.obj")})
        d = mj.MjData(m)
        act = {n: mj.mj_name2id(m, mj.mjtObj.mjOBJ_ACTUATOR, n) for n in ("finger_l", "finger_r")}
        fq = [int(m.jnt_qposadr[mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, n)]) for n in ("finger_l", "finger_r")]
        self.s = G._Sim(m, d, act, fq)
        self.m, self.d = m, d
        self.init = {k: float(v) for k, v in (init or {}).items() if k != joint}
        self.jadr = {}
        for jn, jj in self.robot.joints.items():
            k = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, jn)
            if jj.movable and k >= 0:
                self.jadr[jn] = int(m.jnt_qposadr[k])
                if jn != joint:
                    self.s.hold.append((int(m.jnt_qposadr[k]), int(m.jnt_dofadr[k]), self.init.get(jn, 0.0)))
        self.jid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, joint)
        self.qa = self.jadr[joint]
        self.hand = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "gripper")
        self.weld = mj.mj_name2id(m, mj.mjtObj.mjOBJ_EQUALITY, "grip_weld")
        self.gdof = int(m.jnt_dofadr[mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, "gripper_free")])
        self.pads = {mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, n) for n in ("pad_l", "pad_r")}

    def reset(self) -> None:
        mj, m, d = self.mj, self.m, self.d
        mj.mj_resetData(m, d)
        for jn, v in self.init.items():
            if jn in self.jadr:
                d.qpos[self.jadr[jn]] = v
        mj.mj_forward(m, d)

    def q_now(self) -> dict:
        return {jn: float(self.d.qpos[a]) for jn, a in self.jadr.items()}

    def frac(self) -> float:
        return (float(self.d.qpos[self.qa]) - self.q_from) / (self.q_to - self.q_from)

    def pad_bodies(self) -> dict:
        m, d = self.m, self.d
        out = collections.defaultdict(set)
        for c in d.contact[:d.ncon]:
            for g1, g2 in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if g1 in self.pads and m.geom_bodyid[g2] != self.hand and g2 not in self.pads:
                    out[g1].add(int(m.geom_bodyid[g2]))
        return out

    def grasp(self, cand) -> str:
        """jaw.py's grasp primitive for one candidate: 'held', 'penetration', 'diverged' or 'pads touching N'."""
        G, mj, m, d, s = self.G, self.mj, self.m, self.d, self.s
        p, a, close, width, depth = cand[:5]
        d.xfrc_applied[self.hand] = 0
        d.eq_active[self.weld] = 1
        mj.mj_forward(m, d)
        R = np.column_stack([close, np.cross(a, close), a])
        ow = min(G.FINGER_TRAVEL_M, width / 2.0 + 0.015)
        G._set_fingers(s, ow)
        max_back = max(0.0, G.PAD[2] + depth / 2.0 - G.MIN_PAD_OVERLAP_M)
        start = None
        for b in np.arange(0.0, max_back + 1e-9, G.GRASP_BACKOFF_STEP_M):
            G._set_gripper(s, p - a * b, R)
            mj.mj_forward(m, d)
            if G._gripper_penetration(s) <= 0.001:
                start = p - a * b
                break
        if start is None:
            return "penetration"
        G._set_gripper(s, start - a * G.PREGRASP_BACKOFF_M, R)
        mj.mj_forward(m, d)
        if not G._step(s, G.APPROACH_S, fingers=ow, path=lambda t: (start - a * G.PREGRASP_BACKOFF_M * (1 - t), R)):
            return "diverged"
        if not G._step(s, G.CLOSE_S, fingers=0.0):
            return "diverged"
        pb = self.pad_bodies()
        if len(pb) == 2 and set.intersection(*pb.values()):
            d.eq_active[self.weld] = 0
            return "held"
        return f"pads touching {len(pb)}"

    def pull_true(self, steps: int) -> bool:
        """Pull along the part's TRUE motion at the hand (jaw.py's capped spring-damper); False if the pads let go."""
        from jaw import ARM_MAX_N, KD, KP, STEP_M, STEP_S

        mj, m, d = self.mj, self.m, self.d
        for _ in range(steps):
            axis, anchor = d.xaxis[self.jid].copy(), d.xanchor[self.jid].copy()
            cp = np.asarray(d.xpos[self.hand]).copy()
            hinge = m.jnt_type[self.jid] == mj.mjtJoint.mjJNT_HINGE
            v = self.sgn * (np.cross(axis, cp - anchor) if hinge else axis)
            if np.linalg.norm(v) < 1e-6:
                return False
            v /= np.linalg.norm(v)
            nsub = int(STEP_S / m.opt.timestep)
            for k in range(nsub):
                tgt = cp + v * STEP_M * (k + 1) / nsub
                f = KP * (tgt - np.asarray(d.xpos[self.hand])) - KD * np.asarray(d.qvel[self.gdof:self.gdof + 3])
                nf = float(np.linalg.norm(f))
                if nf > ARM_MAX_N:
                    f *= ARM_MAX_N / nf
                d.xfrc_applied[self.hand, :3] = f
                d.ctrl[self.s.act["finger_l"]] = d.ctrl[self.s.act["finger_r"]] = 0.0
                mj.mj_step(m, d)
                for qa_, da_, val in self.s.hold:
                    d.qpos[qa_], d.qvel[da_] = val, 0.0
                if not np.all(np.isfinite(d.qpos)):
                    return False
            if len(self.pad_bodies()) < 2:
                return False
        return True


def label_task(job: tuple) -> str:
    pkg_s, joint, init, out_s, seed = job
    out = Path(out_s)
    f = out / (hashlib.sha1(f"{Path(pkg_s).resolve()}|{joint}".encode()).hexdigest()[:16] + ".npz")
    if f.is_file():
        return "cached"
    try:
        import codeverse3d.sim.gripper as G
        from rollout import observe, oracle_flow

        rig = Rig(Path(pkg_s), joint, init)
        rig.reset()
        rng = np.random.default_rng(seed)
        q = rig.q_now()
        pts, lk, nrm = observe(rig.robot, q, rng)
        flow = oracle_flow(rig.robot, rig.j, q, pts, lk, rig.sgn)
        group = set(G.moving_group(rig.robot, rig.j))
        mask = np.array([x in group for x in lk])
        cfg = dict(CFG_V2 if _os.environ.get("GS_CANDS") == "v2" else CFG_V1)
        cfg["label"] = _os.environ.get("GS_LABEL", "short")
        cands = candidates(pts, nrm, mask, rng, G.FINGER_TRAVEL_M, **cfg)
        if not cands:
            return "no candidates"
        P, E, Y, K = [], [], [], []
        for c in cands:
            rig.reset()
            g = rig.grasp(c)
            ok = False
            if g == "held" and cfg["label"] == "long":
                held = True
                for _ in range(LONG_STEPS):                               # pull until half open, as the test counts it
                    held = rig.pull_true(1)
                    if not held or rig.frac() >= 0.5:
                        break
                ok = held and rig.frac() >= 0.5
                g = "opened" if ok else ("slipped" if not held else "stuck")
            elif g == "held":
                f0 = rig.frac()
                held = rig.pull_true(PULL_STEPS)
                ok = held and rig.frac() - f0 >= MOVED_FRAC
                g = "moved" if ok else ("slipped" if not held else "stuck")
            patch, extra = features(pts, nrm, flow, c)
            P.append(patch)
            E.append(extra)
            Y.append(float(ok))
            K.append(g)
        np.savez_compressed(f, patch=np.stack(P), extra=np.stack(E), label=np.asarray(Y, np.float32),
                            kind=np.asarray(K), pkg=pkg_s, joint=joint, cfg=json.dumps(cfg))
        return f"ok {int(sum(Y))}/{len(Y)}"
    except Exception as e:  # noqa: BLE001
        return f"error {type(e).__name__}"


# ------------------------------------------------------------------------------------------------ scorer
def make_net():
    import torch.nn as nn

    class Scorer(nn.Module):
        def __init__(self):
            super().__init__()
            self.point = nn.Sequential(nn.Linear(6, 64), nn.ReLU(), nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 256))
            self.head = nn.Sequential(nn.Linear(256 + 5, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))

        def forward(self, patch, extra):
            g = self.point(patch).max(dim=1).values
            return self.head(__import__("torch").cat([g, extra], dim=1)).squeeze(1)

    return Scorer()


def train(files: list[str], out: Path, epochs: int, seed: int) -> dict:
    import torch
    import torch.nn.functional as Fn

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    P, E, Y, T = [], [], [], []
    for t, fp in enumerate(files):
        z = np.load(fp)
        P.append(z["patch"])
        E.append(z["extra"])
        Y.append(z["label"])
        T.append(np.full(len(z["label"]), t))
    P, E, Y, T = np.concatenate(P), np.concatenate(E), np.concatenate(Y), np.concatenate(T)
    z0 = np.load(files[0])
    cfg = json.loads(str(z0["cfg"])) if "cfg" in z0.files else CFG_V1
    val_tasks = set(rng.choice(len(files), max(1, len(files) // 10), replace=False).tolist())
    va = np.isin(T, list(val_tasks))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = make_net().to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    pos = float(Y[~va].mean())
    pw = torch.tensor((1 - pos) / max(pos, 1e-3), device=dev)
    tr = np.where(~va)[0]
    best = {"val_top1": -1.0}
    for ep in range(epochs):
        net.train()
        rng.shuffle(tr)
        for i in range(0, len(tr), 256):
            b = tr[i:i + 256]
            # augmentation: mirror the jaw (closing axis flips sign, the scene is symmetric under it)
            pa, ex = P[b].copy(), E[b].copy()
            flip = rng.random(len(b)) < 0.5
            pa[flip, :, 0] *= -1
            pa[flip, :, 3] *= -1
            ex[flip, 0] *= -1
            nz = ex[:, :3] + rng.normal(0, 0.35, (len(b), 3)).astype(np.float32)
            ex[:, :3] = nz / (np.linalg.norm(nz, axis=1, keepdims=True) + 1e-6)
            logit = net(torch.from_numpy(pa).to(dev), torch.from_numpy(ex).to(dev))
            loss = Fn.binary_cross_entropy_with_logits(logit, torch.from_numpy(Y[b]).to(dev), pos_weight=pw)
            opt.zero_grad()
            loss.backward()
            opt.step()
        # validation: per held-out task, does the top-scored candidate succeed (vs a random candidate)?
        net.eval()
        with torch.no_grad():
            s = net(torch.from_numpy(P[va]).to(dev), torch.from_numpy(E[va]).to(dev)).cpu().numpy()
        top, rnd, n = 0, 0.0, 0
        for t in val_tasks:
            k = np.where(T[va] == t)[0]
            if not len(k) or Y[va][k].max() == 0:
                continue
            n += 1
            top += Y[va][k][np.argmax(s[k])]
            rnd += Y[va][k].mean()
        res = {"epoch": ep, "val_top1": float(top / max(n, 1)), "val_random": float(rnd / max(n, 1)), "val_tasks_with_a_success": int(n)}
        if res["val_top1"] >= best["val_top1"]:
            best = res
            out.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state": net.state_dict(), **res, "pos_rate": float(pos), "n": int(len(Y)), "cfg": cfg}, out)
    return {**best, "pos_rate": round(float(pos), 4), "n": int(len(Y)), "tasks": len(files)}


def load(ckpt: str):
    import torch

    z = torch.load(ckpt, map_location="cpu", weights_only=False)      # our own checkpoint (it holds the candidate config)
    net = make_net()
    net.load_state_dict(z["state"])
    net.eval()
    net.cfg = z.get("cfg", CFG_V1)
    return net


def rank(net, pts, nrm, flow, cands) -> list[tuple]:
    import torch

    if not cands:
        return []
    F = [features(pts, nrm, flow, c) for c in cands]
    with torch.no_grad():
        s = net(torch.from_numpy(np.stack([f[0] for f in F])), torch.from_numpy(np.stack([f[1] for f in F]))).numpy()
    return [cands[i] for i in np.argsort(-s)]


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("data")
    a.add_argument("rows", type=Path, help="end-effector matrix rows (pkg, joint, preset)")
    a.add_argument("--pkgs", type=Path, default=None, help="keep only these packages (the training arm)")
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--workers", type=int, default=24)
    b = sub.add_parser("train")
    b.add_argument("files", type=Path)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--epochs", type=int, default=30)
    b.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.cmd == "data":
        args.out.mkdir(parents=True, exist_ok=True)
        keep = set(args.pkgs.read_text().split()) if args.pkgs else None
        rows = [json.loads(x) for x in args.rows.read_text().splitlines() if x.strip()]
        jobs = [(r["pkg"], r["joint"], r.get("preset") or {}, str(args.out), i) for i, r in enumerate(rows)
                if keep is None or r["pkg"] in keep]
        cnt = collections.Counter()
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for r in ex.map(label_task, jobs, chunksize=1):
                cnt[r.split()[0]] += 1
        print(dict(cnt), flush=True)
    else:
        print(json.dumps(train([x for x in args.files.read_text().split() if x], args.out, args.epochs, args.seed)))


if __name__ == "__main__":
    main()
