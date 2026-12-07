"""Dexterous-hand verification test (2026-10-17, Ziyao: an asset ships with the end-effectors it is verified for —
parallel gripper, suction, dexterous hand).  The LEAP Hand (MuJoCo Menagerie, right hand, 16 DoF) as a floating
hand, the same way the evaluator tests its floating Franka hand (codeverse3d.sim.gripper.run_gripper_test):

  candidates  the evaluator's own grasp candidates on the moving part (gripper.plan_grasps: point, approach, closing)
  placement   the hand's GRASP FRAME on the candidate: origin = the space the curled fingers enclose (5.5 cm under
              the palm, under the middle finger), z = approach (palm normal points at the part), x = closing (the
              fingers curl across the part's thin direction), so a handle bar lies along the row of fingers
  primitives  scripted grasps from the human grasp taxonomy, not learned: HOOK (four fingers curled, thumb out —
              how people pull a door or drawer handle), WRAP (power grasp, thumb opposed), PINCH (thumb + index)
  test        collision-free start pose -> approach along the candidate's approach -> close the primitive -> a hold
              needs two hand segments on the moving part -> the hand (driven by a weld to a mocap target) follows the
              stroke the contact point makes as the joint opens -> success = the joint travelled SUCCESS_FRAC of the
              stroke and the weld force stayed within the evaluator's effort limits.  Same stroke, speeds and limits
              as the gripper test, so the three end-effectors are compared on one footing.

    python dexhand.py smoke <pkg> <joint> [--preset JSON]    one task, prints the attempts
    python dexhand.py run <tasks.jsonl> --out <jsonl> [--workers 16]   tasks as in policy2 (pkg, joint, init)
"""

from __future__ import annotations

import os

import os as _os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    _os.environ.setdefault(_v, "1")    # one thread per worker process (2026-10-17 load incident)

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

LEAP = Path(os.environ.get("RCV_LEAP_XML", "third_party/mujoco_menagerie/leap_hand/right_hand.xml"))
# grasp frame in the LEAP palm frame (measured: fingers extend along +x, curl towards -z, spread along y)
GRASP_CENTER_PALM = np.array([0.035, -0.037, -0.055])
PALM_IN_GRASP_POS = -np.diag([1.0, -1.0, -1.0]) @ GRASP_CENTER_PALM      # palm origin seen from the grasp frame
PALM_IN_GRASP_QUAT = np.array([0.0, 1.0, 0.0, 0.0])                       # 180 deg about x: x_p, -y_p, -z_p
FINGERS = ("if", "mf", "rf")
OPEN = {f"{f}_{j}": 0.0 for f in FINGERS for j in ("mcp", "rot", "pip", "dip")} | {"th_cmc": 0.0, "th_axl": 0.0, "th_mcp": 0.0, "th_ipl": 0.0}
PRIMS = {
    "hook": {**OPEN, **{f"{f}_mcp": 0.9 for f in FINGERS}, **{f"{f}_pip": 1.6 for f in FINGERS}, **{f"{f}_dip": 1.3 for f in FINGERS}},
    "wrap": {**OPEN, **{f"{f}_mcp": 1.5 for f in FINGERS}, **{f"{f}_pip": 1.5 for f in FINGERS}, **{f"{f}_dip": 1.2 for f in FINGERS},
             "th_cmc": 1.6, "th_axl": 0.4, "th_mcp": 1.0, "th_ipl": 1.0},
    # index and thumb tips meet 12.8 cm under the palm (searched over LEAP's joint ranges); middle and ring tucked away
    "pinch": {**OPEN, "if_mcp": 1.3, "if_pip": 0.6, "if_dip": 0.4, "mf_mcp": 1.8, "mf_pip": 1.6, "rf_mcp": 1.8, "rf_pip": 1.6,
              "th_cmc": 1.5, "th_axl": 0.0, "th_mcp": 0.4, "th_ipl": 0.4},
}
# a compact pre-shape for tight spots (inside a cavity, beside a wall): fingers half curled, thumb folded under the palm
COMPACT = {**OPEN, **{f"{f}_mcp": 0.6 for f in FINGERS}, **{f"{f}_pip": 0.6 for f in FINGERS}, "th_cmc": 1.2, "th_mcp": 1.0, "th_ipl": 1.0}
# pinch opened to a ~10 cm gap (65 % of the closed pose for index and thumb)
PREPINCH = {k: (v if k[:2] in ("mf", "rf") else 0.65 * v) for k, v in PRIMS["pinch"].items()}


def _unit(v):
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v) or 1.0)


def _pinch_frame_palm() -> np.ndarray:
    """4x4 pinch frame in the palm frame: origin between the index and thumb tips, x = thumb -> index (closing),
    z = the palm normal (-z_palm) made orthogonal to x (approach)."""
    x = _unit([0.84, -0.52, -0.13])
    z = _unit(np.array([0.0, 0.0, -1.0]) - (np.array([0.0, 0.0, -1.0]) @ x) * x)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([x, np.cross(z, x), z])
    T[:3, 3] = [-0.025, 0.012, -0.128]
    return T


def _base_palm() -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = np.diag([1.0, -1.0, -1.0])
    T[:3, 3] = PALM_IN_GRASP_POS
    return T


# each primitive's grasp frame in the hand-base frame (hook and wrap: the base IS the grasp frame)
PRIM_FRAME = {"hook": np.eye(4), "wrap": np.eye(4), "pinch": _base_palm() @ _pinch_frame_palm()}
PRESHAPES = {"hook": (OPEN, COMPACT), "wrap": (OPEN, COMPACT), "pinch": (PREPINCH,)}
HAND_CONTYPE, HAND_CONAFFINITY = 2, 1     # hits the asset (1/1) and the floor (1/3), never itself
WELD = "hand_weld"
MAX_CANDIDATES = 8


def _mj():
    import mujoco

    return mujoco


import warnings

warnings.filterwarnings("ignore", message="Attach conflict")


def build_model(model_xml: Path):
    """The asset's sim package + a floating LEAP hand (prefix 'h_') driven by a weld to a mocap target."""
    mj = _mj()
    spec = mj.MjSpec.from_file(str(model_xml))
    hand = mj.MjSpec.from_file(str(LEAP))
    for g in hand.geoms:
        if g.contype or g.conaffinity:
            g.contype, g.conaffinity = HAND_CONTYPE, HAND_CONAFFINITY
            g.friction = [1.0, 0.02, 0.001]
    hand.option.integrator = spec.option.integrator
    tgt = spec.worldbody.add_body(name="hand_target", mocap=True, pos=[0, 0, 2])
    base = spec.worldbody.add_body(name="hand_base", pos=[0, 0, 2], gravcomp=1)
    base.add_freejoint(name="hand_free")
    base.add_geom(type=mj.mjtGeom.mjGEOM_SPHERE, size=[0.005, 0, 0], contype=0, conaffinity=0, mass=0.05)
    frame = base.add_frame(pos=PALM_IN_GRASP_POS.tolist(), quat=PALM_IN_GRASP_QUAT.tolist())
    palm = hand.worldbody.first_body()
    palm.pos, palm.quat = [0, 0, 0], [1, 0, 0, 0]
    frame.attach_body(palm, "h_", "")
    for b in spec.bodies:
        if b.name.startswith("h_"):
            b.gravcomp = 1
    spec.add_equality(type=mj.mjtEq.mjEQ_WELD, name=WELD, name1="hand_target", name2="hand_base",
                      objtype=mj.mjtObj.mjOBJ_BODY, solref=[0.004, 1], solimp=[0.95, 0.99, 0.001, 0.5, 2])
    return spec.compile()


class Hand:
    def __init__(self, m):
        mj = _mj()
        self.m = m
        self.d = mj.MjData(m)
        self.act = {mj.mj_id2name(m, mj.mjtObj.mjOBJ_ACTUATOR, a)[2:].removesuffix("_act"): a for a in range(m.nu)
                    if (mj.mj_id2name(m, mj.mjtObj.mjOBJ_ACTUATOR, a) or "").startswith("h_")}
        self.jq = {n: int(m.jnt_qposadr[mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, "h_" + n)]) for n in OPEN}
        jid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, "hand_free")
        self.fadr, self.fdof = int(m.jnt_qposadr[jid]), int(m.jnt_dofadr[jid])
        self.bodies = {b for b in range(m.nbody) if (mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, b) or "").startswith("h_")
                       or mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, b) == "hand_base"}
        self.segment = {}                                   # body -> finger / palm label (a hold needs two labels)
        for b in self.bodies:
            n = mj.mj_id2name(m, mj.mjtObj.mjOBJ_BODY, b) or ""
            self.segment[b] = n[2:4] if n[2:4] in ("if", "mf", "rf", "th") else "palm"
        self.weld = mj.mj_name2id(m, mj.mjtObj.mjOBJ_EQUALITY, WELD)
        self.hold: list[tuple[int, int, float]] = []

    def set_pose(self, pos, R, shape: dict):
        from codeverse3d.sim.gripper import _quat

        q = _quat(R)
        self.d.mocap_pos[0], self.d.mocap_quat[0] = pos, q
        self.d.qpos[self.fadr:self.fadr + 3], self.d.qpos[self.fadr + 3:self.fadr + 7] = pos, q
        self.d.qvel[self.fdof:self.fdof + 6] = 0
        for n, v in shape.items():
            self.d.qpos[self.jq[n]] = v
            self.d.ctrl[self.act[n]] = v

    def penetration(self) -> float:
        worst = 0.0
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            b1, b2 = int(self.m.geom_bodyid[c.geom1]), int(self.m.geom_bodyid[c.geom2])
            if (b1 in self.bodies) != (b2 in self.bodies):
                worst = max(worst, -float(c.dist))
        return worst

    def touching(self, group: set[int]) -> set[str]:
        out = set()
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            b1, b2 = int(self.m.geom_bodyid[c.geom1]), int(self.m.geom_bodyid[c.geom2])
            for hb, ob in ((b1, b2), (b2, b1)):
                if hb in self.bodies and ob in group:
                    out.add(self.segment[hb])
        return out

    def weld_force(self) -> float:
        mj = _mj()
        rows = [i for i in range(self.d.nefc) if int(self.d.efc_type[i]) == int(mj.mjtConstraint.mjCNSTR_EQUALITY)
                and int(self.d.efc_id[i]) == self.weld]
        return float(np.linalg.norm([self.d.efc_force[i] for i in rows[:3]])) if rows else 0.0

    def step(self, seconds: float, shape_from: dict | None = None, shape_to: dict | None = None, path=None) -> bool:
        mj = _mj()
        n = max(1, int(seconds / self.m.opt.timestep))
        for k in range(n):
            t = (k + 1) / n
            if shape_to is not None:
                for nm, v in shape_to.items():
                    v0 = (shape_from or shape_to).get(nm, v)
                    self.d.ctrl[self.act[nm]] = v0 + (v - v0) * t
            if path is not None:
                from codeverse3d.sim.gripper import _quat

                pos, R = path(t)
                self.d.mocap_pos[0], self.d.mocap_quat[0] = pos, _quat(R)
            mj.mj_step(self.m, self.d)
            for qa, da, val in self.hold:
                self.d.qpos[qa], self.d.qvel[da] = val, 0.0
            if not (np.all(np.isfinite(self.d.qpos)) and np.all(np.isfinite(self.d.qvel))):
                return False
        return True


def run_hand_test(model_xml: Path, robot, joint: str, preset: dict | None = None, prims=("hook", "wrap", "pinch"),
                  snapshots: Path | None = None) -> dict:
    """One task ('open'), every candidate x primitive until one succeeds.  Returns a dict like the gripper's result."""
    mj = _mj()
    import codeverse3d.sim.gripper as G
    from codeverse3d.spatial.joints_model import fk

    model_xml = Path(model_xml)
    j = robot.joints[joint]
    q_from, q_to = G._stroke(j, "open")
    out = {"joint": joint, "ok": False, "stage": "no_contact", "note": "", "attempts": [], "frac": 0.0, "prim": "",
           "peak_force_n": 0.0}
    if abs(q_to - q_from) < 1e-9:
        out["note"] = "joint has no range on this side"
        return out
    preset = dict(preset or {})
    pose0 = {**preset, **G._mimic_pose(robot, joint, q_from)}
    sign = 1.0 if q_to > q_from else -1.0
    cands = G.plan_grasps(robot, model_xml.parent, j, pose0, sign)[:MAX_CANDIDATES]
    if not cands:
        out["note"] = "nothing on the moving part to grasp"
        return out
    m = build_model(model_xml)
    qadr = int(m.jnt_qposadr[mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, joint)])
    group = {mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, n) for n in G.moving_group(robot, j)} - {-1}
    T0 = fk(robot, pose0)
    kind = G.affordance(robot, model_xml.parent, j)
    v_max = G.MAX_SPEED_M_S if j.type == "prismatic" else G.MAX_SPEED_RAD_S
    actuate_s = min(max(abs(q_to - q_from) / v_max, G.ACTUATE_MIN_S), G.ACTUATE_MAX_S)
    moving_q = {int(m.jnt_qposadr[k]) for k in (mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, n)
                                                for n in G._mimic_pose(robot, joint, 0.0)) if k >= 0}
    FLIP = np.diag([-1.0, -1.0, 1.0])            # the same placement turned 180 deg about the approach
    for c, Rc in ((c, Rc) for c in cands for Rc in (G._frame(c), G._frame(c) @ FLIP)):
        p, a = np.asarray(c.point, float), np.asarray(c.approach, float)
        C = np.vstack([np.column_stack([Rc, p]), [0, 0, 0, 1]])
        for prim in prims:
            B = C @ np.linalg.inv(PRIM_FRAME[prim])          # the hand base that puts this primitive's frame on C
            R, pb = B[:3, :3], B[:3, 3]
            T_rel = np.linalg.inv(T0[c.link]) @ B

            def path(t, c=c, T_rel=T_rel):
                q = q_from + (q_to - q_from) * G.smooth_step(t)
                T = fk(robot, {**preset, **G._mimic_pose(robot, joint, q)})[c.link] @ T_rel
                return T[:3, 3], T[:3, :3]

            tag = f"{prim}@{c.link}{'/flip' if Rc[0, 0] != G._frame(c)[0, 0] else ''}"
            h = Hand(m)
            for jj in robot.joints.values():
                k = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, jj.name)
                if jj.movable and k >= 0:
                    h.d.qpos[m.jnt_qposadr[k]] = pose0.get(jj.name, 0.0)
                    h.hold.append((int(m.jnt_qposadr[k]), int(m.jnt_dofadr[k]), float(pose0.get(jj.name, 0.0))))
            start, pre = None, OPEN
            for shape in PRESHAPES[prim]:
                for back in (0.0, 0.01, 0.02, 0.03):        # a shallower placement if the deep one collides
                    h.set_pose(pb - a * back, R, shape)
                    mj.mj_forward(m, h.d)
                    if h.penetration() <= 0.001:
                        start, pre = pb - a * back, shape
                        break
                if start is not None:
                    break
            if start is None:
                out["attempts"].append((tag, False, "no collision-free start pose for the hand"))
                out["stage"] = "approach"
                continue
            # the stroke starts where the hand actually is (a shallower placement shifts the whole path back)
            off = start - pb
            path = (lambda t, f=path, off=off: (f(t)[0] + off, f(t)[1]))
            h.set_pose(start - a * G.PREGRASP_BACKOFF_M, R, pre)
            mj.mj_forward(m, h.d)
            if not h.step(G.APPROACH_S, path=lambda t, s=start, R=R: (s - a * G.PREGRASP_BACKOFF_M * (1 - t), R)):
                out["attempts"].append((tag, False, "diverged on approach"))
                continue
            if not h.step(2 * G.CLOSE_S, shape_from=pre, shape_to=PRIMS[prim]):
                out["attempts"].append((tag, False, "diverged while closing"))
                continue
            if snapshots is not None:
                _snap(m, h.d, Path(snapshots) / f"{len(out['attempts']):02d}_{prim}_closed")
            segs = h.touching(group)
            if len(segs) < 2:
                out["attempts"].append((tag, False, f"no hold after closing (touching: {sorted(segs) or 'nothing'})"))
                out["stage"] = "close"
                continue
            h.hold = [x for x in h.hold if x[0] not in moving_q]
            peak, ok, arrived, nseg = 0.0, True, False, 25
            for k in range(nseg):
                forces = []
                for i in range(G.EFFORT_SAMPLES):
                    if not h.step(actuate_s / nseg / G.EFFORT_SAMPLES, shape_to=PRIMS[prim],
                                  path=lambda t, k=k, i=i: path((k + (i + t) / G.EFFORT_SAMPLES) / nseg)):
                        ok = False
                        break
                    forces.append(h.weld_force())
                if not ok:
                    break
                if not arrived:
                    peak = max(peak, float(np.median(forces)))
                    arrived = (float(h.d.qpos[qadr]) - q_from) / (q_to - q_from) >= G.SUCCESS_FRAC
            ok = ok and h.step(G.HOLD_S, shape_to=PRIMS[prim], path=lambda t: path(1.0))
            if not ok:
                out["attempts"].append((tag, False, "diverged while actuating"))
                continue
            frac = (float(h.d.qpos[qadr]) - q_from) / (q_to - q_from)
            if snapshots is not None:
                _snap(m, h.d, Path(snapshots) / f"{len(out['attempts']):02d}_{prim}_end")
            within, limit_note = G.effort_within_limits(kind, peak, peak * G._lever(robot, j, pose0, c))
            held = len(h.touching(group)) >= 1
            good = frac >= G.SUCCESS_FRAC and within
            note = "" if good else ("slipped off the part" if not held else f"opened {100 * frac:.0f} %" if within else limit_note)
            out["attempts"].append((tag, good, note))
            out.update({"frac": round(max(out["frac"], frac), 4), "stage": "done",
                        "peak_force_n": round(max(out["peak_force_n"], peak), 2)})
            if good:
                out.update({"ok": True, "prim": prim, "note": ""})
                return out
    out["note"] = out["attempts"][-1][2] if out["attempts"] else out["note"]
    return out


def _snap(m, d, out: Path) -> None:
    try:
        from codeverse3d.sim.snapshot import render_state

        render_state(m, d, out, size=420)
    except Exception as e:  # noqa: BLE001 — a picture never fails a test
        print("snapshot failed:", e)


def one(job: dict) -> dict:
    from codeverse3d.spatial.joints_model import load_urdf

    pkg = Path(job["pkg"])
    r = {k: job.get(k) for k in ("pkg", "joint", "group", "model", "kind")}
    try:
        robot = load_urdf(pkg / "robot_sim.urdf", pkg / "meshes")
        preset = {}
        for pj in (job.get("init") or {}):
            jj = robot.joints.get(pj)
            if jj is not None and jj.lower is not None and jj.upper is not None and pj != job["joint"]:
                preset[pj] = float(jj.upper if abs(jj.upper) >= abs(jj.lower) else jj.lower)
        r.update(run_hand_test(pkg / "model.xml", robot, job["joint"], preset, snapshots=job.get("snapshots")))
    except Exception as e:  # noqa: BLE001
        r["error"] = f"{type(e).__name__}: {e}"[:300]
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("smoke")
    a.add_argument("pkg")
    a.add_argument("joint")
    a.add_argument("--preset", default="{}")
    a.add_argument("--snapshots", default=None)
    b = sub.add_parser("run")
    b.add_argument("tasks", type=Path)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    if args.cmd == "smoke":
        print(json.dumps(one({"pkg": args.pkg, "joint": args.joint, "init": json.loads(args.preset),
                              "snapshots": args.snapshots}), indent=1))
        return
    jobs = [json.loads(x) for x in args.tasks.read_text().splitlines() if x.strip()]
    done = set()
    if args.out.is_file():
        done = {(json.loads(x)["pkg"], json.loads(x)["joint"]) for x in args.out.read_text().splitlines() if x.strip()}
    jobs = [j for j in jobs if (j["pkg"], j["joint"]) not in done]
    with ProcessPoolExecutor(max_workers=args.workers) as ex, open(args.out, "a") as fh:
        for r in ex.map(one, jobs, chunksize=1):
            fh.write(json.dumps(r) + "\n")
            fh.flush()


if __name__ == "__main__":
    main()
