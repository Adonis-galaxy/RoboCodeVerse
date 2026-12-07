"""Closed-loop evaluation of an articulation-flow policy in MuJoCo (FlowBot3D protocol with a suction cup).

Per (asset, joint) "open" task: the asset at rest, every OTHER joint held (as in the interaction tests);
observe a partial point cloud (random front camera, data.py's renderer), predict per-point flow, put the cup
(codeverse3d.sim.portfolio's 40 mm cup on the gripper mocap) on the max-flow point along its surface normal,
attach with a point constraint (MuJoCo `connect`: the part may rotate under the cup), then STEPS times:
re-observe, take the predicted flow at the cup, move the cup STEP_M along it.  The vacuum lets go above
SUCTION_MAX_N.  Success: the joint opened >= SUCCESS_FRAC of its stroke.

    python rollout.py <task list jsonl> --ckpt <model.pt> --out <results.jsonl> [--oracle] [--workers 8]
task rows: {"pkg": <sim package dir>, "joint": <name>}
"""

from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

STEPS, STEP_M, STEP_S, REGRASPS = 50, 0.02, 0.25, 2
KP, KD, ARM_MAX_N = 2000.0, 60.0, 100.0   # compliant cup drive after sealing: spring-damper to the target, capped
SUCCESS_FRAC = 0.5
TOPK = 8


def cup_xml(model_xml: Path, links: list[str]) -> str:
    from codeverse3d.sim.mjcf import EXTERNAL_CONAFFINITY, EXTERNAL_CONTYPE
    from codeverse3d.sim.portfolio import CUP_RADIUS_M

    root = ET.fromstring(Path(model_xml).read_text())
    wb = root.find("worldbody")
    ct, ca = str(EXTERNAL_CONTYPE), str(EXTERNAL_CONAFFINITY)
    ET.SubElement(wb, "body", {"name": "grip_target", "mocap": "true", "pos": "0 0 2"})
    g = ET.SubElement(wb, "body", {"name": "gripper", "pos": "0 0 2", "gravcomp": "1"})
    ET.SubElement(g, "freejoint", {"name": "gripper_free"})
    ET.SubElement(g, "inertial", {"pos": "0 0 -0.05", "mass": "0.5", "diaginertia": "0.001 0.001 0.001"})
    ET.SubElement(g, "geom", {"name": "cup", "type": "cylinder", "size": f"{CUP_RADIUS_M} 0.006", "pos": "0 0 -0.006",
                              "contype": ct, "conaffinity": ca, "friction": "1.0 0.02 0.001"})
    ET.SubElement(g, "geom", {"name": "cup_stem", "type": "cylinder", "size": "0.012 0.05", "pos": "0 0 -0.062",
                              "contype": ct, "conaffinity": ca})
    eq = root.find("equality")
    if eq is None:
        eq = ET.SubElement(root, "equality")
    ET.SubElement(eq, "weld", {"name": "grip_weld", "body1": "grip_target", "body2": "gripper",
                               "solref": "0.004 1", "solimp": "0.95 0.99 0.001"})
    for ln in links:
        ET.SubElement(eq, "connect", {"name": f"suction__{ln}", "body1": "gripper", "body2": ln, "anchor": "0 0 0",
                                      "active": "false", "solref": "0.004 1", "solimp": "0.95 0.99 0.001"})
    return ET.tostring(root, encoding="unicode")


def frame_from_approach(a: np.ndarray) -> np.ndarray:
    z = a / np.linalg.norm(a)
    x = np.cross([0, 0, 1.0], z) if abs(z[2]) < 0.9 else np.cross([1.0, 0, 0], z)
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])


def observe(robot, q: dict, rng, n_points: int = 2048, real: dict | None = None):
    """real: a realobs.episode() camera (2026-10-22) -> depth noise, holes, calibration error and PCA normals."""
    import trimesh

    from data import camera_rays
    from codeverse3d.spatial.joints_model import link_world_meshes

    meshes = link_world_meshes(robot, q)
    names = [n for n, m in meshes.items() if m is not None and len(m.faces)]
    scene = trimesh.util.concatenate([meshes[n] for n in names])
    owner = np.concatenate([np.full(len(meshes[n].faces), k) for k, n in enumerate(names)])
    lo, hi = scene.bounds
    origins, dirs = camera_rays((lo + hi) / 2, float(np.linalg.norm(hi - lo)) / 2, rng)
    locs, ray, tri = scene.ray.intersects_location(origins, dirs, multiple_hits=False)
    if real is not None:
        import realobs

        pts, own, nrm, _pick = realobs.corrupt(locs, dirs[ray], origins[0], scene.face_normals[tri], owner[tri], rng,
                                               n_points, real)
        return pts, np.array([names[o] for o in own]), nrm
    pick = rng.choice(len(locs), n_points, replace=len(locs) < n_points)
    nrm = scene.face_normals[tri[pick]]
    nrm = np.where(((nrm * dirs[ray[pick]]).sum(1) > 0)[:, None], -nrm, nrm)    # facing the camera
    return locs[pick], np.array([names[owner[t]] for t in tri[pick]]), nrm


def oracle_flow(robot, j, q: dict, pts: np.ndarray, links: np.ndarray, sgn: float) -> np.ndarray:
    import codeverse3d.sim.gripper as G
    from codeverse3d.spatial.joints_model import fk

    group = set(G.moving_group(robot, j))
    mov = np.array([ln in group for ln in links])
    axis, pivot = G._world_axis(j, fk(robot, q))
    v = np.zeros_like(pts)
    v[mov] = sgn * axis if j.type == "prismatic" else sgn * np.cross(axis, pts[mov] - pivot)
    m = np.linalg.norm(v, axis=1).max()
    return v / m if m > 1e-9 else v


def run_task(job: dict) -> dict:
    import mujoco as mj
    import torch

    import codeverse3d.sim.gripper as G
    from codeverse3d.sim.portfolio import SUCTION_MAX_N
    from codeverse3d.spatial.joints_model import load_urdf
    from flownet import ArtFlowNet, normalise

    torch.set_num_threads(1)
    pkg = Path(job["pkg"])
    out = {"pkg": str(pkg), "joint": job["joint"], "ok": False, "frac": 0.0}
    rng = np.random.default_rng(job.get("seed", 0))
    try:
        robot = load_urdf(pkg / "robot_sim.urdf", pkg / "meshes")
        j = robot.joints[job["joint"]]
        q_from, q_to = G._stroke(j, "open")
        sgn = 1.0 if q_to >= q_from else -1.0
        links = list(robot.links)
        m = mj.MjModel.from_xml_string(cup_xml(pkg / "model.xml", links),
                                       {f"meshes/{p.name}": p.read_bytes() for p in (pkg / "meshes").glob("*.obj")})
        d = mj.MjData(m)
        s = G._Sim(m, d, {}, [])
        jadr = {}
        for jn, jj in robot.joints.items():
            k = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, jn)
            if jj.movable and k >= 0:
                jadr[jn] = int(m.jnt_qposadr[k])
                if jn != j.name:
                    s.hold.append((int(m.jnt_qposadr[k]), int(m.jnt_dofadr[k]), 0.0))
        net = None
        if not job.get("oracle"):
            net = ArtFlowNet()
            ck = torch.load(job["ckpt"], map_location="cpu")
            net.load_state_dict(ck["state"])
            net.eval()

        def q_now() -> dict:
            return {jn: float(d.qpos[a]) for jn, a in jadr.items()}

        def predict(pts, lk, q):
            if net is None:
                return oracle_flow(robot, j, q, pts, lk, sgn)
            x, _c, _r = normalise(pts)
            with torch.no_grad():
                return net(torch.from_numpy(x[None].astype(np.float32)))[0].numpy()

        cup = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "gripper")
        weld = mj.mj_name2id(m, mj.mjtObj.mjOBJ_EQUALITY, "grip_weld")
        cup_geoms = [mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, g) for g in ("cup", "cup_stem")]
        ct0 = [(int(m.geom_contype[g]), int(m.geom_conaffinity[g])) for g in cup_geoms]
        qa = jadr[j.name]
        gdof = int(m.jnt_dofadr[mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, "gripper_free")])

        def attach():
            """Cup on the max-flow point along its normal; kinematic approach, then sealed and compliant."""
            for g, (c1, c2) in zip(cup_geoms, ct0):
                m.geom_contype[g], m.geom_conaffinity[g] = c1, c2
            d.xfrc_applied[cup] = 0
            d.eq_active[weld] = 1
            mj.mj_forward(m, d)
            pts, lk, nrm = observe(robot, q_now(), rng)
            fl = predict(pts, lk, q_now())
            order = np.argsort(-np.linalg.norm(fl, axis=1))[:TOPK * 8]
            for i in (order[::8][:TOPK] if len(order) >= TOPK * 8 else order[:TOPK]):
                p, a = pts[i], -nrm[i]
                R = frame_from_approach(a)
                G._set_gripper(s, p - a * 0.002, R)
                mj.mj_forward(m, d)
                if any(m.geom_bodyid[c.geom1] == cup or m.geom_bodyid[c.geom2] == cup for c in d.contact[:d.ncon]
                       if c.dist < -0.0005):
                    continue
                G._set_gripper(s, p - a * 0.10, R)
                mj.mj_forward(m, d)
                if not G._step(s, 0.6, path=lambda t, p=p, a=a, R=R: (p - a * (0.001 + 0.099 * (1 - t)), R)):
                    continue
                body = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, str(lk[i]))
                eq = mj.mj_name2id(m, mj.mjtObj.mjOBJ_EQUALITY, f"suction__{lk[i]}")
                if body < 0 or eq < 0:
                    continue
                p2, R2 = np.asarray(d.xpos[body]), np.asarray(d.xmat[body]).reshape(3, 3)
                m.eq_data[eq, 0:3] = 0.0
                m.eq_data[eq, 3:6] = R2.T @ (np.asarray(d.xpos[cup]) - p2)
                d.eq_active[eq] = 1
                # sealed: a point constraint (FlowBot3D's suction) driven compliantly; the rim must not collide
                # with a face that rotates under it, and a kinematic weld on a curved path would fight it
                for g in cup_geoms:
                    m.geom_contype[g], m.geom_conaffinity[g] = 0, 0
                d.eq_active[weld] = 0
                return eq, str(lk[i])
            return None

        steps_left, grasps = STEPS, 0
        while steps_left > 0 and grasps < 1 + REGRASPS:
            got = attach()
            grasps += 1
            if got is None:
                out["note"] = "no place for the cup"
                break
            eq, link = got
            out.setdefault("attached", []).append(link)
            direction, let_go = None, False
            while steps_left > 0:
                steps_left -= 1
                pts, lk, _n = observe(robot, q_now(), rng)
                fl = predict(pts, lk, q_now())
                cp = np.asarray(d.xpos[cup])
                on = np.flatnonzero(lk == link)              # the part the cup is sealed to
                cand = on if len(on) else np.arange(len(pts))
                near = cand[np.argsort(np.linalg.norm(pts[cand] - cp, axis=1))[:16]]
                v = fl[near].mean(axis=0)
                if np.linalg.norm(v) > 1e-3:
                    direction = v / np.linalg.norm(v)
                if direction is None:
                    out["note"] = "no flow predicted at the cup"
                    break
                start = np.asarray(d.xpos[cup]).copy()
                peak = []
                nsub = int(STEP_S / m.opt.timestep)
                for k in range(nsub):
                    tgt = start + direction * STEP_M * (k + 1) / nsub
                    f = KP * (tgt - np.asarray(d.xpos[cup])) - KD * np.asarray(d.qvel[gdof:gdof + 3])
                    nf = float(np.linalg.norm(f))
                    if nf > ARM_MAX_N:
                        f *= ARM_MAX_N / nf
                    d.xfrc_applied[cup, :3] = f
                    mj.mj_step(m, d)
                    for qa_, da_, val in s.hold:
                        d.qpos[qa_], d.qvel[da_] = val, 0.0
                    if not np.all(np.isfinite(d.qpos)):
                        raise RuntimeError("diverged")
                    if k % 50 == 49:
                        rows = [r for r in range(d.nefc) if int(d.efc_type[r]) == int(mj.mjtConstraint.mjCNSTR_EQUALITY)
                                and int(d.efc_id[r]) == eq]
                        peak.append(float(np.linalg.norm([d.efc_force[r] for r in rows[:3]])) if rows else 0.0)
                frac = (float(d.qpos[qa]) - q_from) / (q_to - q_from)
                out["frac"] = round(max(out["frac"], frac), 4)
                if frac >= 0.9:
                    steps_left = 0
                    break
                if peak and float(np.median(peak)) > SUCTION_MAX_N:
                    d.eq_active[eq] = 0
                    out["note"] = f"cup let go ({np.median(peak):.0f} N)"
                    let_go = True
                    break
            if not let_go:
                break
        out["ok"] = out["frac"] >= SUCCESS_FRAC
    except Exception as e:  # noqa: BLE001
        out["note"] = f"{type(e).__name__}: {e}"[:200]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("tasks", type=Path)
    ap.add_argument("--ckpt", type=Path)
    ap.add_argument("--oracle", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    from concurrent.futures import ProcessPoolExecutor

    jobs = [{**json.loads(x), "ckpt": str(args.ckpt) if args.ckpt else None, "oracle": args.oracle, "seed": args.seed}
            for x in args.tasks.read_text().splitlines() if x.strip()]
    ok = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex, open(args.out, "w") as fh:
        for r in ex.map(run_task, jobs, chunksize=1):
            fh.write(json.dumps(r) + "\n")
            ok += r["ok"]
    print(f"success {ok}/{len(jobs)}")


if __name__ == "__main__":
    main()
