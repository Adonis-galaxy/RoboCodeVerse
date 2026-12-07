"""Grasps from what the policy sees (2026-10-31).  The planner's two grasp kinds (codeverse3d.sim.gripper.plan_grasps),
rebuilt on the observed point cloud of the PREDICTED moving part, instead of on the asset's true meshes and joint:

  (A) handle: points that stand out from the part along the pull direction, clustered; approach against the pull and
      close across the cluster's thinnest direction (12 directions), kept if it fits between the pads.
  (B) edge pinch: the part's far edge (away from the hinge axis fitted to the predicted flow; the top edge for a
      slider); approach from beyond the edge, close across the panel along the pull.

Ranked as the planner ranks them (lever, protrusion, width), plus the grasp head's best score near the candidate.  The
grasp head's own point candidates fill the remaining slots, so a task never has fewer candidates than before.

Why (measure/PLATEAU_DIAG.md): from 300 assets on, half of the test tasks fail because none of the 6 grasps the policy
proposes holds the part, while the same checkpoints with the planner's grasps reach 60 % (their own flow, 3000
assets).  The policy only picks WHERE to grasp; approach = -normal and closing = local PCA cannot pinch a panel or a bar.

Inputs: observed points, predicted flow, grasp logits and the moving mask that the policy already uses.  No true
geometry, joint or link labels."""
from __future__ import annotations

import os

import numpy as np
from scipy.spatial import cKDTree

MAX_W = 0.07          # gripper.MAX_HANDLE_THICKNESS_M: fits between the pads
PROT_MIN = 0.008      # a point this far in front of the part around it (along the pull) is handle, not panel
NEAR_R = 0.10         # gripper.LOCAL_PROTRUSION_RADIUS_M: "around it"
CLUSTER_R = 0.045     # handle points this close belong to one handle (2,048 points: ~1-3 cm spacing)
MIN_LEVER = 0.5       # gripper.MIN_LEVER_FRAC
EDGE_INSET = 0.015
K = 6                 # candidates per grasp attempt, as the policy's own selection
# how the two lists are merged: "first" = these grasps, then the grasp head's; "interleave" = alternate, these first
MERGE = os.environ.get("JAW_GEOM_MERGE", "interleave")
GW = float(os.environ.get("JAW_GEOM_GW", "1.0"))     # weight of the grasp head's score in the ranking
# region growing from the click: OFF by default (10-31: on nval, 9 checkpoints, v2 = no growing 45.0 % vs 44.7 % with
# growing and grasp-head weight 3: a tie, so the simpler one; measure/GRASP_GEOM.md)
CLICK = os.environ.get("JAW_GEOM_CLICK", "0") != "0"
FRONT = os.environ.get("JAW_GEOM_FRONT", "0") != "0"   # slider edge pinch on the front panel only (else any top point)
GROW_R = 0.05         # region growing from the operator's click: neighbours this close ...
GROW_COS = 0.8        # ... whose predicted flow points the same way belong to the clicked part
LAST_KINDS: list[str] = []   # the kinds of the last returned list (rollout diagnostics: which kind held)


def _unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def fit_motion(P: np.ndarray, V: np.ndarray):
    """One rigid motion for the predicted flow on the moving points: rotation v = w x p + b or translation v = t (least
    squares, one pass dropping the worst 20 %; the rotation must beat the translation by 20 %, as jaw.fit_rigid_flow).
    Returns (kind, axis, pivot, velocity at P)."""
    n = len(P)
    A = np.zeros((3 * n, 6))
    A[0::3, 1], A[0::3, 2] = P[:, 2], -P[:, 1]
    A[1::3, 0], A[1::3, 2] = -P[:, 2], P[:, 0]
    A[2::3, 0], A[2::3, 1] = P[:, 1], -P[:, 0]
    A[0::3, 3] = A[1::3, 4] = A[2::3, 5] = 1.0
    keep_r = keep_t = np.ones(n, bool)
    for _ in range(2):
        sol = np.linalg.lstsq(A[np.repeat(keep_r, 3)], V[keep_r].reshape(-1), rcond=None)[0]
        res_r = ((A @ sol).reshape(-1, 3) - V) ** 2
        res_r = res_r.sum(1)
        keep_r = res_r <= np.quantile(res_r, 0.8)
        t = V[keep_t].mean(0)
        res_t = ((V - t) ** 2).sum(1)
        keep_t = res_t <= np.quantile(res_t, 0.8)
    w, b = sol[:3], sol[3:]
    if res_r[keep_r].mean() < 0.8 * res_t[keep_t].mean() and np.linalg.norm(w) > 1e-6:
        axis = w / np.linalg.norm(w)
        pivot = np.cross(w, b) / (w @ w)               # the point on the axis closest to the origin (b = -w x c)
        return "rot", axis, pivot, np.cross(w, P) + b
    return "trans", _unit(t), None, np.tile(t, (n, 1))


def _width(X: np.ndarray, d: np.ndarray) -> float:
    x = X @ d
    return float(x.max() - x.min()) if len(x) else 0.0


def _plane_dirs(a: np.ndarray, k: int = 12):
    e1 = _unit(np.cross(a, [0.0, 0.0, 1.0]) if abs(a[2]) < 0.9 else np.cross(a, [1.0, 0.0, 0.0]))
    e2 = np.cross(a, e1)
    return [np.cos(t) * e1 + np.sin(t) * e2 for t in np.linspace(0.0, np.pi, k, endpoint=False)]


def grow(P: np.ndarray, V: np.ndarray, seed: int) -> np.ndarray:
    """The points connected to ``seed`` through neighbours within GROW_R whose predicted flow agrees (cos > GROW_COS):
    the clicked part, without a neighbouring door that swings the other way or a housing the mask spilled onto."""
    U = _unit(V)
    tree = cKDTree(P)
    lab = np.zeros(len(P), bool)
    lab[seed], stack = True, [seed]
    while stack:
        i = stack.pop()
        for q in tree.query_ball_point(P[i], GROW_R):
            if not lab[q] and U[q] @ U[i] > GROW_COS:
                lab[q] = True
                stack.append(q)
    return lab


def candidates(pts: np.ndarray, fl: np.ndarray, gl: np.ndarray, moving: np.ndarray, fallback: list,
               click: np.ndarray | None = None) -> list:
    """[(point, approach, closing, width, depth)], best first, at most K (the policy's own format and count).
    ``click``: the operator's click on the target part (the policy's --target-channel input), if any."""
    out: list[tuple[float, str, tuple]] = []
    M = np.flatnonzero(moving)
    if CLICK and click is not None and len(M) >= 12 and np.all(np.isfinite(click)):
        reg = grow(pts[M], fl[M], int(np.argmin(np.linalg.norm(pts[M] - click, axis=1))))
        if reg.sum() >= 12:
            M = M[reg]
    if len(M) >= 12:
        P, V = pts[M], fl[M]
        kind, axis, pivot, Vf = fit_motion(P, V)
        # points whose predicted flow disagrees with the fitted motion belong to another part
        inl = (np.einsum("ij,ij->i", _unit(V), _unit(Vf)) > 0.7) & (np.linalg.norm(Vf, axis=1) > 1e-6)
        if inl.sum() >= 12:
            P, Vf, G = P[inl], Vf[inl], 1.0 / (1.0 + np.exp(-gl[M][inl]))
            speed = np.linalg.norm(Vf, axis=1)
            lever = speed / speed.max() if kind == "rot" else np.ones(len(P))
            D = _unit(Vf)                                                 # the pull direction at each point
            tree = cKDTree(P)
            # (A) handles: in front of the part around them, along their own pull direction
            prot = np.zeros(len(P))
            for i, nb in enumerate(tree.query_ball_point(P, NEAR_R)):
                nb = np.asarray(nb)
                rel = P[nb] - P[i]
                lat = rel - np.outer(rel @ D[i], D[i])
                nb = nb[np.linalg.norm(lat, axis=1) <= NEAR_R]
                prot[i] = float(P[i] @ D[i] - np.median(P[nb] @ D[i])) if len(nb) >= 5 else 0.0
            H = np.flatnonzero((prot > PROT_MIN) & (lever >= MIN_LEVER))
            if len(H):
                th = cKDTree(P[H])
                lab = -np.ones(len(H), int)
                for s in range(len(H)):                                   # connected components, radius CLUSTER_R
                    if lab[s] >= 0:
                        continue
                    lab[s], stack = s, [s]
                    while stack:
                        for q in th.query_ball_point(P[H][stack.pop()], CLUSTER_R):
                            if lab[q] < 0:
                                lab[q] = s
                                stack.append(q)
                for c in np.unique(lab):
                    idx = H[lab == c]
                    X = P[idx]
                    a = -_unit(D[idx].mean(0))
                    dirs = _plane_dirs(a)
                    ws = [_width(X, d) for d in dirs]
                    kk = int(np.argmin(ws))
                    if ws[kk] > MAX_W:
                        continue
                    close = dirs[kk] if len(X) >= 3 else dirs[0]
                    long_ax = np.cross(a, close)
                    ext = _width(X, long_ax)
                    centre = X.mean(0)
                    pr = float(np.clip(np.median(prot[idx]), -0.05, 0.05))
                    score = 2.0 * float(lever[idx].mean()) + 0.6 + 4.0 * pr - 4.0 * ws[kk] + GW * float(G[idx].max())
                    # a long bar: also its two thirds; a short knob with no observable thin direction: both closings
                    spots = [centre] + ([centre + long_ax * ext / 4, centre - long_ax * ext / 4] if ext > 0.12 else [])
                    for j_, p in enumerate(spots):
                        out.append((score - 0.05 * j_, "handle", (p + a * 0.01, a, close, max(ws[kk], 0.02), 0.02)))
                    if len(X) < 3:
                        out.append((score - 0.1, "handle", (centre + a * 0.01, a, np.cross(a, close), 0.02, 0.02)))
            # (B) edge pinch at the far edge, across the panel along the pull
            if kind == "rot":
                rel = P - pivot
                radial = rel - np.outer(rel @ axis, axis)
                far = np.flatnonzero(lever >= np.quantile(lever, 0.9))
                order = far[np.argsort(P[far] @ axis)]
                picks = [order[int(q * (len(order) - 1))] for q in (0.5, 0.25, 0.75)] if len(order) else []
                for j_, i in enumerate(dict.fromkeys(picks)):
                    u = radial[i] - (radial[i] @ D[i]) * D[i]
                    if np.linalg.norm(u) < 1e-6:
                        continue
                    u = _unit(u)
                    p = P[i] - u * EDGE_INSET - D[i] * 0.01
                    out.append((2.0 * float(lever[i]) + 0.3 - 0.05 * j_ + GW * float(G[i]), "edge",
                                (p, -u, D[i], 0.05, 2 * EDGE_INSET)))
            else:
                d = D[0]
                up = np.array([0.0, 0.0, 1.0])
                u = up - (up @ d) * d
                if np.linalg.norm(u) > 0.3:
                    u = _unit(u)
                    h = P @ u
                    front = (P @ d >= (P @ d).max() - 0.03) if FRONT else np.ones(len(P), bool)   # the front panel only
                    top = np.flatnonzero(front & (h >= h[front].max() - 0.01))
                    lat = _unit(np.cross(u, d))
                    order = top[np.argsort(P[top] @ lat)]
                    picks = [order[int(q * (len(order) - 1))] for q in (0.5, 0.25, 0.75)] if len(order) else []
                    for j_, i in enumerate(dict.fromkeys(picks)):
                        p = P[i] - u * EDGE_INSET - d * 0.01
                        out.append((2.3 - 0.05 * j_ + GW * float(G[i]), "edge", (p, -u, d, 0.05, 2 * EDGE_INSET)))
    out.sort(key=lambda x: -x[0])
    mine: list = []
    for _s, kind, c in out:
        if all(np.linalg.norm(c[0] - r[0]) >= 0.02 or abs(float(c[1] @ r[1])) < 0.9 for _k, r in mine):
            close = c[2] - (c[2] @ c[1]) * c[1]
            mine.append((kind, (c[0], c[1], _unit(close), c[3], c[4])))
    theirs = [("policy", c) for c in fallback]
    if MERGE == "first":
        seq = mine + theirs
    else:
        seq = [x for pair in zip(mine, theirs) for x in pair] + mine[len(theirs):] + theirs[len(mine):]
    res: list = []
    for kind, c in seq:
        if len(res) >= K:
            break
        if all(np.linalg.norm(c[0] - r[0]) >= 0.02 or abs(float(c[1] @ r[1])) < 0.9 for _k, r in res):
            res.append((kind, c))
    LAST_KINDS[:] = [k for k, _c in res]
    return [c for _k, c in res]
