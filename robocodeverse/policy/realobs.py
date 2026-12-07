"""Real-camera observation model (2026-10-22, real-robot hand-off): what a depth camera and its calibration do to the
ray-cast partial point cloud the policy sees in simulation, and the normals a real pipeline has to estimate itself.

    real = realobs.episode(rng)                       # one camera: its fixed calibration error, drawn per episode
    pts, owner, nrm, pick = realobs.corrupt(locs, dirs, eye, face_nrm, owner, rng, 2048, real)

The model, per frame (defaults ~ a structured-light / stereo RGB-D camera at 0.5-1.5 m):
  - depth noise along each ray, sigma = sigma0 + sigma2 * z^2 (capped at sigma_max), scaled by U(0.5, 1.5) per frame;
  - missing returns at grazing angles (|cos| below `graze` drops up to 80 % of hits) and 0-3 round holes
    (3-8 % of the object's radius: dark, shiny or occluded patches);
  - `flying` of the points thrown along their ray by up to +-5 % of the depth (mixed pixels at depth edges);
  - a rigid calibration error of the camera (a rotation of up to calib_deg about the eye, a shift of up to calib_m),
    the same for every frame of an episode: the cloud is where the camera thinks it is, the robot acts in the truth.
Normals: see DEFAULT["normals"] below (dense PCA by default, turned toward the camera).
"""
from __future__ import annotations

import numpy as np

DEFAULT = dict(sigma0=0.001, sigma2=0.004, sigma_max=0.015, graze=0.35, holes=(0, 3), hole_r=(0.03, 0.08),
               flying=0.01, calib_deg=0.5, calib_m=0.005, sigma_scale=1.0, normals="dense")
# normals (2026-10-22): "dense" = noise on every hit, PCA normals on that dense cloud, then subsample (a real pipeline
# estimates normals on the full depth image); "pca" = PCA on the 2048 subsampled points (the first model, which cost
# ~9 points even without noise); "mesh" = true face normals (ablation).  sigma_scale < 1 = a static scene averaged
# over several frames before the single observation (the one-shot executor needs only that one).


def _rotvec(v: np.ndarray) -> np.ndarray:
    a = float(np.linalg.norm(v))
    if a < 1e-12:
        return np.eye(3)
    k = v / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def stereo_smooth(locs: np.ndarray, ray_idx: np.ndarray, dirs: np.ndarray, eye: np.ndarray, img: int, k: float):
    """2026-11-07 (real D435): a stereo camera matches over a window, so its depth is close to a median over that window.
    A part thinner than about half the window in the image merges into what is behind it (a 10 mm oven bar at 1.2 m
    vanished into the door), and silhouettes erode where the window is mostly background.  The window's physical size
    grows with distance like the pixel's, so a fixed window in pixels reproduces both effects at every distance.
    locs (M, 3) first hits of the rays ray_idx in an img x img grid (row-major, as data.camera_rays), dirs (img*img, 3),
    eye (3,), k the window in pixels of THIS grid.  Returns the moved hits and a keep mask (False: eroded away)."""
    if k <= 1 or len(locs) == 0:
        return locs, np.ones(len(locs), bool)
    from scipy.ndimage import median_filter
    t = np.linalg.norm(locs - eye, axis=1)
    D = np.full(img * img, np.inf)
    D[ray_idx] = t
    M = median_filter(D.reshape(img, img), size=max(2, int(round(k))), mode="nearest").reshape(-1)[ray_idx]
    keep = np.isfinite(M)
    new = np.asarray(eye, float) + dirs[ray_idx] * np.where(keep, M, t)[:, None]
    return new, keep


def episode(rng: np.random.Generator, **over) -> dict:
    """The noise settings plus one camera's calibration error (fixed for the episode)."""
    c = {**DEFAULT, **over}
    if float(c.get("depth_scale", 0.0)) > 0:      # 2026-11-07: a depth SCALE error per camera (the real D435 read 1.9-2.3 %
        c["scale"] = float(rng.uniform(-c["depth_scale"], c["depth_scale"]))   # too far; drawn only when asked)
    ax = rng.normal(size=3)
    c["R"] = _rotvec(ax / np.linalg.norm(ax) * np.radians(c["calib_deg"]) * rng.uniform(-1, 1))
    t = rng.normal(size=3)
    c["t"] = t / np.linalg.norm(t) * c["calib_m"] * rng.uniform(0, 1)
    return c


def pca_normals(pts: np.ndarray, eye: np.ndarray, k: int = 16) -> np.ndarray:
    sq = (pts ** 2).sum(1)
    d2 = sq[:, None] + sq[None] - 2.0 * pts @ pts.T
    nb = pts[np.argpartition(d2, k, axis=1)[:, :k]]
    nb = nb - nb.mean(axis=1, keepdims=True)
    _w, v = np.linalg.eigh(np.einsum("nki,nkj->nij", nb, nb))
    n = v[:, :, 0]
    flip = ((eye - pts) * n).sum(1) < 0
    n[flip] = -n[flip]
    return n


def dense_normals(pts: np.ndarray, eye: np.ndarray, k: int = 32) -> np.ndarray:
    try:
        from scipy.spatial import cKDTree
    except ImportError:
        return pca_normals(pts, eye, min(k, 16))
    _d, nn = cKDTree(pts).query(pts, k=k)
    nb = pts[nn]
    nb = nb - nb.mean(axis=1, keepdims=True)
    _w, v = np.linalg.eigh(np.einsum("nki,nkj->nij", nb, nb))
    n = v[:, :, 0]
    flip = ((eye - pts) * n).sum(1) < 0
    n[flip] = -n[flip]
    return n


def corrupt(locs: np.ndarray, dirs: np.ndarray, eye: np.ndarray, face_nrm: np.ndarray, owner: np.ndarray,
            rng: np.random.Generator, n_points: int, cfg: dict):
    """locs (M, 3) ray hits, dirs (M, 3) their unit ray directions, eye (3,), face_nrm (M, 3) the hit faces' normals,
    owner (M,) any per-hit label.  Returns the observed points, their owners, PCA normals and the hit index of each."""
    z = np.linalg.norm(locs - eye, axis=1)
    cos = np.abs((face_nrm * dirs).sum(1))
    g = float(cfg["graze"])
    keep = rng.random(len(locs)) >= (0.8 * np.clip((g - cos) / g, 0.0, 1.0) if g > 0 else 0.0)
    c0 = locs.mean(axis=0)
    r = float(np.linalg.norm(locs - c0, axis=1).max())
    for _ in range(int(rng.integers(cfg["holes"][0], cfg["holes"][1] + 1))):
        h = locs[rng.integers(len(locs))]
        keep &= np.linalg.norm(locs - h, axis=1) > r * rng.uniform(*cfg["hole_r"])
    if keep.sum() < 256:                                  # never hand back an empty frame
        keep[:] = True
    idx = np.flatnonzero(keep)
    if cfg.get("normals", "dense") == "dense":
        zk = z[idx]
        s = np.minimum(cfg["sigma0"] + cfg["sigma2"] * zk ** 2, cfg["sigma_max"]) * rng.uniform(0.5, 1.5) * cfg.get("sigma_scale", 1.0)
        e = rng.normal(size=len(idx)) * s
        fly = rng.random(len(idx)) < cfg["flying"]
        e[fly] += rng.uniform(-0.05, 0.05, int(fly.sum())) * zk[fly]
        sc = float(cfg.get("scale", 0.0)) + float(cfg.get("depth_bias", 0.0))   # depth_bias: a FIXED scale error, no draw
        if sc:                                     # depth scale error: farther (+) or nearer (-) along every ray
            e += sc * zk
        dense = locs[idx] + dirs[idx] * e[:, None]
        eye_seen = np.asarray(eye, dtype=float)
        if "R" in cfg:
            piv = eye_seen if cfg.get("calib_pivot", "eye") == "eye" else dense.mean(axis=0)
            dense = (dense - piv) @ cfg["R"].T + piv + cfg["t"]
            eye_seen = (eye_seen - piv) @ cfg["R"].T + piv + cfg["t"]
        nd = dense_normals(dense, eye_seen, int(cfg.get("normal_k", 32)))
        sel = rng.choice(len(idx), n_points, replace=len(idx) < n_points)
        return dense[sel], np.asarray(owner)[idx][sel], nd[sel], idx[sel]
    pick = idx[rng.choice(len(idx), n_points, replace=len(idx) < n_points)]
    s = np.minimum(cfg["sigma0"] + cfg["sigma2"] * z[pick] ** 2, cfg["sigma_max"]) * rng.uniform(0.5, 1.5) * cfg.get("sigma_scale", 1.0)
    e = rng.normal(size=len(pick)) * s
    fly = rng.random(len(pick)) < cfg["flying"]
    e[fly] += rng.uniform(-0.05, 0.05, int(fly.sum())) * z[pick][fly]
    pts = locs[pick] + dirs[pick] * e[:, None]
    eye_seen = np.asarray(eye, dtype=float)
    n_mesh = face_nrm[pick]
    if "R" in cfg:
        # calib_pivot "eye": the camera's orientation is off (the error grows with distance); "centroid": the cloud is
        # off by about the same few millimetres everywhere, as a hand-eye calibration residual is usually quoted
        piv = eye_seen if cfg.get("calib_pivot", "eye") == "eye" else pts.mean(axis=0)
        pts = (pts - piv) @ cfg["R"].T + piv + cfg["t"]
        eye_seen = (eye_seen - piv) @ cfg["R"].T + piv + cfg["t"]
        n_mesh = n_mesh @ cfg["R"].T
    if cfg.get("normals", "pca") == "mesh":               # ablation: the true face normals, turned toward the camera
        flip = ((eye_seen - pts) * n_mesh).sum(1) < 0
        n_mesh = np.where(flip[:, None], -n_mesh, n_mesh)
        return pts, np.asarray(owner)[pick], n_mesh, pick
    return pts, np.asarray(owner)[pick], pca_normals(pts, eye_seen), pick
