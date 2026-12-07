"""Collision geometry from the program's own structure.

A physics engine collides a mesh geom as its convex hull.  Handing it a whole link makes a
cabinet a solid block: on the 62 recorded ``articulated_v2`` deliverables (2026-10-02 probe)
54 started with links more than 10 mm inside each other and 1 of 62 could move every joint
through its range.  A scripted link is not an arbitrary mesh, though — it is the union of the
primitives the script created (a carcass of 27 boxes, a drawer of 16), each one watertight and
nearly always convex.  So the collision model is one convex hull per piece, and decomposition
(CoACD) is spent only on the few pieces that are themselves clearly non-convex (a bent handle,
a lathe profile), measured by hull volume over piece volume.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import trimesh

from codeverse3d.sim import params as P
from codeverse3d.spatial.joints_collide import oriented_islands

log = logging.getLogger(__name__)


@dataclass
class Piece:
    mesh: trimesh.Trimesh  # convex, LINK frame
    source: str            # "hull" | "coacd" | "obb"
    island: int


@dataclass
class LinkCollision:
    link: str
    pieces: list[Piece] = field(default_factory=list)
    solids: list[trimesh.Trimesh] = field(default_factory=list)  # watertight islands, outward (mass)
    loose: list[trimesh.Trimesh] = field(default_factory=list)   # non-watertight islands (mass via hull)
    n_islands: int = 0
    n_decomposed: int = 0
    n_obb: int = 0
    n_dropped: int = 0
    n_decompose_failed: int = 0  # non-convex pieces that kept their plain hull (coacd crashed / timed out)

    def summary(self) -> dict[str, int]:
        return {"islands": self.n_islands, "pieces": len(self.pieces), "decomposed": self.n_decomposed,
                "decompose_failed": self.n_decompose_failed, "obb": self.n_obb, "dropped": self.n_dropped}


def _obb(isl: trimesh.Trimesh) -> trimesh.Trimesh:
    """A flat or degenerate piece as an oriented box at least MIN_THICKNESS_M thick."""
    ob = isl.bounding_box_oriented
    ext = np.maximum(np.asarray(ob.primitive.extents, dtype=float), P.MIN_THICKNESS_M)
    return trimesh.creation.box(extents=ext, transform=np.asarray(ob.primitive.transform, dtype=float))


def _coacd(isl: trimesh.Trimesh, cache_dir: Path | None) -> list[trimesh.Trimesh] | None:
    """CoACD on one piece in a child process (:mod:`codeverse3d.sim._coacd_child` — CoACD can abort
    its process on some inputs, a C++ assertion seen 2026-10-02, the reason the connectivity gate's
    Embree query has a process boundary too, D64), cached by geometry hash.  None when coacd is not
    installed, crashed, or ran past COACD_TIMEOUT_S — the caller then keeps the piece's hull."""
    import importlib.util
    import os
    import shutil
    import subprocess
    import sys
    import tempfile

    if importlib.util.find_spec("coacd") is None:
        return None
    key = hashlib.sha1(np.ascontiguousarray(isl.vertices, dtype=np.float64).tobytes()
                       + np.ascontiguousarray(isl.faces, dtype=np.int64).tobytes()
                       + f"{P.COACD_THRESHOLD}:{P.COACD_MAX_HULLS}".encode()).hexdigest()
    cached = cache_dir / f"{key}.npz" if cache_dir is not None else None
    if cached is None or not cached.is_file():
        with tempfile.TemporaryDirectory(prefix="c3d_coacd_") as td:
            src, dst = Path(td) / "in.npz", Path(td) / "out.npz"
            np.savez(src, v=np.asarray(isl.vertices, dtype=np.float64), f=np.asarray(isl.faces, dtype=np.int64))
            try:
                rc = subprocess.run([sys.executable, "-m", "codeverse3d.sim._coacd_child", str(src), str(dst)],
                                    capture_output=True, timeout=P.COACD_TIMEOUT_S).returncode
            except subprocess.TimeoutExpired:
                rc = "timeout"
            if rc != 0 or not dst.is_file():
                log.warning("coacd failed on a %d-face piece (%s): keeping its hull", len(isl.faces), rc)
                return None
            if cached is None:
                z = np.load(dst)
                return [trimesh.Trimesh(z[f"v{i}"], z[f"f{i}"], process=False) for i in range(int(z["n"]))]
            cached.parent.mkdir(parents=True, exist_ok=True)
            # TMPDIR may be on another filesystem than the cache: a bare rename raised EXDEV and the evaluator
            # scored the asset as unbuilt (2026-10-14).  Copy next to the cache, then rename atomically there.
            part = cached.with_name(f"{cached.name}.{os.getpid()}.part")
            shutil.copyfile(dst, part)
            os.replace(part, cached)
    z = np.load(cached)
    return [trimesh.Trimesh(z[f"v{i}"], z[f"f{i}"], process=False) for i in range(int(z["n"]))]


def whole_link_collision(name: str, mesh: trimesh.Trimesh, mode: str, cache_dir: Path | None = None) -> LinkCollision:
    """The ablation baselines for :func:`decompose_link`: ``link_hull`` is one convex hull per link
    (what a URDF → MuJoCo conversion collides by default); ``coacd_link`` is CoACD on the whole link
    (a generic decomposition that does not know the program built it from primitives)."""
    out = LinkCollision(link=name)
    islands = oriented_islands(mesh)
    out.n_islands = len(islands)
    for isl in islands:
        (out.solids if isl.is_watertight and float(isl.volume) > 0 else out.loose).append(isl)
    if mode == "coacd_link":
        parts = _coacd(mesh, cache_dir)
        if parts:
            out.pieces = [Piece(p, "coacd", -1) for p in parts]
            out.n_decomposed = 1
            return out
        out.n_decompose_failed = 1
    try:
        h = mesh.convex_hull
        out.pieces = [Piece(h if float(h.volume) > 1e-12 else _obb(mesh), "hull", -1)]
    except Exception:  # noqa: BLE001
        out.pieces = [Piece(_obb(mesh), "obb", -1)]
    return out


def decompose_link(name: str, mesh: trimesh.Trimesh, *, decompose: bool = True,
                   cache_dir: Path | None = None) -> LinkCollision:
    """Convex collision pieces for one link mesh (LINK frame, vertices already merged)."""
    out = LinkCollision(link=name)
    islands = oriented_islands(mesh)
    out.n_islands = len(islands)
    pieces: list[tuple[float, Piece]] = []
    for k, isl in enumerate(islands):
        if len(isl.vertices) < 4:
            out.n_dropped += 1
            continue
        watertight = bool(isl.is_watertight) and float(isl.volume) > 0
        (out.solids if watertight else out.loose).append(isl)
        try:
            hull = isl.convex_hull
            hv = float(hull.volume)
        except Exception:  # noqa: BLE001 — qhull refuses a flat piece
            hull, hv = None, 0.0
        if hull is None or hv < 1e-12:
            box = _obb(isl)
            out.n_obb += 1
            pieces.append((float(box.volume), Piece(box, "obb", k)))
            continue
        if hv < P.MIN_PIECE_VOLUME_M3:
            out.n_dropped += 1
            continue
        nonconvex = (watertight and hv / float(isl.volume) > P.NONCONVEX_RATIO
                     and float(np.max(isl.extents)) >= P.DECOMPOSE_MIN_EXTENT_M)
        if decompose and nonconvex:
            parts = _coacd(isl, cache_dir)
            if parts:
                out.n_decomposed += 1
                for p in parts:
                    pieces.append((float(abs(p.volume)), Piece(p, "coacd", k)))
                continue
            out.n_decompose_failed += 1
        pieces.append((hv, Piece(hull, "hull", k)))
    if len(pieces) > P.MAX_PIECES_PER_LINK:
        pieces.sort(key=lambda vp: -vp[0])
        out.n_dropped += len(pieces) - P.MAX_PIECES_PER_LINK
        pieces = pieces[: P.MAX_PIECES_PER_LINK]
    out.pieces = [p for _, p in pieces]
    if not out.pieces:  # nothing usable: the link's own hull (or box) so it still has a body
        try:
            h = mesh.convex_hull
            out.pieces = [Piece(h if float(h.volume) > 1e-12 else _obb(mesh), "hull", -1)]
        except Exception:  # noqa: BLE001
            out.pieces = [Piece(_obb(mesh), "obb", -1)]
    return out
