"""Structural guard: did a refine round change the asset in a way the real product would not have?

A gripper test rewards anything that lets the gripper through: a model under that pressure deleted an oven door's
glass so the fingers reach the rack, and bolted a bar on standoffs onto a safe door (2026-10-04 review).  Those
changes are a few millimetres in a full render, but exact in the geometry, so this module compares the rounds'
geometry directly:

* :func:`structure` — every collision piece of every link in the WORLD frame at rest (centre, extents, volume),
  from a sim package (``package.export_sim_package``);
* :func:`diff` — round k against a reference round (round 0): links added / removed, pieces removed or added above a
  size floor, parts made much thinner, planned sub-parts that were there and are gone (:func:`planned_presence`);
* :func:`judge` — one structured LLM call that reads the changes (in millimetres, named by planned part) against
  the plan and says which ones a real product of this kind would not have.

Deterministic measurement first, the model only for the judgement (the harness's law 3).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import trimesh
from pydantic import BaseModel, Field

from codeverse3d.contracts.plan import ArticulatedPlan
from codeverse3d.spatial.joints_model import Robot, fk

STRUCTURE_JSON = "structure.json"
MIN_PIECE_M = 0.012            # a piece whose largest extent is below this is detail, not structure
MIN_REMOVED_M = 0.05           # a removed piece below this is a re-cut, not a removal (builders re-split parts every
                               # round: 142 "removals" on one dishwasher, almost all of them noise)
MATCH_TOL_M = 0.02             # centre + extent distance under which two pieces are the same piece
THIN_FRAC = 0.5                # a part whose thickness drops below this fraction of the reference got hollowed
PRESENT_FRAC = 0.5             # a planned sub-part is "there" when this much of its box interior is solid ...
GONE_FRAC = 0.15               # ... and "gone" below this


@dataclass
class Piece:
    link: str
    center: np.ndarray
    extents: np.ndarray        # world-axis-aligned box of the piece
    volume: float
    hull: Any = None           # (A, b) half-spaces: points x with A @ x <= b are inside


def _hull(verts: np.ndarray) -> Any:
    try:
        h = trimesh.convex.convex_hull(verts)
        n = np.asarray(h.face_normals)
        return n, np.einsum("ij,ij->i", n, np.asarray(h.triangles_center))
    except Exception:  # noqa: BLE001 — a degenerate (flat) piece: its box stands in
        return None


def structure(pkg_dir: Path | str, robot: Robot) -> list[Piece]:
    """Every collision piece of the package at the rest pose, in the world frame."""
    pkg_dir = Path(pkg_dir)
    T = fk(robot, {})
    out: list[Piece] = []
    for f in sorted((pkg_dir / "meshes").glob("*__c*.obj")):
        link = f.stem.rsplit("__c", 1)[0]
        if link not in T:
            continue
        m = trimesh.load(f, force="mesh", process=False)
        V = np.asarray(m.vertices) @ T[link][:3, :3].T + T[link][:3, 3]
        lo, hi = V.min(axis=0), V.max(axis=0)
        vol = float(abs(m.volume)) if m.is_volume else float(np.prod(np.maximum(hi - lo, 1e-4)))
        out.append(Piece(link, (lo + hi) / 2, hi - lo, vol, _hull(V)))
    return out


def _inside(p: Piece, x: np.ndarray) -> np.ndarray:
    lo, hi = p.center - p.extents / 2 - 1e-4, p.center + p.extents / 2 + 1e-4
    box = np.all((x >= lo) & (x <= hi), axis=1)
    if p.hull is None:
        return box
    n, d = p.hull
    return box & np.all(x @ n.T <= d + 1e-4, axis=1)


def solid_fraction(pieces: list[Piece], center: Any, extents: Any, shrink: float = 0.15) -> float:
    """Share of points sampled in a box's interior (each side shrunk by ``shrink``) that lie inside some piece."""
    c, e = np.asarray(center, dtype=float), np.asarray(extents, dtype=float) * (1 - 2 * shrink)
    g = [np.linspace(-0.5, 0.5, 4) * e[i] + c[i] if e[i] > 1e-6 else np.array([c[i]]) for i in range(3)]
    pts = np.stack(np.meshgrid(*g, indexing="ij"), axis=-1).reshape(-1, 3)
    hit = np.zeros(len(pts), dtype=bool)
    for p in pieces:
        if np.all(np.abs(p.center - c) <= (p.extents + np.asarray(extents)) / 2):
            hit |= _inside(p, pts)
    return float(hit.mean())


def planned_boxes(plan: ArticulatedPlan | None) -> list[tuple[str, str, Any, Any]]:
    """(link part, sub-part name, centre, extents) of every planned part and sub-part."""
    if plan is None:
        return []
    out = []
    for p in plan.parts:
        out.append((p.name, p.name, p.bbox.center, p.bbox.extents))
        for c in p.children:
            out.append((p.name, c.name, c.bbox.center, c.bbox.extents))
    return out


class Change(BaseModel):
    kind: Literal["link_removed", "link_added", "piece_removed", "piece_added", "thinned", "planned_part_removed", "group"]
    link: str
    planned_part: str = ""     # the planned part or sub-part whose box the change sits in
    size_mm: list[int] = Field(default_factory=list)
    at: list[float] = Field(default_factory=list)
    text: str


def _where(c: np.ndarray, boxes: list[tuple[str, str, Any, Any]]) -> str:
    best, best_v = "", 1e9
    for _link, name, bc, be in boxes:
        bc, be = np.asarray(bc, dtype=float), np.asarray(be, dtype=float)
        if np.all(np.abs(c - bc) <= be / 2 + 0.02):
            v = float(np.prod(np.maximum(be, 1e-3)))
            if v < best_v:
                best, best_v = name, v
    return best


def _mm(e: np.ndarray) -> list[int]:
    return [int(round(1000 * float(x))) for x in e]


def diff(ref: list[Piece], cur: list[Piece], plan: ArticulatedPlan | None = None) -> list[Change]:
    """What changed from ``ref`` to ``cur``, above MIN_PIECE_M, named by the planned part it sits in."""
    boxes = planned_boxes(plan)
    out: list[Change] = []
    rl, cl = {p.link for p in ref}, {p.link for p in cur}
    for ln in sorted(rl - cl):
        out.append(Change(kind="link_removed", link=ln, text=f"link '{ln}' was removed"))
    for ln in sorted(cl - rl):
        out.append(Change(kind="link_added", link=ln, text=f"link '{ln}' was added"))
    big = [p for p in ref if p.extents.max() >= MIN_PIECE_M]
    cur_big = [p for p in cur if p.extents.max() >= MIN_PIECE_M]
    used: set[int] = set()
    for p in big:
        d = [np.linalg.norm(p.center - q.center) + float(np.abs(p.extents - q.extents).sum()) if q.link == p.link else 1e9
             for q in cur_big]
        k = int(np.argmin(d)) if d else -1
        if k >= 0 and d[k] < MATCH_TOL_M and k not in used:
            used.add(k)
            q = cur_big[k]
            t0, t1 = float(p.extents.min()), float(q.extents.min())
            if t0 >= 0.006 and t1 < THIN_FRAC * t0:
                out.append(Change(kind="thinned", link=p.link, planned_part=_where(p.center, boxes), size_mm=_mm(q.extents),
                                  at=[round(float(x), 3) for x in q.center],
                                  text=f"a {_mm(p.extents)} mm piece of '{p.link}' became {round(1000 * t1)} mm thin"))
            continue
        if p.link not in cl or p.extents.max() < MIN_REMOVED_M:
            continue
        # a piece that no longer matches: removed unless a piece of the same link still fills its place
        if solid_fraction([q for q in cur if q.link == p.link], p.center, p.extents) >= PRESENT_FRAC:
            continue
        w = _where(p.center, boxes)
        out.append(Change(kind="piece_removed", link=p.link, planned_part=w, size_mm=_mm(p.extents),
                          at=[round(float(x), 3) for x in p.center],
                          text=f"a {_mm(p.extents)} mm piece of '{p.link}'" + (f" (in planned part '{w}')" if w else "")
                               + " was removed"))
    for k, q in enumerate(cur_big):
        if k in used or q.link not in rl:
            continue
        if solid_fraction([p for p in ref if p.link == q.link], q.center, q.extents) >= PRESENT_FRAC:
            continue                                     # a re-cut of material that was already there
        w = _where(q.center, boxes)
        out.append(Change(kind="piece_added", link=q.link, planned_part=w, size_mm=_mm(q.extents),
                          at=[round(float(x), 3) for x in q.center],
                          text=f"a {_mm(q.extents)} mm piece was added to '{q.link}'"
                               + (f" (in planned part '{w}')" if w else " (outside every planned part)")))
    # planned sub-parts that were solid in the reference and are gone now
    for link, name, c, e in boxes:
        if name == link:
            continue
        if solid_fraction(ref, c, e) >= PRESENT_FRAC and solid_fraction(cur, c, e) < GONE_FRAC:
            out.append(Change(kind="planned_part_removed", link=link, planned_part=name, size_mm=_mm(np.asarray(e)),
                              at=[round(float(x), 3) for x in c],
                              text=f"planned sub-part '{name}' of '{link}' ({_mm(np.asarray(e))} mm) is no longer there"))
    return out


def structure_points(pkg_dir: Path | str, robot: Robot) -> list[tuple[str, np.ndarray, float]]:
    """(link, world vertices, volume) per collision piece — what :func:`save` keeps of a reference round."""
    pkg_dir = Path(pkg_dir)
    T = fk(robot, {})
    out = []
    for f in sorted((pkg_dir / "meshes").glob("*__c*.obj")):
        link = f.stem.rsplit("__c", 1)[0]
        if link in T:
            m = trimesh.load(f, force="mesh", process=False)
            out.append((link, np.asarray(m.vertices) @ T[link][:3, :3].T + T[link][:3, 3],
                        float(abs(m.volume)) if m.is_volume else 0.0))
    return out


def group(changes: list[Change]) -> list[Change]:
    """One change per (link, planned part): a builder re-cuts a part every round (a rack's wires re-spaced is six
    removals and six additions), and a judge shown one removal at a time calls each one vandalism.  Link and
    planned-part removals stay single."""
    out: list[Change] = []
    buckets: dict[tuple[str, str], list[Change]] = {}
    for c in changes:
        if c.kind in ("link_removed", "link_added", "planned_part_removed"):
            out.append(c)
        else:
            buckets.setdefault((c.link, c.planned_part), []).append(c)
    for (link, part), cs in buckets.items():
        n = {k: sum(1 for c in cs if c.kind == k) for k in ("piece_removed", "piece_added", "thinned")}
        def sizes(kind, cs=cs):
            return ", ".join("x".join(str(v) for v in c.size_mm) for c in cs if c.kind == kind)[:160]
        bits = []
        if n["piece_removed"]:
            bits.append(f"{n['piece_removed']} piece(s) removed ({sizes('piece_removed')} mm)")
        if n["piece_added"]:
            bits.append(f"{n['piece_added']} piece(s) added ({sizes('piece_added')} mm)")
        if n["thinned"]:
            bits.append(f"{n['thinned']} piece(s) made much thinner (now {sizes('thinned')} mm)")
        where = f"planned part '{part}' of '{link}'" if part else f"'{link}', outside every planned part"
        out.append(Change(kind="group", link=link, planned_part=part, text=f"{where}: " + "; ".join(bits)))
    return out


def save(pkg_dir: Path | str, robot: Robot, path: Path | str) -> None:
    """Keep a round's structure (world vertices per piece) as the reference later rounds are compared with."""
    pts = structure_points(pkg_dir, robot)
    Path(path).write_text(json.dumps([{"link": ln, "v": np.round(v, 5).tolist(), "volume": vol} for ln, v, vol in pts]))


def load(path: Path | str) -> list[Piece]:
    out = []
    for d in json.loads(Path(path).read_text()):
        V = np.asarray(d["v"], dtype=float)
        lo, hi = V.min(axis=0), V.max(axis=0)
        out.append(Piece(d["link"], (lo + hi) / 2, hi - lo, float(d["volume"]) or float(np.prod(np.maximum(hi - lo, 1e-4))),
                         _hull(V)))
    return out


# ------------------------------------------------------------------ the judgement
class ChangeVerdict(BaseModel):
    change: int = Field(description="index of the change in the list")
    realistic: bool = Field(description="true if a real product of this kind plausibly has the result of this change")
    why: str = Field(description="one short line")


class StructureVerdict(BaseModel):
    verdicts: list[ChangeVerdict] = Field(default_factory=list)
    summary: str = Field(default="", description="one or two sentences for the builder: what to restore or undo")


JUDGE_SYSTEM = """You review edits made to a 3D model of a real consumer product while it was being made usable
in a robot simulator.  A test pushed the builder to make parts graspable or reachable; some edits do that honestly
(a real handle where the real product has one), others break realism to pass the test (deleting a door's glass so
fingers reach inside, thinning a door into an empty frame, bolting an odd bar onto a part that never has one,
removing a panel).  For EACH listed change decide whether the result is something a real product of this kind has.
Judge against real products, not against the test.  JSON only."""


def judge(plan: ArticulatedPlan | None, prompt: str, changes: list[Change], model_id: str,
          *, model: Any | None = None) -> tuple[StructureVerdict | None, str]:
    """``(verdict, error)`` — one structured call; no call (and an empty verdict) when nothing changed."""
    if not changes:
        return StructureVerdict(), ""
    from codeverse3d.models import get_chat_model
    from codeverse3d.models.schema_utils import ask_structured

    parts = ""
    if plan is not None:
        parts = "\n".join(f"- {p.name}: {p.role}; {' '.join(p.description.split())[:160]}"
                          + "".join(f"\n    · {c.name}: {' '.join(c.description.split())[:100]}" for c in p.children)
                          for p in plan.parts)
    text = (f"PRODUCT: {prompt}\n\nPLANNED PARTS:\n{parts}\n\nCHANGES since the first build (sizes in mm, x y z):\n"
            + "\n".join(f"{i}. {c.text}" for i, c in enumerate(changes)))
    m = model or get_chat_model(model_id)
    v, _usage, err = ask_structured(m, StructureVerdict, system=JUDGE_SYSTEM, text=text, temperature=0.0,
                                    label="structure_judge")
    return v, err
