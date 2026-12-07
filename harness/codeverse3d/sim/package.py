"""``export_sim_package``: an articulated build (URDF + per-link meshes) → a MuJoCo package.

Layout written under ``out_dir``::

    model.xml          MJCF: bodies = URDF link frames, explicit inertials, joint dynamics,
                       convex collision pieces, mimic as joint equalities
    meshes/            <link>__v<i>.obj (visual, per material) · <link>__c<i>.obj (convex pieces)
    sim_package.json   what was decided per link (material, density, mass, pieces) and per joint

Nothing here changes the authored geometry or kinematics; it adds what a physics engine needs
and the URDF does not say.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from pydantic import BaseModel, Field

from codeverse3d.contracts.physics import PhysicsPlan
from codeverse3d.contracts.plan import ArticulatedPlan
from codeverse3d.conventions import split_instance, to_snake
from codeverse3d.sim import params as P
from codeverse3d.sim import physics as PH
from codeverse3d.sim.collision import decompose_link, whole_link_collision
from codeverse3d.sim.inertia import MassProps, link_mass
from codeverse3d.sim.mjcf import LinkAssets, SelfCollision, VisualMesh, write_mjcf
from codeverse3d.sim.urdf_out import SIM_URDF, write_sim_urdf
from codeverse3d.spatial.joints_model import Robot, fk, load_urdf

log = logging.getLogger(__name__)

MODEL_XML = "model.xml"
PACKAGE_JSON = "sim_package.json"


class LinkRecord(BaseModel):
    material: str = ""
    density: float
    mass_kg: float
    com: list[float]
    mass_approx: bool = False
    mass_source: str = "density"   # density (material x geometry) | declared (codeverse3d.sim.physics)
    collision: dict[str, int] = Field(default_factory=dict)


class JointRecord(BaseModel):
    type: str
    parent: str
    child: str
    moving_mass_kg: float
    damping: float = 0.0
    frictionloss: float = 0.0
    spring: str = "none"           # declared: none | counterbalance | return
    stiffness: float = 0.0
    mimic_of: str | None = None


class SimPackage(BaseModel):
    out_dir: str
    model_xml: str
    sim_urdf: str = ""             # the same package for URDF importers (Isaac Sim, PyBullet, SAPIEN)
    robot: str
    self_collision: SelfCollision
    free_base: bool
    links: dict[str, LinkRecord]
    joints: dict[str, JointRecord]
    notes: list[str] = Field(default_factory=list)
    mounting: str = ""             # declared mounting ("" = none declared: the object stands on the floor)
    floor_z: float = 0.0

    @classmethod
    def read(cls, out_dir: Path | str) -> SimPackage:
        return cls.model_validate_json((Path(out_dir) / PACKAGE_JSON).read_text())


def _rgba(m: trimesh.Trimesh) -> tuple[float, float, float, float]:
    try:
        vis = m.visual
        mat = getattr(vis, "material", None)
        c = getattr(mat, "baseColorFactor", None) if mat is not None else None
        if c is None and mat is not None:
            c = getattr(mat, "main_color", None)
        if c is None:
            c = getattr(vis, "main_color", None)
        arr = np.asarray(c, dtype=float).reshape(-1)
        if arr.size >= 3:
            if arr.max() > 1.0:
                arr = arr / 255.0
            a = float(arr[3]) if arr.size >= 4 else 1.0
            return (float(arr[0]), float(arr[1]), float(arr[2]), max(a, 0.05))
    except Exception:  # noqa: BLE001 — colour is cosmetic
        pass
    return (0.7, 0.7, 0.7, 1.0)


def plan_materials(plan: ArticulatedPlan | None) -> dict[str, str]:
    """snake-case part key → material text (instances inherit their base part's)."""
    if plan is None:
        return {}
    return {to_snake(p.name): p.material or "" for p in plan.parts}


def material_for(link: str, mats: dict[str, str]) -> str:
    key = to_snake(link)
    if key in mats:
        return mats[key]
    base, _ = split_instance(key)
    return mats.get(base, "")


def _declared(link: str, declared: dict) -> object | None:
    """The link's mass declaration (an instance inherits its base part's); a declared 0 is no declaration."""
    key = to_snake(link)
    d = declared.get(key)
    if d is None:
        base, _ = split_instance(key)
        d = declared.get(base)
    return d if d is not None and d.mass_kg > 0 else None


def _rescale(mp: MassProps, mass: float, mesh: trimesh.Trimesh) -> MassProps:
    """The geometry's mass distribution at the declared total: centre of mass kept, inertia scaled.  A link
    whose geometry gave no mass takes its bounding box's inertia."""
    if mp.mass > 1e-9:
        return MassProps(mass=float(mass), com=mp.com, inertia=mp.inertia * (float(mass) / mp.mass), approx=mp.approx)
    ext = np.asarray(mesh.extents, dtype=float)
    inertia = np.diag([ext[1] ** 2 + ext[2] ** 2, ext[0] ** 2 + ext[2] ** 2, ext[0] ** 2 + ext[1] ** 2]) * float(mass) / 12.0
    return MassProps(mass=float(mass), com=np.asarray(mesh.bounds.mean(axis=0), dtype=float), inertia=inertia,
                     approx=True)


def _declared_dynamics(robot: Robot, assets: dict[str, LinkAssets], j, dyn: P.JointDynamics, jd,
                       moving: float, gravcomp: set[str]) -> P.JointDynamics:
    """Apply one joint's declaration: damping / friction overrides, a return spring, a counterbalance."""
    damping = jd.damping if jd.damping is not None else dyn.damping
    friction = jd.friction if jd.friction is not None else dyn.frictionloss
    stiffness, springref = 0.0, 0.0
    group = [n for n in _subtree(robot, j.child) if n in assets]
    if jd.spring == "counterbalance":
        gravcomp.update(group)
    elif jd.spring == "return" and j.type in ("revolute", "prismatic"):
        lo, hi = float(j.lower or 0.0), float(j.upper or 0.0)
        rest = min(max(0.0, lo), hi)
        stroke = max(abs(hi - rest), abs(lo - rest))
        stiffness = PH.return_stiffness(j.type, moving, _com_lever(robot, assets, j, group), stroke)
        springref = rest
    return P.JointDynamics(damping=damping, frictionloss=friction, armature=dyn.armature, stiffness=stiffness,
                           springref=springref)


def _com_lever(robot: Robot, assets: dict[str, LinkAssets], j, group: list[str]) -> float:
    """Distance from the moving group's centre of mass to the joint axis, at rest."""
    T = fk(robot, {})
    m, c = 0.0, np.zeros(3)
    for n in group:
        mp = assets[n].mass
        c += mp.mass * (T[n][:3, :3] @ mp.com + T[n][:3, 3])
        m += mp.mass
    if m <= 0:
        return 0.0
    c /= m
    Tj = T[j.parent] @ j.origin
    a = Tj[:3, :3] @ np.asarray(j.axis, dtype=float)
    a /= np.linalg.norm(a) or 1.0
    r = c - Tj[:3, 3]
    return float(np.linalg.norm(r - a * float(r @ a)))


def _subtree(robot: Robot, link: str) -> list[str]:
    out, stack = [link], [link]
    while stack:
        for j in robot.child_joints(stack.pop()):
            out.append(j.child)
            stack.append(j.child)
    return out


def _export_obj(m: trimesh.Trimesh, path: Path) -> None:
    trimesh.Trimesh(np.asarray(m.vertices), np.asarray(m.faces), process=False).export(path)


def export_sim_package(urdf_path: Path | str, out_dir: Path | str, *, meshes_dir: Path | str | None = None,
                       plan: ArticulatedPlan | None = None,
                       self_collision: SelfCollision = SelfCollision.ADJACENT, free_base: bool = False,
                       decompose: bool = True, cache_dir: Path | None = None,
                       collision: str = "pieces", mass_model: str = "shell",
                       physics: PhysicsPlan | None = None) -> SimPackage:
    """``collision``: ``pieces`` (default: one convex hull per primitive the script built) or, for the
    ablation, ``link_hull`` / ``coacd_link`` (:func:`codeverse3d.sim.collision.whole_link_collision`).
    ``mass_model``: ``shell`` (default: thin-walled materials are shells, params.SHELL_WALL_M) or ``solid``
    (every watertight piece is solid — evaluator v3 and earlier).  ``physics``: the generator's declared
    properties (codeverse3d.sim.physics) — a declared mass replaces the density estimate, springs and
    mounting are applied."""
    urdf_path, out = Path(urdf_path), Path(out_dir)
    robot = load_urdf(urdf_path, Path(meshes_dir) if meshes_dir else urdf_path.parent / "meshes")
    mdir = out / "meshes"
    import shutil
    shutil.rmtree(mdir, ignore_errors=True)
    mdir.mkdir(parents=True, exist_ok=True)
    mats = plan_materials(plan)
    declared = PH.part_masses(physics)
    jdecl = PH.joint_physics(physics)
    notes: list[str] = []
    if plan is None:
        notes.append(f"no plan: every link at the default density {P.DEFAULT_DENSITY:g} kg/m^3")

    assets: dict[str, LinkAssets] = {}
    links: dict[str, LinkRecord] = {}
    for name, link in robot.links.items():
        if link.mesh is None:
            continue
        material = material_for(name, mats)
        rho = P.density_for(material)
        lc = (decompose_link(name, link.mesh, decompose=decompose, cache_dir=cache_dir) if collision == "pieces"
              else whole_link_collision(name, link.mesh, collision, cache_dir=cache_dir))
        mp = link_mass(lc.solids, lc.loose, link.mesh, rho,
                       wall=P.shell_wall_for(material) if mass_model == "shell" else None)
        decl = _declared(name, declared)
        source = "density"
        if decl is not None:
            mp, source = _rescale(mp, decl.mass_kg, link.mesh), "declared"
        visuals: list[VisualMesh] = []
        for i, sub in enumerate(link.submeshes or [link.mesh]):
            f = f"{name}__v{i}.obj"
            _export_obj(sub, mdir / f)
            visuals.append(VisualMesh(file=f, rgba=_rgba(sub)))
        cols: list[str] = []
        for i, piece in enumerate(lc.pieces):
            f = f"{name}__c{i}.obj"
            _export_obj(piece.mesh, mdir / f)
            cols.append(f)
        assets[name] = LinkAssets(visuals=visuals, collisions=cols, mass=mp)
        links[name] = LinkRecord(material=material, density=rho, mass_kg=round(mp.mass, 6),
                                 com=[round(float(c), 6) for c in mp.com], mass_approx=mp.approx,
                                 mass_source=source, collision=lc.summary())
        if lc.n_dropped:
            notes.append(f"{name}: {lc.n_dropped} piece(s) left out of collision (debris or over the "
                         f"{P.MAX_PIECES_PER_LINK}-piece cap)")

    dynamics: dict[str, P.JointDynamics] = {}
    joints: dict[str, JointRecord] = {}
    gravcomp: set[str] = set()
    for j in robot.joints.values():
        moving = sum(assets[n].mass.mass for n in _subtree(robot, j.child) if n in assets)
        rec = JointRecord(type=j.type, parent=j.parent, child=j.child, moving_mass_kg=round(moving, 6),
                          mimic_of=j.mimic.joint if j.mimic else None)
        if j.movable:
            dyn = P.dynamics_for(j.type, moving)
            jd = jdecl.get(to_snake(j.name))
            if jd is not None:
                dyn = _declared_dynamics(robot, assets, j, dyn, jd, moving, gravcomp)
                rec.spring, rec.stiffness = jd.spring, round(dyn.stiffness, 6)
            dynamics[j.name] = dyn
            rec.damping, rec.frictionloss = round(dyn.damping, 6), round(dyn.frictionloss, 6)
        joints[j.name] = rec

    floor_z = -PH.FLOOR_DROP_M.get(physics.mounting, 0.0) if physics is not None else 0.0
    xml = write_mjcf(robot, assets, meshdir="meshes", self_collision=self_collision, free_base=free_base,
                     dynamics=dynamics, floor_z=floor_z, gravcomp=gravcomp)
    (out / MODEL_XML).write_text(xml)
    (out / SIM_URDF).write_text(write_sim_urdf(robot, assets, dynamics, meshdir="meshes"))
    pkg = SimPackage(out_dir=str(out), model_xml=str(out / MODEL_XML), sim_urdf=str(out / SIM_URDF), robot=robot.name,
                     self_collision=self_collision, free_base=free_base, links=links, joints=joints, notes=notes,
                     mounting=physics.mounting if physics is not None else "", floor_z=floor_z)
    (out / PACKAGE_JSON).write_text(pkg.model_dump_json(indent=2))
    return pkg


def load_plan(run_dir: Path | str) -> ArticulatedPlan | None:
    """The run's articulated plan (``plan.json``), or None when absent / not articulated."""
    p = Path(run_dir) / "plan.json"
    if not p.is_file():
        return None
    try:
        raw: Any = json.loads(p.read_text())
        raw = raw.get("plan", raw) if isinstance(raw, dict) else raw
        return ArticulatedPlan.model_validate(raw)
    except Exception as e:  # noqa: BLE001 — an old or partial plan only costs the densities
        log.warning("plan.json in %s not readable as an ArticulatedPlan: %s", run_dir, e)
        return None
