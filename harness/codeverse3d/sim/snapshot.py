"""Picture a MuJoCo state with the harness's own renderer.

MuJoCo's offscreen GL needs EGL/OSMesa, which a shared or headless box may not offer; the
harness already renders GLBs in headless Chrome (GPU or SwiftShader).  So a state is turned
into a GLB — every visual geom and every primitive (the gripper) at its simulated pose, in
the canonical Y-up frame — and rendered through :func:`codeverse3d.spatial.render.render_glb`.
Used to debug grasps and to draw interaction filmstrips.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import trimesh

from codeverse3d.contracts.artifacts import RenderSet
from codeverse3d.conventions import ViewPreset
from codeverse3d.sim.mjcf import COLLISION_GROUP
from codeverse3d.spatial.joints_export import ZUP_TO_YUP


def _mj():
    import mujoco

    return mujoco


def state_scene(m, d, *, collision: bool = False) -> trimesh.Scene:
    """The simulated state as a trimesh Scene (Y-up).  ``collision`` adds the convex pieces."""
    mj = _mj()
    scene = trimesh.Scene()
    for g in range(m.ngeom):
        grp = int(m.geom_group[g])
        if grp == COLLISION_GROUP and not collision:
            continue
        gtype = int(m.geom_type[g])
        size = np.asarray(m.geom_size[g], dtype=float)
        if gtype == int(mj.mjtGeom.mjGEOM_MESH):
            mid = int(m.geom_dataid[g])
            va, vn = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
            fa, fn = int(m.mesh_faceadr[mid]), int(m.mesh_facenum[mid])
            mesh = trimesh.Trimesh(np.asarray(m.mesh_vert[va:va + vn]), np.asarray(m.mesh_face[fa:fa + fn]), process=False)
        elif gtype == int(mj.mjtGeom.mjGEOM_BOX):
            mesh = trimesh.creation.box(extents=2 * size)
        elif gtype == int(mj.mjtGeom.mjGEOM_SPHERE):
            mesh = trimesh.creation.icosphere(radius=size[0], subdivisions=2)
        elif gtype == int(mj.mjtGeom.mjGEOM_CYLINDER):
            mesh = trimesh.creation.cylinder(radius=size[0], height=2 * size[1])
        elif gtype == int(mj.mjtGeom.mjGEOM_CAPSULE):
            mesh = trimesh.creation.capsule(radius=size[0], height=2 * size[1])
        else:  # planes (the floor) and anything exotic: not pictured
            continue
        T = np.eye(4)
        T[:3, :3] = np.asarray(d.geom_xmat[g]).reshape(3, 3)
        T[:3, 3] = np.asarray(d.geom_xpos[g])
        mesh.apply_transform(ZUP_TO_YUP @ T)
        rgba = np.clip(np.asarray(m.geom_rgba[g], dtype=float), 0, 1)
        mesh.visual.face_colors = (rgba * 255).astype(np.uint8)
        name = _mj().mj_id2name(m, _mj().mjtObj.mjOBJ_GEOM, g) or f"geom{g}"
        scene.add_geometry(mesh, node_name=name, geom_name=name)
    return scene


def render_state(m, d, out_dir: Path | str, *, views: Sequence[ViewPreset] | None = None,
                 collision: bool = False, size: int = 512) -> RenderSet:
    from codeverse3d.spatial.render import render_glb

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    glb = out / "state.glb"
    state_scene(m, d, collision=collision).export(glb)
    views = views or (ViewPreset("front_right_high", 35.0, 25.0), ViewPreset("front_left_high", 325.0, 25.0),
                      ViewPreset("top", 0.0, 80.0), ViewPreset("right", 90.0, 10.0))
    return render_glb(glb, out, views=list(views), width=size, height=size, sheet=True, use_cache=False)
