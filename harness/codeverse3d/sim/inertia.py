"""Mass properties of one link from its pieces (LINK frame).

Watertight pieces contribute their exact solid mass properties at the link's density; a
non-watertight piece contributes its convex hull's (an over-estimate, flagged).  A thin-walled material
(``wall``, params.shell_wall_for) caps each piece at density x area x wall — a sheet-steel carcass is a
shell, not a block — with its inertia scaled by the same factor.  Pieces are
summed with the parallel-axis theorem.  Overlapping pieces (a knob sunk 2 mm into a panel)
double-count their overlap — millimetres of material, not a modelling concern.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import trimesh

from codeverse3d.sim import params as P


@dataclass
class MassProps:
    mass: float
    com: np.ndarray       # (3,) LINK frame
    inertia: np.ndarray   # (3, 3) about the COM, LINK-frame axes
    approx: bool = False  # some volume came from a hull or a bounding box

    def fullinertia(self) -> tuple[float, float, float, float, float, float]:
        """MuJoCo's ``fullinertia`` order: ixx iyy izz ixy ixz iyz."""
        i = self.inertia
        return (float(i[0, 0]), float(i[1, 1]), float(i[2, 2]), float(i[0, 1]), float(i[0, 2]), float(i[1, 2]))


def _solid(m: trimesh.Trimesh, density: float) -> tuple[float, np.ndarray, np.ndarray]:
    mp = m.mass_properties  # unit density
    vol = float(mp["volume"])
    return density * vol, np.asarray(mp["center_mass"], dtype=float), density * np.asarray(mp["inertia"], dtype=float)


def _capped(m: trimesh.Trimesh, density: float, wall: float | None) -> tuple[float, np.ndarray, np.ndarray]:
    mass, com, inertia = _solid(m, density)
    if wall is not None and mass > 0:
        shell = density * float(m.area) * wall
        if shell < mass:
            k = shell / mass
            mass, inertia = shell, inertia * k
    return mass, com, inertia


def link_mass(solids: list[trimesh.Trimesh], loose: list[trimesh.Trimesh], fallback: trimesh.Trimesh | None,
              density: float, wall: float | None = None) -> MassProps:
    parts: list[tuple[float, np.ndarray, np.ndarray]] = []
    approx = False
    for s in solids:
        m, c, inertia = _capped(s, density, wall)
        if m > 0:
            parts.append((m, c, inertia))
    for lo in loose:
        try:
            h = lo.convex_hull
        except Exception:  # noqa: BLE001
            continue
        if float(h.volume) > 1e-12:
            parts.append(_capped(h, density, wall))
            approx = True
    if not parts and fallback is not None:
        parts.append(_capped(fallback.bounding_box, density, wall))
        approx = True
    if not parts:
        return MassProps(P.MIN_LINK_MASS_KG, np.zeros(3), np.eye(3) * P.MIN_PRINCIPAL_INERTIA, approx=True)
    M = sum(m for m, _, _ in parts)
    com = sum(m * c for m, c, _ in parts) / M
    inertia = np.zeros((3, 3))
    for m, c, i_c in parts:
        d = c - com
        inertia += i_c + m * (float(d @ d) * np.eye(3) - np.outer(d, d))
    inertia = 0.5 * (inertia + inertia.T)
    # keep it positive definite: thin plates and rods are legal but numerically marginal
    w, V = np.linalg.eigh(inertia)
    w = np.maximum(w, P.MIN_PRINCIPAL_INERTIA)
    # a physical body satisfies the triangle inequality on its principal moments; a thin plate sits
    # ON it (Izz = Ixx + Iyy) and the floor above can push it over — MuJoCo then refuses the model
    for k in range(3):
        others = w[(k + 1) % 3] + w[(k + 2) % 3]
        if w[k] > others * (1.0 - 1e-6):
            w[k] = others * (1.0 - 1e-6)
    inertia = V @ np.diag(w) @ V.T
    if M < P.MIN_LINK_MASS_KG:
        inertia *= P.MIN_LINK_MASS_KG / M
        M = P.MIN_LINK_MASS_KG
    return MassProps(float(M), np.asarray(com, dtype=float), inertia, approx=approx)
