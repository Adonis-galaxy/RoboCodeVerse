"""Ask the generator for an asset's physical properties, and turn them into simulator settings.

One structured call per plan (:func:`declare_physics`) → :class:`~codeverse3d.contracts.physics.PhysicsPlan`
(saved as ``physics.json`` next to ``plan.json``).  ``package.export_sim_package(physics=...)`` then uses:

* ``mass_kg``  — the link's mass (inertia scaled from the geometry to it), instead of density x volume;
* ``spring``   — counterbalance: gravity compensation on the moving bodies (``gravcomp``); return: a joint
  spring toward rest, sized so the part comes back against its own weight;
* ``damping`` / ``friction`` — override ``params.dynamics_for``;
* ``mounting`` — where the test floor goes: an object that is not floor-standing is fixed in space as authored
  and the floor drops below it (:data:`FLOOR_DROP_M`), so a wall cabinet's door no longer drags on it.  The
  object's own frame never moves — the gripper tests plan in it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from codeverse3d.contracts.common import Usage
from codeverse3d.contracts.physics import JointPhysics, PartPhysics, PhysicsPlan
from codeverse3d.contracts.plan import ArticulatedPlan
from codeverse3d.conventions import to_snake

PHYSICS_JSON = "physics.json"
#: how far below the object's authored bottom (z = 0) the test floor goes, per mounting
FLOOR_DROP_M: dict[str, float] = {"floor": 0.0, "countertop": 0.9, "built_in": 0.8, "wall": 1.2, "ceiling": 2.2,
                                  "handheld": 0.8}
#: a return spring brings the part back from full stroke against this multiple of its own gravity torque
RETURN_SPRING_MARGIN = 2.0
#: ... and never weaker than this (a push button: a few newtons over its travel)
RETURN_SPRING_MIN = {"hinge": 0.05, "slide": 300.0}     # N·m/rad, N/m

SYSTEM = """You are a mechanical engineer who knows real consumer products: what they weigh, how they are built
and how they are installed.  A 3D model of a product has been designed (the plan below).  State its physical
properties as a real product of exactly these dimensions and materials has them, so the model behaves
correctly in a robot physics simulator.

- `parts`: one entry per part (link) of the plan, by its exact name.  `mass_kg` is the mass of ONE such link
  with everything attached to it.  Think about how the real part is built before you weigh it: appliance
  bodies, doors and lids are hollow shells of sheet metal or moulded plastic around air or insulation, not
  solid blocks; glass is a thin pane; wood furniture panels are boards.  `construction` says which.
- `total_mass_kg`: the whole object.  It should equal the sum of the parts (with their instances).
- `mounting`: how the real object is installed.
- `joints`: one entry per non-fixed joint.  `spring` = counterbalance when the real product holds the part
  where it is put (spring-balanced oven and dishwasher doors, chest-freezer lids, laptop hinges), return when
  it springs back when released (push buttons, triggers, self-closing lids), else none.  Give `damping` or
  `friction` only when the real joint is noticeably stiff (a friction hinge, a detent, a soft-close slide).
  Also say how a person operates it on the real product: `action` (pull a handle, push a panel or sash, lift
  an edge or lip, twist a knob, press a button), `grip` (what the hand holds or pushes, as on the real
  product) and `first_open` (the joints that must be opened first to reach or free it, e.g. the door
  in front of a rack).
- Use SI units.  No prose outside the JSON."""


def physics_request(plan: ArticulatedPlan) -> str:
    """The plan, as the facts a mass estimate needs: names, sizes, materials, what moves."""
    lines = [f"OBJECT: {plan.object_name} — {plan.summary}",
             f"OVERALL SIZE (m, x y z): {_fmt(_size(plan.overall_bbox))}", "", "PARTS (links):"]
    for p in plan.parts:
        inst = f" x{p.instances}" if p.instances > 1 else ""
        desc = " ".join(p.description.split())[:220]
        lines.append(f"- {p.name}{inst}: {p.role}; size {_fmt(_size(p.bbox))} m; material: {p.material or 'unstated'}; "
                     f"attached to {p.attach_to or '-'}; {desc}")
        for c in p.children:
            lines.append(f"    · {c.name}: size {_fmt(_size(c.bbox))} m; {c.material or ''}")
    lines += ["", "JOINTS:"]
    for j in plan.joints:
        rng = "" if j.type in ("fixed", "continuous") else f" range {j.lower:g}..{j.upper:g} {'rad' if j.type == 'revolute' else 'm'}"
        lines.append(f"- {j.name}: {j.type}, moves {j.child} relative to {j.parent}{rng}; {j.motion}")
    return "\n".join(lines)


def declare_physics(plan: ArticulatedPlan, model_id: str, *, model: Any | None = None) -> tuple[PhysicsPlan | None, Usage, str]:
    """``(physics, usage, error)`` — one structured call to ``model_id`` (the generator's own model)."""
    from codeverse3d.models import get_chat_model
    from codeverse3d.models.schema_utils import ask_structured

    model = model or get_chat_model(model_id)
    phys, usage, err = ask_structured(model, PhysicsPlan, system=SYSTEM, text=physics_request(plan), temperature=0.2,
                                      label="physics")
    return phys, usage, err


def load_physics(run_dir: Path | str) -> PhysicsPlan | None:
    p = Path(run_dir) / PHYSICS_JSON
    if not p.is_file():
        return None
    try:
        return PhysicsPlan.model_validate(json.loads(p.read_text()))
    except Exception:  # noqa: BLE001 — an unreadable declaration is the same as none
        return None


def part_masses(phys: PhysicsPlan | None) -> dict[str, PartPhysics]:
    """snake-case part key → its declaration (looked up like the materials: an instance inherits its base's)."""
    return {} if phys is None else {to_snake(p.part): p for p in phys.parts}


def joint_physics(phys: PhysicsPlan | None) -> dict[str, JointPhysics]:
    return {} if phys is None else {to_snake(j.joint): j for j in phys.joints}


def return_stiffness(joint_type: str, moving_mass: float, lever_m: float, stroke: float) -> float:
    """Spring rate (per rad or per m) that brings the part back from full ``stroke`` with RETURN_SPRING_MARGIN x
    its gravity load (``lever_m``: the moving centre of mass's distance from a hinge axis)."""
    kind = "slide" if joint_type == "prismatic" else "hinge"
    load = moving_mass * 9.81 * (lever_m if kind == "hinge" else 1.0)
    k = RETURN_SPRING_MARGIN * load / max(abs(stroke), 1e-3)
    return max(k, RETURN_SPRING_MIN[kind])


def _size(b: Any) -> tuple[float, ...]:
    """Full extents of a plan BBox (or of anything with ``extents``)."""
    return tuple(float(x) for x in b.extents)


def _fmt(v: tuple[float, ...]) -> str:
    return " ".join(f"{x:.3g}" for x in v)


__all__ = ["FLOOR_DROP_M", "PHYSICS_JSON", "declare_physics", "joint_physics", "load_physics", "part_masses",
           "physics_request", "return_stiffness"]
