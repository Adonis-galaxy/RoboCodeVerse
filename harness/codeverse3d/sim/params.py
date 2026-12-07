"""Physical parameters the URDF does not carry: densities, joint dynamics, test tolerances.

Stated once here; the exporter and the checks import them.  Units: SI (kg, m, s, rad).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

#: material keyword -> density (kg/m^3).  First match in this order wins, so specific words
#: ("aluminium") come before the generic ones they contain no part of; a plan material is free
#: text ("quarter-sawn white oak with golden lacquer", "polished yellow brass").
MATERIAL_DENSITY: tuple[tuple[tuple[str, ...], float], ...] = (
    (("foam", "sponge", "cushion", "padding"), 60.0),
    (("fabric", "cloth", "canvas", "linen", "cotton", "felt", "textile", "velvet", "nylon webbing"), 350.0),
    (("leather", "suede"), 850.0),
    (("paper", "cardboard", "card stock"), 700.0),
    (("cork",), 240.0),
    (("balsa",), 160.0),
    (("bamboo", "rattan", "wicker", "cane"), 600.0),
    (("aluminium", "aluminum", "anodised", "anodized"), 2700.0),
    (("titanium",), 4500.0),
    (("brass", "bronze", "copper"), 8500.0),
    (("lead",), 11340.0),
    (("zinc", "pewter", "die-cast", "diecast"), 7100.0),
    (("cast iron", "wrought iron", "iron", "steel", "chrome", "chromed", "nickel", "metal", "gunmetal"), 7850.0),
    (("glass", "mirror", "crystal"), 2500.0),
    (("porcelain", "ceramic", "stoneware", "earthenware", "terracotta", "enamel"), 2400.0),
    (("marble", "granite", "stone", "slate", "concrete", "quartz"), 2600.0),
    (("rubber", "silicone"), 1150.0),
    (("acrylic", "plexiglass", "polycarbonate", "abs", "plastic", "pvc", "polymer", "resin", "vinyl",
      "nylon", "bakelite", "melamine", "laminate", "polyethylene", "polypropylene", "hdpe", "polystyrene",
      "thermoplastic", "polyurethane"), 1150.0),
    (("mdf", "plywood", "particle board", "chipboard", "hardboard"), 700.0),
    (("ebony", "lignum"), 1100.0),
    (("oak", "walnut", "maple", "beech", "ash", "cherry", "mahogany", "teak", "birch", "elm", "rosewood",
      "hickory", "wood", "timber", "veneer", "lacquer"), 700.0),
    (("pine", "spruce", "fir", "cedar", "poplar", "basswood"), 450.0),
)
#: when no keyword matches (or there is no plan)
DEFAULT_DENSITY = 700.0


_MATERIAL_RE: tuple[tuple[re.Pattern[str], float], ...] = tuple(
    (re.compile(r"\b(?:" + "|".join(re.escape(w) for w in words) + r")(?:s|es)?\b"), rho)
    for words, rho in MATERIAL_DENSITY)


#: thin-walled materials: a part made of these is a SHELL around air, not a solid block — an appliance
#: carcass is folded sheet steel, a toolbox moulded plastic, a door a skin over a core.  A piece's mass is
#: density x min(volume, surface area x wall).  2026-10-03: solid blocks made a refrigerator 3.4 t and a
#: dishwasher door 167 kg, and the 985 N its closing then took was the asset's failure on paper.
#: Wood, stone, glass and ceramics stay solid: they are built (and modelled) as the slabs they are.
SHELL_WALL_M: tuple[tuple[tuple[str, ...], float], ...] = (
    (("aluminium", "aluminum", "anodised", "anodized", "titanium", "zinc", "die-cast", "diecast", "steel",
      "iron", "chrome", "chromed", "nickel", "metal", "metallic", "gunmetal", "brass", "bronze", "copper", "tin",
      "sheet"), 0.0012),
    (("acrylic", "plexiglass", "polycarbonate", "abs", "plastic", "pvc", "polymer", "resin", "vinyl", "nylon",
      "bakelite", "melamine", "polyethylene", "polypropylene", "hdpe", "polystyrene", "thermoplastic",
      "polyurethane", "rubber", "silicone"), 0.003),
)
_SHELL_RE: tuple[tuple[re.Pattern[str], float], ...] = tuple(
    (re.compile(r"\b(?:" + "|".join(re.escape(w) for w in words) + r")(?:s|es)?\b"), wall)
    for words, wall in SHELL_WALL_M)


#: material words used as COLOUR names ("matte dark slate gray ABS plastic" is plastic, not slate): the
#: phrase is dropped before matching
_COLOUR_RE = re.compile(r"\b(?:slate|stone|steel|charcoal|gunmetal|bronze|copper|brass|silver|gold|golden|ivory|pearl|"
                        r"chrome|ash|walnut|cherry|oak|mahogany|teak|cedar|pine|sand|concrete|marble|graphite)"
                        r"[\s-]+(?:gr[ae]y|blue|white|black|brown|green|beige|colou?r(?:ed)?|tone[d]?|hue|shade)\b")


def _material_words(material: str) -> str:
    return _COLOUR_RE.sub(" ", (material or "").lower())


def shell_wall_for(material: str) -> float | None:
    """Wall thickness when ``material`` is thin-walled, else None (a solid part)."""
    m = _material_words(material)
    for rx, wall in _SHELL_RE:
        if rx.search(m):
            return wall
    return None


def density_for(material: str) -> float:
    """Density for a plan's free-text material: whole words only ("ash" is not "dashboard"), colour
    names left out ("slate gray ABS" is ABS)."""
    m = _material_words(material)
    for rx, rho in _MATERIAL_RE:
        if rx.search(m):
            return rho
    return DEFAULT_DENSITY


@dataclass(frozen=True)
class JointDynamics:
    """Per-joint passive dynamics written into the MJCF (MuJoCo units)."""

    damping: float
    frictionloss: float
    armature: float
    stiffness: float = 0.0      # a declared return spring (codeverse3d.sim.physics), toward springref
    springref: float = 0.0


#: a hinge/slide that is free but not frictionless: enough loss that a door does not swing for
#: ever and a drawer does not glide off its own momentum, little enough that a 2-finger gripper
#: (tens of newtons) moves it with no effort.  Scaled by the moving mass in :func:`dynamics_for`.
HINGE = JointDynamics(damping=0.05, frictionloss=0.02, armature=0.001)
SLIDE = JointDynamics(damping=1.0, frictionloss=0.2, armature=0.001)


def dynamics_for(joint_type: str, moving_mass: float) -> JointDynamics:
    """Passive dynamics for one joint, scaled with the mass it moves (1 kg reference),
    clamped so a 50 g knob and a 40 kg piano lid both stay sensible."""
    base = SLIDE if joint_type == "prismatic" else HINGE
    k = min(max(moving_mass, 0.05), 40.0)
    return JointDynamics(damping=base.damping * k, frictionloss=base.frictionloss * k, armature=base.armature)


# ------------------------------------------------------------------ geometry → collision
#: a piece whose convex hull exceeds its own volume by this factor is non-convex enough to
#: decompose (a bent handle, a lathe profile, an L-bracket); a box or cylinder is ~1.0
NONCONVEX_RATIO = 1.25
#: pieces smaller than this (largest extent) are never decomposed — screws, studs, rivets
DECOMPOSE_MIN_EXTENT_M = 0.02
#: CoACD concavity threshold for one piece (fraction of its own bbox diagonal)
COACD_THRESHOLD = 0.03
COACD_MAX_HULLS = 16
#: one piece's decomposition runs in a child process (CoACD can abort its process); past this
#: the piece keeps its plain hull
COACD_TIMEOUT_S = 120.0
#: per-link cap on collision geoms; beyond it the smallest pieces are dropped (and counted)
MAX_PIECES_PER_LINK = 160
#: a piece below this volume (m^3) is dropped from collision: 1 mm^3 is debris, not structure
#: (a 3 mm wire handle 10 cm long is 700 mm^3 and must stay: it is what a gripper holds)
MIN_PIECE_VOLUME_M3 = 1e-9
#: a degenerate (flat) piece becomes an oriented box at least this thick
MIN_THICKNESS_M = 0.001

# ------------------------------------------------------------------ mass properties
MIN_LINK_MASS_KG = 0.005
MIN_PRINCIPAL_INERTIA = 1e-7

# ------------------------------------------------------------------ checks
#: MuJoCo timestep for every check (implicitfast integrator)
TIMESTEP_S = 0.001
#: contact depth that counts as an interpenetration at rest (MuJoCo's own penetration, not
#: the harness's exact-mesh depth: this is what the solver will push against)
REST_PENETRATION_TOL_M = 0.001
#: a traversal "arrives" within this fraction of the joint range
REACH_TOL_FRAC = 0.05
#: seconds a servo gets to carry a joint to its target
TRAVERSE_S = 3.0
#: servo bandwidth (Hz) for the traversal check; gains come from each dof's own inertia
SERVO_HZ = 3.0
#: a "continuous" joint is driven this far each way
CONTINUOUS_PROBE_RAD = 1.5707963
#: export consistency: MuJoCo's link pose vs the harness FK at rest
EXPORT_TOL_M = 0.001
