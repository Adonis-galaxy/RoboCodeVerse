"""The physical properties an articulated asset declares (data only).

The generator states them from what it knows about real products of the kind (owner, 2026-10-03: the
LLM must give the physical properties explicitly when it writes the asset — human priors are good at
this, and the properties decide whether the asset works in a robot simulator).  ``codeverse3d.sim.physics`` asks for them; the sim
package uses them instead of a density guess from the material words.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Mounting = Literal["floor", "wall", "countertop", "built_in", "ceiling", "handheld"]
Spring = Literal["none", "counterbalance", "return"]


class PartPhysics(BaseModel):
    part: str = Field(description="the plan part (link) name, exactly as in the plan")
    mass_kg: float = Field(ge=0, description="mass of ONE such link with everything it carries, in kg, as a real "
                                             "product of these dimensions and materials weighs (0 = not stated: "
                                             "the density estimate stands)")
    construction: Literal["solid", "hollow_shell", "panel", "frame", "wire"] = Field(
        default="solid", description="how the real part is built: solid block, hollow shell (moulded plastic, "
                                     "folded sheet metal, a door skin over insulation), flat panel, open frame, wire")
    why: str = Field(default="", description="one short line: what sets this mass")


class JointPhysics(BaseModel):
    joint: str = Field(description="the plan joint name, exactly as in the plan")
    spring: Spring = Field(default="none", description="counterbalance: the real product balances the part's weight "
                                                       "so it stays where it is put (oven and dishwasher doors, chest "
                                                       "lids, laptop screens); return: it springs back to rest when "
                                                       "let go (push buttons, triggers, self-closing hinges); none")
    damping: float | None = Field(default=None, ge=0, description="viscous damping, N·m·s/rad (hinge) or N·s/m (slide); "
                                                                   "omit for an ordinary free-moving joint")
    friction: float | None = Field(default=None, ge=0, description="dry friction, N·m (hinge) or N (slide), e.g. a "
                                                                    "stiff hinge or a detent; omit when ordinary")
    action: Literal["pull", "push", "lift", "twist", "press", "none"] = Field(
        default="pull", description="how a person opens / operates it on the real product: pull (a handle), push (a "
                                    "panel or sash), lift (an edge or lip), twist (a knob), press (a button), none")
    grip: str = Field(default="", description="what the hand holds or pushes on the real product, e.g. 'bar handle "
                                               "along the top edge', 'recessed finger pull', 'front lip', 'the sash face'")
    first_open: list[str] = Field(default_factory=list, description="joints a person must open first to reach or free "
                                                                     "this part (the oven door before its rack)")


class PhysicsPlan(BaseModel):
    mounting: Mounting = Field(description="how the real object is installed: floor (stands on the floor), wall "
                                           "(hung on a wall), countertop (sits on a counter or desk), built_in (fitted "
                                           "into cabinetry), ceiling, handheld")
    total_mass_kg: float = Field(gt=0, description="the whole object's mass, kg")
    parts: list[PartPhysics] = Field(description="one entry per plan part (link)")
    joints: list[JointPhysics] = Field(default_factory=list, description="one entry per non-fixed joint")
