"""The manipulation portfolio (codeverse3d.sim.portfolio) and the shell mass model.

A part passes when SOME method operates it; the strict Franka-like test stays reported beside it.
"""

from __future__ import annotations

import pytest

from codeverse3d.sim import params as P
from codeverse3d.sim.inertia import link_mass
from codeverse3d.sim.package import export_sim_package
from codeverse3d.sim.portfolio import run_interaction_suite, run_interaction_task
from codeverse3d.spatial.joints_model import load_urdf

from . import assets as A

pytest.importorskip("mujoco")


def _pkg(tmp_path, make):
    urdf = make(tmp_path / "asset")
    return export_sim_package(urdf, tmp_path / "sim"), load_urdf(urdf, urdf.parent / "meshes")


@pytest.mark.parametrize("text,rho,wall", [("matte dark slate gray ABS plastic", 1150.0, 0.003),
                                           ("brushed stainless steel", 7850.0, 0.0012),
                                           ("quarter-sawn white oak", 700.0, None)])
def test_colour_words_do_not_pick_the_material(text, rho, wall):
    assert P.density_for(text) == rho
    assert P.shell_wall_for(text) == wall


def test_a_steel_appliance_box_weighs_a_shell_not_a_solid_block():
    box = A.box((0.6, 0.6, 0.85), (0, 0, 0.425))
    solid = link_mass([box], [], box, 7900.0)
    shell = link_mass([box], [], box, 7900.0, wall=0.0012)
    assert solid.mass > 2000                       # the evaluator-v3 number: a 2.4 t dishwasher
    assert 15 < shell.mass < 40                    # 1.2 mm sheet steel over the box's area
    assert shell.inertia[0, 0] / solid.inertia[0, 0] == pytest.approx(shell.mass / solid.mass)


def test_a_thin_part_keeps_its_solid_mass():
    plate = A.box((0.2, 0.2, 0.002), (0, 0, 0))
    assert link_mass([plate], [], plate, 1150.0, wall=0.003).mass == pytest.approx(1150.0 * 0.2 * 0.2 * 0.002)


def test_a_handled_door_passes_strictly(tmp_path):
    pkg, robot = _pkg(tmp_path, lambda r: A.cabinet_door(r, handle="bar"))
    r = run_interaction_task(pkg.model_xml, robot, "door_hinge", "open", "door")
    assert r.strict_ok and r.ok and r.passed_by == "franka"


def test_a_flush_door_fails_the_gripper_but_a_suction_cup_opens_it(tmp_path):
    pkg, robot = _pkg(tmp_path, lambda r: A.cabinet_door(r, handle="none"))
    r = run_interaction_task(pkg.model_xml, robot, "door_hinge", "open", "door")
    assert not r.strict_ok
    assert r.ok and r.passed_by == "suction", [(a.method, a.note) for a in r.attempts]


def test_the_suite_reports_strict_and_any_separately(tmp_path):
    pkg, robot = _pkg(tmp_path, lambda r: A.cabinet_door(r, handle="none"))
    rep = run_interaction_suite(pkg.model_xml, robot)
    assert rep.ok and not rep.strict_ok
