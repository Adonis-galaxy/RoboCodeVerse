"""``sim_until_pass``: the variable refine cap of the sim-ready track (opt-in).  A round that passes
every sim gate and the judge ends the run; a refine round that changed nothing does not end it while
the sim gates still fail, up to SIM_NO_CHANGE_RETRIES re-asks.  Off, the loop is the fixed one."""
from __future__ import annotations

import pytest

from codeverse3d.contracts.run import RunStatus
from codeverse3d.tracks import lifecycle
from codeverse3d.workspace import Workspace
from tests.orchestrator_tracks.conftest import make_spec
from tests.orchestrator_tracks.fakes import FakeAgent
from tests.orchestrator_tracks.test_tracks import _agent_writer as _writer
from tests.orchestrator_tracks.test_transport_retry import IDLE, _events, _track, after_baseline


@pytest.fixture
def sim(monkeypatch):
    def set_gates(passed):
        monkeypatch.setattr(lifecycle, "sim_gates_passed", lambda gates: passed)
    return set_gates


def _on(settings, **kw):
    return settings.model_copy(update={"sim_gate": True, "sim_until_pass": True, **kw})


def test_a_round_usable_in_the_simulator_and_judged_a_pass_ends_the_run(tmp_path, chair_plan, settings, sim):
    sim(True)
    ws = Workspace(tmp_path / "runs" / "pass")
    rec = _track(FakeAgent(_writer), (0.9,), chair_plan, _on(settings)).run(make_spec(max_rounds=3), ws)
    assert rec.status is RunStatus.SIM_PASSED and len(rec.rounds) == 1


def test_off_the_loop_runs_every_round(tmp_path, chair_plan, settings, sim):
    sim(True)
    ws = Workspace(tmp_path / "runs" / "off")
    rec = _track(FakeAgent(_writer), (0.9,), chair_plan, settings.model_copy(update={"sim_gate": True})).run(
        make_spec(max_rounds=2), ws)
    assert rec.status is not RunStatus.SIM_PASSED and len(rec.rounds) == 3


def test_an_empty_refine_round_is_re_asked_while_the_sim_gates_fail(tmp_path, chair_plan, settings, sim):
    sim(False)
    ws = Workspace(tmp_path / "runs" / "retry")
    rec = _track(after_baseline(IDLE), (0.55,), chair_plan, _on(settings)).run(make_spec(max_rounds=4), ws)
    assert rec.status is RunStatus.NO_CHANGE
    assert _events(ws).count("round.no_change_retry") == lifecycle.SIM_NO_CHANGE_RETRIES
