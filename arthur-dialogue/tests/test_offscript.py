import math

from dialogue.events import EventLog
from dialogue.offscript import (FORCE, ON_SCRIPT, REDIRECTED, STEER, OffScriptTracker, redirection_rate,
                                redirection_rate_from_file)


def tracker():
    log = EventLog(True, log_dir=None)
    return OffScriptTracker(log), log


def test_back_on_script_after_one_turn_is_redirected():
    t, log = tracker()
    assert t.on_turn("S3", False) == STEER
    assert t.on_turn("S3", True) == REDIRECTED
    assert [(e["kind"], e["value"]) for e in log.events] == [("offscript", "S3:1"), ("redirected", "S3:1")]


def test_T11_second_offscript_turn_forces_transition_and_is_not_redirected():
    t, log = tracker()
    assert t.on_turn("S3", False) == STEER
    assert t.on_turn("S3", False) == FORCE
    assert [e["kind"] for e in log.events] == ["offscript", "forced"]   # one excursion, one offscript event


def test_on_script_turns_log_nothing():
    t, log = tracker()
    assert t.on_turn("S2", True) == ON_SCRIPT
    assert not log.events


def test_redirection_rate_matches_study_analysis_formula():
    t, log = tracker()
    for _ in range(4):
        t.on_turn("S3", False); t.on_turn("S3", True)    # 4 excursions redirected
    t.on_turn("S4", False); t.on_turn("S4", False)       # 1 excursion forced
    assert redirection_rate(log.events) == 0.8
    assert math.isnan(redirection_rate([]))


def test_rate_from_dans_csv_log(tmp_path):
    import pytest
    pytest.importorskip("cv2")
    from dialogue.expression import arthur_live
    traj = arthur_live().SessionTrajectory(str(tmp_path / "s.csv"))
    log = EventLog(True, log_dir=None, trajectory=traj)
    t = OffScriptTracker(log)
    t.on_turn("S3", False); t.on_turn("S3", True)
    t.on_turn("S5", False); t.on_turn("S5", False)
    traj.close()
    assert redirection_rate_from_file(str(tmp_path / "s.csv")) == 0.5
