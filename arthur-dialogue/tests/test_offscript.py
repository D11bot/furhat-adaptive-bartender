import math

from dialogue.events import EventLog
from dialogue.offscript import FORCE, ON_SCRIPT, REDIRECTED, STEER, OffScriptTracker, redirection_rate


def test_back_on_script_after_one_turn_is_redirected():
    log = EventLog(True, log_dir=None)
    t = OffScriptTracker(log)
    assert t.on_turn("S3", False) == STEER
    assert t.on_turn("S3", True) == REDIRECTED
    assert [e["kind"] for e in log.events] == ["offscript", "redirected"]


def test_T11_second_offscript_turn_forces_transition():
    log = EventLog(True, log_dir=None)
    t = OffScriptTracker(log)
    assert t.on_turn("S3", False) == STEER
    assert t.on_turn("S3", False) == FORCE
    assert log.kinds("forced")[0]["state"] == "S3"


def test_on_script_turns_log_nothing():
    log = EventLog(True, log_dir=None)
    t = OffScriptTracker(log)
    assert t.on_turn("S2", True) == ON_SCRIPT
    assert not log.events


def test_redirection_rate():
    log = EventLog(True, log_dir=None)
    t = OffScriptTracker(log)
    for _ in range(4):
        t.on_turn("S3", False); t.on_turn("S3", True)    # 4x redirected
    t.on_turn("S4", False); t.on_turn("S4", False)       # 1x forced
    assert redirection_rate(log.events) == 0.8
    assert math.isnan(redirection_rate([]))
