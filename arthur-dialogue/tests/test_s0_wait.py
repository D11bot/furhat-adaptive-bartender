from tests.helpers import make


def test_idle_expression_changes_about_every_20s():
    arthur, robot, log, clock = make([(0, "no_face")])
    assert arthur.s0_wait(until=100.0) is None
    idle = log.kinds("idle")
    assert 4 <= len(idle) <= 6                      # 100 s / (20 +/- 4 s)
    times = [e["t"] for e in idle]
    gaps = [b - a for a, b in zip(times, times[1:])]
    assert all(15.9 <= g <= 24.1 for g in gaps)
    names = [e["value"] for e in idle]
    assert all(a != b for a, b in zip(names, names[1:]))   # never the same twice in a row


def test_face_detected_goes_to_greeting():
    arthur, robot, log, clock = make([(0, "no_face"), (7.0, "neutral")])
    assert arthur.s0_wait(until=60) == "S1"
    assert arthur.state == "S1"
    assert 7.4 <= clock.now <= 7.7                  # face confirmed after 0.5 s
    assert log.kinds("state")[-1]["value"] == "S0->S1"
    assert arthur.visit.label_at_start == "neutral"


def test_unclear_face_still_counts_as_a_face():
    arthur, *_ = make([(0, "no_face"), (3.0, "unclear")])
    assert arthur.s0_wait(until=60) == "S1"
    assert arthur.visit.label_at_start == "unclear"


def test_flicker_shorter_than_confirm_time_is_ignored():
    arthur, robot, log, clock = make([(0, "no_face"), (5.0, "happy"), (5.2, "no_face")])
    assert arthur.s0_wait(until=30) is None


def test_voice_without_face_asks_to_step_into_frame_once_per_cooldown():
    arthur, robot, log, clock = make([(0, "no_face"), (20.0, "happy")], voice_at=[5.0, 6.0, 7.0])
    assert arthur.s0_wait(until=60) == "S1"
    prompts = log.kinds("voice_no_face")
    assert [p["value"] for p in prompts] == ["prompt_1"]
    assert "step in front of me" in robot.said[0]


def test_voice_with_face_does_not_prompt():
    arthur, robot, log, clock = make([(0, "neutral")], voice_at=[0.1])
    arthur.s0_wait(until=10)
    assert not log.kinds("voice_no_face")


def test_keeps_talking_off_camera_then_greets_anyway():
    arthur, robot, log, clock = make([(0, "no_face")], voice_at=[1, 14, 27, 34])
    assert arthur.s0_wait(until=60) == "S1"
    assert [p["value"] for p in log.kinds("voice_no_face")] == ["prompt_1", "prompt_2", "greet_anyway"]
    assert arthur.visit.label_at_start == "no_face"


def test_customer_leaves_goes_back_to_s0():
    arthur, robot, log, clock = make([(0, "happy"), (10, "no_face")])
    arthur.state = "S3"
    arthur.wait_until_customer_leaves(until=60)
    assert arthur.state == "S0"
    assert robot.said[-1] == "Bye - come back soon!"
    assert 14.9 <= clock.now <= 15.2


def test_voice_heard_before_s0_does_not_trigger_a_prompt():
    from dialogue.robot import ConsoleRobot
    from tests.helpers import FakeClock
    from dialogue.perception import TimelinePerception
    from dialogue.events import EventLog
    from dialogue.state_machine import Arthur
    clock = FakeClock()
    robot = ConsoleRobot(out=lambda *_: None)
    robot.inject_voice()                       # e.g. the last customer still talking while leaving
    arthur = Arthur(robot, TimelinePerception(clock, [(0, "no_face")]), EventLog(True, log_dir=None, clock=clock),
                    clock=clock, sleep=clock.sleep)
    arthur.s0_wait(until=5)
    assert not arthur.log.kinds("voice_no_face")
