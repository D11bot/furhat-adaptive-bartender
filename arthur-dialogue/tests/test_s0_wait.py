from tests.helpers import make


def test_idle_action_about_every_6s_looks_around_and_makes_expressions():
    arthur, robot, log, clock = make([(0, "no_face")])
    assert arthur.s0_wait(until=100.0) is None
    idle = log.kinds("idle")
    assert 13 <= len(idle) <= 22                     # 100 s / (6 +/- 2 s), the first one after 2 s
    times = [e["t"] for e in idle]
    assert times[0] <= 2.1
    gaps = [b - a for a, b in zip(times, times[1:])]
    assert all(3.9 <= g <= 8.1 for g in gaps)
    names = [e["value"] for e in idle]
    assert all(a != b for a, b in zip(names, names[1:]))   # never the same twice in a row
    assert any(n.startswith("look:") for n in names) and any(not n.startswith("look:") for n in names)
    assert robot.looks                                # Furhat turns its head to the spot


def test_whistles_now_and_then_while_nobody_is_there():
    arthur, robot, log, clock = make([(0, "no_face")])
    arthur.s0_wait(until=100.0)
    tunes = log.kinds("whistle")
    assert 3 <= len(tunes) <= 5                       # first after 10 s, then every 25 +/- 8 s
    assert 9.9 <= tunes[0]["t"] <= 10.2
    assert all(17 <= b["t"] - a["t"] <= 36 for a, b in zip(tunes, tunes[1:]))
    assert robot.sounds == [e["value"] for e in tunes]
    assert all(a != b for a, b in zip(robot.sounds, robot.sounds[1:]))   # a different tune each time


def test_no_whistle_when_switched_off_and_no_whistle_with_a_face():
    arthur, robot, log, clock = make([(0, "no_face")], whistle=False)
    arthur.s0_wait(until=60.0)
    assert not robot.sounds
    arthur, robot, log, clock = make([(0, "no_face"), (9.0, "neutral")])
    assert arthur.s0_wait(until=60.0) == "S1"
    assert not robot.sounds


def test_own_whistle_in_the_microphone_is_not_a_guest():
    arthur, robot, log, clock = make([(0, "no_face")], voice_at=[10.5, 12.0])
    arthur.s0_wait(until=20.0)
    assert log.kinds("whistle") and not log.kinds("voice_no_face")
    arthur, robot, log, clock = make([(0, "no_face")], voice_at=[16.0])   # after the tune: a real voice
    arthur.s0_wait(until=20.0)
    assert [p["value"] for p in log.kinds("voice_no_face")] == ["prompt_1"]


def test_guest_arriving_during_the_tune_stops_it():
    stopped = []
    arthur, robot, log, clock = make([(0, "no_face"), (10.5, "happy")])
    robot.stop_sound = lambda: stopped.append(clock())
    assert arthur.s0_wait(until=60.0) == "S1"
    assert log.kinds("whistle") and stopped and stopped[0] < 12.0


def test_robot_without_sound_or_head_turns_still_waits():
    from dialogue.robot import ConsoleRobot

    class OldRobot(ConsoleRobot):
        play_sound = None
        look_at = None

    from tests.helpers import FakeClock
    from dialogue.perception import TimelinePerception
    from dialogue.events import EventLog
    from dialogue.state_machine import Arthur
    clock = FakeClock()
    robot = OldRobot(out=lambda *_: None)
    arthur = Arthur(robot, TimelinePerception(clock, [(0, "no_face")]), EventLog(True, log_dir=None, clock=clock),
                    clock=clock, sleep=clock.sleep)
    arthur.s0_wait(until=40)
    assert log_kinds(arthur, "idle") and not log_kinds(arthur, "whistle")


def log_kinds(arthur, kind):
    return arthur.log.kinds(kind)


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


def test_microphone_watch_is_off_while_he_whistles():
    """Furhat must not listen while its own speaker plays the tune; the watch comes back right after."""
    calls = []
    arthur, robot, log, clock = make([(0, "no_face")])
    robot.stop_voice_watch = lambda: calls.append(("stop", clock()))
    robot.start_voice_watch = lambda: calls.append(("start", clock()))
    arthur.s0_wait(until=20.0)
    tune = log.kinds("whistle")[0]
    stop = next(t for k, t in calls if k == "stop" and t >= tune["t"] - 0.01)
    start = next(t for k, t in calls if k == "start" and t > stop)
    assert stop <= tune["t"] + 0.01
    assert tune["t"] + tune["seconds"] <= start <= tune["t"] + tune["seconds"] + 2.0
