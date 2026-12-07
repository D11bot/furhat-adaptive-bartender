import pytest

from dialogue import lines
from tests.helpers import make


def greet(label, adaptive=True, label_at_start=None, timeline=None, seed=1):
    arthur, robot, log, clock = make(timeline or [(0, label)], adaptive=adaptive, seed=seed)
    arthur.state = "S1"
    arthur.visit.label_at_start = label_at_start or label
    nxt = arthur.s1_greeting()
    return nxt, arthur, robot, log


def test_T01_happy_greeting_playful_bigsmile_then_s2():
    nxt, arthur, robot, log = greet("happy")
    assert nxt == "S2"
    assert robot.gestures[0] == "BigSmile"
    assert lines.TRANSPARENCY_PLAYFUL in robot.said[0]
    assert log.kinds("strategy")[0]["value"] == "greeting:joke"


def test_T02_angry_short_calm_transparency_no_smile_skips_to_s3():
    nxt, arthur, robot, log = greet("angry")
    assert nxt == "S3"
    assert lines.TRANSPARENCY_CALM in robot.said[0]
    assert not {"Smile", "BigSmile"} & set(robot.gestures)
    assert log.kinds("strategy")[0]["value"] == "greeting:short"


def test_neutral_is_casual_with_smile_and_nod():
    nxt, arthur, robot, log = greet("neutral")
    assert nxt == "S2"
    assert robot.gestures == ["Smile", "Nod"]
    assert log.kinds("strategy")[0]["value"] == "greeting:casual"


def test_surprised_mirrors_then_smiles():
    nxt, arthur, robot, log = greet("surprise")
    assert robot.gestures == ["Surprise", "Smile"]
    assert log.kinds("strategy")[0]["value"] == "greeting:joke"


def test_sad_calm_subtle_concern_slower_voice():
    nxt, arthur, robot, log = greet("sad")
    assert nxt == "S2"
    assert robot.gestures == ["ExpressSad", "Nod"]
    assert lines.TRANSPARENCY_CALM in robot.said[0]
    assert robot.rates[0] == 0.85
    assert log.kinds("strategy")[0]["value"] == "greeting:calm"


def test_unclear_uses_neutral_lines_and_asks_how_the_day_is():
    nxt, arthur, robot, log = greet("unclear")
    assert nxt == "S2"
    assert "How's your day going" in robot.said[0]
    assert arthur.visit.mood is None
    assert log.kinds("strategy")[0]["value"] == "greeting:ask"


def test_unclear_that_becomes_confident_within_2s_uses_the_label():
    nxt, arthur, robot, log = greet("unclear", timeline=[(0, "unclear"), (1.2, "happy")])
    assert arthur.visit.mood.value == "happy"
    assert log.kinds("perception")[0]["value"] == "happy"


def test_no_face_does_small_talk():
    nxt, arthur, robot, log = greet("no_face")
    assert nxt == "S2"
    assert lines.TRANSPARENCY_NO_FACE in robot.said[0]
    assert log.kinds("strategy")[0]["value"] == "greeting:small_talk"


@pytest.mark.parametrize("label", ["happy", "sad", "angry", "surprise", "unclear"])
def test_baseline_ignores_the_face(label):
    nxt, arthur, robot, log = greet(label, adaptive=False)
    assert nxt == "S2"                                  # never skips the check-in
    assert robot.gestures == ["Smile", "Nod"]
    assert log.kinds("strategy")[0]["value"] == "greeting:casual"
    assert log.events[0]["condition"] == "baseline"
    assert log.kinds("perception")[0]["used"] is False  # logged for the study, but not used


@pytest.mark.parametrize("label", ["happy", "neutral", "surprise", "sad", "angry", "unclear", "no_face"])
def test_every_greeting_has_transparency_and_ends_with_a_question(label):
    for seed in range(4):                               # both A and B variants
        _, _, robot, _ = greet(label, seed=seed)
        text = robot.said[0]
        assert "facial expressions" in text and "Nothing is saved" in text
        assert text.endswith("?")


def test_full_visit_s0_s1_then_customer_leaves():
    arthur, robot, log, clock = make([(0, "no_face"), (25, "happy"), (60, "no_face")])
    arthur.run(max_visits=1, until=200)
    states = [e["value"] for e in log.kinds("state")]
    assert states[:2] == ["S0->S1", "S1->S2"] and states[-1].endswith("->S0")
    assert len(log.kinds("idle")) >= 1                 # idled before the customer came
    assert robot.said[-1] == "Bye - come back soon!"


def test_dans_emotion_state_objects_are_accepted():
    from dataclasses import dataclass

    from dialogue.perception import to_reading

    @dataclass
    class EmotionState:                     # same fields as arthur_live.EmotionState
        label: str = "no_face"
        raw_label: str = "no_face"
        margin: float = 0.0

    r = to_reading(EmotionState("happy", "happy", 1.7))
    assert r.label == "happy" and r.margin == 1.7 and r.confident
    assert to_reading(EmotionState("unclear", "sad", 0.4)).mood is None
    assert not to_reading(EmotionState()).has_face
