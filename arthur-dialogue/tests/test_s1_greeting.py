"""S1 (Julian, 2026-12-10): a short hello with the transparency line, then "How are you?" as its own turn.
The mood is fixed only after the answer (face right after it + the words). Sad / angry skip S2."""
import pytest

from dialogue import lines
from tests.helpers import make


def greet(timeline, answers=("Good, thanks!",), adaptive=True, label_at_start=None, seed=1, **cfg):
    arthur, robot, log, clock = make(timeline, answers=list(answers), adaptive=adaptive, seed=seed, **cfg)
    arthur.state = "S1"
    arthur.visit.label_at_start = label_at_start or timeline[0][1]
    nxt = arthur.s1_greeting()
    return nxt, arthur, robot, log


def jokes(log):
    return [e for e in log.kinds("strategy") if str(e["value"]).startswith("joke:")]


def test_hello_is_short_and_how_are_you_is_its_own_turn():
    for seed in range(5):
        nxt, arthur, robot, log = greet([(0, "neutral")], seed=seed)
        hello, question = robot.said[0], robot.said[1]
        assert hello.endswith(lines.TRANSPARENCY) and len(hello.split()) <= 18
        assert question in lines.HOW_ARE_YOU
        assert log.kinds("strategy")[0]["value"] == "greeting:short"
        assert log.kinds("say")[0]["source"] == "seed"             # fixed words, no LLM for the hello


def test_mood_is_not_taken_at_the_door_but_after_the_answer():
    # looks sad while walking in, smiles by the time they have answered
    nxt, arthur, robot, log = greet([(0, "sad"), (1.5, "happy")], answers=[(2.0, "Not bad.")])
    assert arthur.visit.mood.value == "happy" and arthur.visit.start_mood.value == "happy" and nxt == "S2"
    p = log.kinds("perception")
    assert len(p) == 1 and p[0]["value"] == "happy" and p[0]["t"] >= 3.0     # read once they had answered
    assert log.kinds("mood")[0]["value"] == "unsure->happy" and log.kinds("mood")[0]["why"] == "s1"


@pytest.mark.parametrize("label", ["happy", "neutral", "surprise"])
def test_good_moods_go_to_the_joke_loop(label):
    nxt, arthur, robot, log = greet([(0, label)], answers=["Pretty good, thanks."])
    assert nxt == "S2" and not arthur.visit.prompted
    assert arthur.visit.s1_answer.text == "Pretty good, thanks."


def test_sad_face_and_bad_news_skips_s2_with_one_calm_line():
    nxt, arthur, robot, log = greet([(0, "sad")], answers=["My cat is sick."])
    assert nxt == "S3" and arthur.visit.prompted
    assert robot.said[-1] == f"{lines.S1_LOW['sad_talk']} {lines.ORDER_PROMPT['sad']}"
    assert "ExpressSad" in robot.gestures and robot.rates[-1] == 0.85
    assert not jokes(log) and "skip_s2:sad" in [e["value"] for e in log.kinds("strategy")]


def test_angry_skips_s2_no_smile_after_the_hello():
    nxt, arthur, robot, log = greet([(0, "angry")], answers=["My train was cancelled. Again."])
    assert nxt == "S3"
    assert robot.said[-1] == f"{lines.S1_LOW['angry_vent']} {lines.ORDER_PROMPT['angry']}"
    assert not {"Smile", "BigSmile"} & set(robot.gestures[2:])      # Smile + BrowRaise belong to the hello


def test_bad_news_with_a_neutral_face_is_sad():
    nxt, arthur, robot, log = greet([(0, "neutral")], answers=["Long day at work, honestly."])
    assert nxt == "S3" and arthur.visit.mood.value == "sad"
    assert lines.S1_LOW["low_words"] in robot.said[-1]


def test_im_fine_with_a_sad_face_takes_the_words_calmly():
    nxt, arthur, robot, log = greet([(0, "sad")], answers=["I'm fine, really."])
    assert nxt == "S3" and lines.S1_LOW["sad_fine"] in robot.said[-1]


def test_smile_with_bad_news_is_a_conflict_cautious_no_joke():
    nxt, arthur, robot, log = greet([(0, "happy")], answers=["I got fired today."])
    assert nxt == "S2" and arthur.visit.cautious and arthur.visit.mood.value == "neutral"
    assert arthur.s2_checkin() == "S3"
    assert robot.said[-1].startswith(lines.S2["conflict"]) and not jokes(log)


def test_unsure_face_the_words_decide():
    nxt, arthur, robot, log = greet([(0, "unclear")], answers=["Pretty good, thanks."])
    assert arthur.visit.mood.value == "happy" and nxt == "S2"
    nxt, arthur, robot, log = greet([(0, "unclear")], answers=["Okay."])
    assert arthur.visit.mood is None and nxt == "S2"


def test_no_face_hello_says_faces_are_read_once_visible():
    nxt, arthur, robot, log = greet([(0, "no_face")])
    assert robot.said[0].endswith(lines.TRANSPARENCY_NO_FACE) and nxt == "S2"


def test_order_in_the_answer_is_poured_right_away():
    nxt, arthur, robot, log = greet([(0, "happy")], answers=["Great! A Mojito, please."])
    assert nxt == "S5" and arthur.visit.order == "Mojito"
    assert "One Mojito, coming right up." in robot.said


def test_sad_guest_ordering_in_the_answer_hears_the_kind_words_first():
    nxt, arthur, robot, log = greet([(0, "sad")], answers=["Awful day. A beer, please."])
    assert lines.S1_LOW["sad_talk"] in robot.said and arthur.visit.mood.value == "sad"


def test_asked_back_is_answered_not_treated_as_off_topic():
    nxt, arthur, robot, log = greet([(0, "happy")], answers=["Good, and you?"])
    assert nxt == "S2" and arthur.visit.s1_answer.asked_back and not log.kinds("offscript")
    arthur.s2_checkin()
    assert any(t.startswith(lines.ASKED_BACK["happy"]) for t in robot.said)


def test_silence_nudges_twice_then_asks_for_the_order():
    nxt, arthur, robot, log = greet([(0, "neutral")], answers=[])
    assert nxt == "S3"
    assert lines.SILENCE_1["S1"] in robot.said and lines.SILENCE_2["S1"] in robot.said
    assert robot.said[-1] == lines.ORDER_PROMPT["neutral"]


def test_im_not_sad_as_the_answer_is_the_mood():
    nxt, arthur, robot, log = greet([(0, "sad")], answers=["I'm not sad, just tired."])
    assert arthur.visit.mood_corrected and arthur.visit.mood.value == "neutral" and nxt == "S2"
    assert lines.CORRECTION not in " ".join(robot.said)        # Arthur had not said anything about a mood yet


@pytest.mark.parametrize("label", ["happy", "sad", "angry", "surprise", "unclear"])
def test_baseline_ignores_the_face(label):
    nxt, arthur, robot, log = greet([(0, label)], answers=["My cat is sick."], adaptive=False)
    assert nxt == "S2"                                  # never skips the joke loop
    assert robot.gestures == ["Smile", "BrowRaise", "Nod"]
    assert arthur.visit.mood is None
    assert log.events[0]["condition"] == "baseline"
    assert log.kinds("perception")[0]["used"] is False  # logged for the study, but not used


def test_full_visit_s0_s1_then_customer_leaves():
    arthur, robot, log, clock = make([(0, "no_face"), (25, "happy"), (60, "no_face")], answers=["Great, thanks!"])
    arthur.run(max_visits=1, until=200)
    states = [e["value"] for e in log.kinds("state")]
    assert states[:2] == ["S0->S1", "S1->S2"] and states[-1].endswith("->S0")
    assert len(log.kinds("idle")) >= 1 and log.kinds("whistle")   # looked alive before the customer came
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
