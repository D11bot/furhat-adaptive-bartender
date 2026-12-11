"""S2 joke loop (Julian, 2026-12-10): happy / neutral / surprise / unsure guests get a few words on their answer,
one joke, and Arthur watches the reaction (smile or laugh = landed) before he asks for the order."""
from dialogue import lines
from dialogue.humour import JOKE_LANDED, JOKE_MISSED, JOKES
from tests.helpers import make

FIXED_JOKES = {j for js in JOKES.values() for j in js}


def s2(timeline, answers, adaptive=True, seed=1, **cfg):
    """S1 (answers[0] is the answer to "How are you?"), then S2."""
    arthur, robot, log, clock = make(timeline, answers=list(answers), adaptive=adaptive, seed=seed, **cfg)
    arthur.state = "S1"
    arthur.visit.label_at_start = timeline[0][1]
    assert arthur.s1_greeting() == "S2"
    nxt = arthur.s2_checkin()
    return nxt, arthur, robot, log


def jokes_told(robot):
    return [t for t in robot.said if t in FIXED_JOKES]


def test_happy_guest_ack_one_joke_smile_counts_then_order_question():
    nxt, arthur, robot, log = s2([(0, "happy")], ["I just got promoted!", ""])
    assert nxt == "S3" and arthur.visit.prompted
    assert lines.S2["celebrate"] in robot.said
    assert len(jokes_told(robot)) == 1
    assert [e["value"] for e in log.kinds("joke_reward")] == [1]
    assert robot.said[-1] == f"{JOKE_LANDED} {lines.ORDER_PROMPT['celebrate']}"


def test_laugh_counts_as_landed_without_a_smile():
    nxt, arthur, robot, log = s2([(0, "neutral")], ["Pretty good, thanks.", "Haha, good one."])
    assert [e["value"] for e in log.kinds("joke_reward")] == [1]
    assert robot.said[-1].startswith(JOKE_LANDED)
    assert arthur.visit.positive_signal


def test_murmur_after_the_joke_is_a_chuckle():
    nxt, arthur, robot, log = s2([(0, "neutral")], ["Pretty good, thanks.", "<murmur>"])
    assert [e["value"] for e in log.kinds("joke_reward")] == [1]


def test_smile_while_arthur_listens_counts_even_if_it_is_gone_by_the_end():
    # joke ends at t=1, smiles at t=2.5, neutral again at t=4, the window ends at t=6
    nxt, arthur, robot, log = s2([(0, "neutral"), (2.5, "happy"), (4.0, "neutral")], ["Okay.", ""])
    assert [e["value"] for e in log.kinds("joke_reward")] == [1]


def test_no_reaction_is_missed_tough_crowd_and_no_more_jokes_this_visit():
    nxt, arthur, robot, log = s2([(0, "neutral")], ["Pretty good, thanks.", ""])
    assert [e["value"] for e in log.kinds("joke_reward")] == [0]
    assert robot.said[-1] == f"{JOKE_MISSED} {lines.ORDER_PROMPT['happy']}"
    assert arthur._joke_style("S5") is None                    # "I'll let the drinks do the talking"


def test_not_funny_is_not_a_laugh():
    nxt, arthur, robot, log = s2([(0, "neutral")], ["Okay.", "Not funny."])
    assert [e["value"] for e in log.kinds("joke_reward")] == [0]


def test_order_in_the_reaction_is_served_at_once():
    nxt, arthur, robot, log = s2([(0, "happy")], ["Great, thanks!", "Haha. A Mojito, please."])
    assert nxt == "S5" and arthur.visit.order == "Mojito"
    assert JOKE_LANDED not in " ".join(robot.said)


def test_mood_drop_after_the_joke_apologises_and_stops_the_humour():
    nxt, arthur, robot, log = s2([(0, "happy"), (1.5, "sad")], ["Good, thanks.", "Honestly my day was awful."])
    assert lines.MOOD_DROP_AFTER_JOKE in robot.said and arthur.visit.humour_off
    assert robot.said[-1] == lines.ORDER_PROMPT["sad"] and nxt == "S3"


def test_two_jokes_if_configured_and_the_first_one_landed():
    nxt, arthur, robot, log = s2([(0, "happy")], ["Great, thanks!", "Haha!", "Hahaha."], s2_max_jokes=2)
    assert len(jokes_told(robot)) == 2 and lines.S2["one_more"] in robot.said
    nxt, arthur, robot, log = s2([(0, "neutral")], ["Okay.", "", ""], s2_max_jokes=2)
    assert len(jokes_told(robot)) == 1                         # missed: no second one


def test_no_joke_when_switched_off_or_cautious():
    nxt, arthur, robot, log = s2([(0, "happy")], ["I got fired today."])
    assert not jokes_told(robot) and nxt == "S3"
    assert "checkin:no_joke" in [e["value"] for e in log.kinds("strategy")]
    nxt, arthur, robot, log = s2([(0, "happy")], ["Great, thanks!"], s2_max_jokes=0)
    assert not jokes_told(robot) and robot.said[-1] == f"{lines.S2['positive']} {lines.ORDER_PROMPT['happy']}"


def test_teasing_only_for_happy_guests():
    for seed in range(12):
        nxt, arthur, robot, log = s2([(0, "neutral")], ["Okay.", ""], seed=seed)
        assert not any(t in JOKES["teasing"] for t in robot.said)


def test_baseline_tells_its_one_joke_here_whatever_the_face():
    nxt, arthur, robot, log = s2([(0, "sad")], ["My cat is sick.", ""], adaptive=False)
    assert len(jokes_told(robot)) == 1 and lines.S2["negative"] in robot.said
    assert arthur._joke_style("S5") is None                    # one joke per visit


def test_reaction_listen_is_short_and_needs_no_llm():
    class NoLLM:
        def understand(self, *a, **k):
            raise AssertionError("the joke reaction is read by the rules")

        def rephrase(self, request, timeout_s=3.0):
            return None, "timeout"

    arthur, robot, log, clock = make([(0, "neutral")], answers=["Okay.", "Haha, I'd like a Mojito."], seed=1)
    arthur.phraser = NoLLM()
    arthur.cfg.llm_understand_states = ("S2",)
    arthur.state, arthur.visit.label_at_start = "S1", "neutral"
    arthur.s1_greeting()
    t = clock()
    arthur.s2_checkin()
    assert arthur.visit.order == "Mojito" and clock() - t < 3


def test_and_you_is_answered_on_its_own_even_if_the_llm_rewords_the_ack():
    """Real Gemini run: "Pretty good, and you?" - the reworded line dropped "thanks for asking"."""
    from tests.test_llm_states import RecordingLLM
    llm = RecordingLLM(rephrase=lambda r: ({"reply": "Glad to hear it! Your face is playing it cool."}, "ok"))
    arthur, robot, log, clock = make([(0, "neutral")], answers=["Pretty good, and you?", "Haha."], seed=1)
    arthur.phraser = llm
    arthur.state = "S1"
    arthur.visit.label_at_start = "neutral"
    assert arthur.s1_greeting() == "S2"
    arthur.s2_checkin()
    i = robot.said.index(lines.ASKED_BACK["happy"])
    assert robot.said[i + 1] == "Glad to hear it! Your face is playing it cool."
    assert all("thanks for asking" not in r["seed"] for r in llm.rephrased)
