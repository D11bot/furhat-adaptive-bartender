from dialogue import lines
from tests.helpers import make


class FakePhraser:
    def __init__(self, result, reason="ok"):
        self.result, self.reason, self.requests = result, reason, []

    def phrase(self, request, timeout_s=3.0):
        self.requests.append(request)
        return self.result, self.reason


def greet_with(phraser, label="happy", answers=("Good, thanks!",), **cfg):
    arthur, robot, log, clock = make([(0, label)], answers=list(answers), **cfg)
    arthur.phraser = phraser
    arthur.state = "S1"
    arthur.visit.label_at_start = label
    arthur.s1_greeting()
    return robot, log


def test_hello_is_fixed_and_never_waits_for_the_llm():
    p = FakePhraser({"welcome": "Look who's glowing tonight!", "question": "Good news to celebrate?"})
    robot, log = greet_with(p)
    assert robot.said[0].endswith(lines.TRANSPARENCY) and robot.said[1] in lines.HOW_ARE_YOU
    assert [e["source"] for e in log.kinds("say")[:2]] == ["seed", "seed"]
    assert not p.requests


def test_sad_answer_line_may_be_reworded_with_the_check_in_guide():
    class Rephraser(FakePhraser):
        def rephrase(self, request, timeout_s=3.0):
            self.requests.append(request)
            return {"reply": "A sick cat, that's hard. What would feel good right now?"}, "ok"

    p = Rephraser(None)
    robot, log = greet_with(p, label="sad", answers=["My cat is sick."])
    assert robot.said[-1] == "A sick cat, that's hard. What would feel good right now?"
    assert p.requests[0]["guide"] == "S1" and p.requests[0]["mood"] == "sad"


def test_reworded_sad_line_without_the_question_falls_back():
    class Rephraser(FakePhraser):
        def rephrase(self, request, timeout_s=3.0):
            return {"reply": "A sick cat, that's hard."}, "ok"

    robot, log = greet_with(Rephraser(None), label="sad", answers=["My cat is sick."])
    assert robot.said[-1] == f"{lines.S1_LOW['sad_talk']} {lines.ORDER_PROMPT['sad']}"
    assert log.kinds("fallback")[0]["value"] == "invalid_output"


def test_llm_disabled_uses_seed_without_fallback_log():
    p = FakePhraser({"reply": "x"})
    robot, log = greet_with(p, label="sad", answers=["My cat is sick."], llm_enabled=False)
    assert not log.kinds("fallback") and not p.requests
    assert all(e["source"] == "seed" for e in log.kinds("say"))


def test_gemini_prompt_builds_without_network():
    from dialogue.llm import GeminiPhraser
    g = GeminiPhraser.__new__(GeminiPhraser)        # skip client creation
    prompt, schema = g._prompt({"task": "rephrase", "state": "S1", "guide": "S1", "mood": "sad",
                                "humour_allowed": False, "seed": "That sounds really hard. What would feel good?"})
    assert "Humour allowed: no" in prompt and "check-in" in prompt and "What would feel good?" in prompt
    assert schema["required"] == ["reply"]


class FakeLLM:
    """understand / rephrase like GeminiPhraser, scripted."""

    def __init__(self, understand=None, rephrase=None):
        self.u, self.r = list(understand or []), rephrase

    def phrase(self, request, timeout_s=3.0):
        return None, "timeout"

    def understand(self, request, timeout_s=3.0):
        return (self.u.pop(0), "ok") if self.u else (None, "timeout")

    def rephrase(self, request, timeout_s=3.0):
        return self.r(request) if self.r else (None, "timeout")


def run_visit(llm, answers, label="neutral"):
    arthur, robot, log, clock = make([(0, label)], answers=answers)
    arthur.phraser = llm
    arthur.state = "S1"
    arthur.visit.label_at_start = label
    arthur.visit.face_seen = True
    arthur.run(max_visits=1, until=300)
    return arthur, robot, log


def test_llm_offtopic_answer_is_used_then_back_to_the_step():
    llm = FakeLLM(understand=[                     # S2 (S3 has no LLM: its off-topic line is fixed, see test_s4_talk)
        {"intent": "off_topic", "speech_sentiment": "neutral", "offtopic_answer": "Canberra - I'm a bartender with hidden depths."},
        {"intent": "small_talk", "speech_sentiment": "neutral"},
        {"intent": "decline", "speech_sentiment": "neutral"}])
    arthur, robot, log = run_visit(llm, ["What's the capital of Australia?", "Fine.", "Mojito", "No."])
    reply = next(t for t in robot.said if t.startswith("Canberra"))
    assert reply.endswith("?") and reply != "Canberra - I'm a bartender with hidden depths."   # + the check-in question
    assert "One Mojito, coming right up." in robot.said


def test_llm_understand_failure_falls_back_to_rules_and_logs():
    arthur, robot, log = run_visit(FakeLLM(), ["Fine.", "Mojito please", "No."])
    assert "One Mojito, coming right up." in robot.said
    assert any(str(e["value"]).startswith("nlu:") for e in log.kinds("fallback"))


def test_llm_cannot_override_safety():
    llm = FakeLLM(understand=[{"intent": "small_talk", "speech_sentiment": "neutral"}])
    arthur, robot, log = run_visit(llm, ["I want to kill myself"])
    from dialogue import lines as L
    assert L.SAFETY in robot.said


def test_rephrase_valid_used_invalid_falls_back():
    def rephrase(req):
        if "Fine is a fine start" in req["seed"]:
            return {"reply": "Fine works for me."}, "ok"
        return {"reply": "Have a Negroni instead!"}, "ok"       # adds a drink -> rejected
    llm = FakeLLM(understand=[], rephrase=rephrase)
    arthur, robot, log = run_visit(llm, ["Fine.", "Mojito", "No."])
    assert "Fine works for me." in robot.said
    assert not any("Negroni instead" in t for t in robot.said)
    assert any(e["value"] == "invalid_output" for e in log.kinds("fallback"))


def test_gemini_understand_and_rephrase_prompts_build():
    from dialogue.llm import GeminiPhraser
    g = GeminiPhraser.__new__(GeminiPhraser)
    p, schema = g._prompt({"task": "understand", "state": "S3", "question": "What can I get you?", "pending": None,
                           "mood": "angry", "history": [{"role": "arthur", "text": "Hi."}], "utterance": "a beer"})
    assert "Mojito" in p and "a beer" in p and schema["required"] == ["intent", "speech_sentiment"]
    p, schema = g._prompt({"task": "rephrase", "state": "S5", "mood": "sad", "humour_allowed": False, "seed": "Here."})
    assert "Humour allowed: no" in p and schema["required"] == ["reply"]
