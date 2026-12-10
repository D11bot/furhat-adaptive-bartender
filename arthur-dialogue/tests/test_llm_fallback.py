from dialogue import lines
from tests.helpers import make


class FakePhraser:
    def __init__(self, result, reason="ok"):
        self.result, self.reason, self.requests = result, reason, []

    def phrase(self, request, timeout_s=3.0):
        self.requests.append(request)
        return self.result, self.reason


def greet_with(phraser, label="happy"):
    arthur, robot, log, clock = make([(0, label)])
    arthur.phraser = phraser
    arthur.state = "S1"
    arthur.visit.label_at_start = label
    arthur.s1_greeting()
    return robot, log


def test_valid_llm_greeting_is_used_and_transparency_kept():
    p = FakePhraser({"welcome": "Look who's glowing tonight!", "question": "Good news to celebrate?", "gesture": "Wink"})
    robot, log = greet_with(p)
    assert robot.said[0].startswith("Look who's glowing tonight!")
    assert lines.TRANSPARENCY_PLAYFUL in robot.said[0]
    assert robot.said[0].endswith("Good news to celebrate?")
    assert log.kinds("say")[0]["source"] == "llm"
    assert p.requests[0]["style"] == "joke" and p.requests[0]["mood"] == "happy"


def test_timeout_falls_back_to_seed_and_logs_it():
    robot, log = greet_with(FakePhraser(None, "timeout"))
    assert log.kinds("say")[0]["source"] == "seed"
    assert log.kinds("fallback")[0]["value"] == "timeout"


def test_gesture_outside_library_falls_back():
    p = FakePhraser({"welcome": "Hi!", "question": "Drink?", "gesture": "ExpressAnger"})
    robot, log = greet_with(p)
    assert log.kinds("fallback")[0]["value"] == "invalid_output"
    assert log.kinds("say")[0]["source"] == "seed"


def test_missing_question_mark_falls_back():
    robot, log = greet_with(FakePhraser({"welcome": "Hi!", "question": "Tell me what you want."}))
    assert log.kinds("fallback")[0]["value"] == "invalid_output"


def test_too_long_falls_back():
    robot, log = greet_with(FakePhraser({"welcome": "word " * 40, "question": "Okay?"}))
    assert log.kinds("fallback")[0]["value"] == "invalid_output"


def test_llm_disabled_uses_seed_without_fallback_log():
    arthur, robot, log, clock = make([(0, "neutral")], llm_enabled=False)
    arthur.phraser = FakePhraser({"welcome": "x", "question": "y?"})
    arthur.state = "S1"; arthur.visit.label_at_start = "neutral"
    arthur.s1_greeting()
    assert not log.kinds("fallback")
    assert log.kinds("say")[0]["source"] == "seed"


def test_gemini_prompt_builds_without_network():
    from dialogue.llm import GeminiPhraser
    g = GeminiPhraser.__new__(GeminiPhraser)        # skip client creation
    prompt, schema = g._prompt({"task": "greeting", "mood": "sad", "style": "calm", "humour_allowed": False,
                                "seed_welcome": "Hey. Welcome in.", "seed_question": "Something warm?"})
    assert "Humour allowed: no" in prompt and "Something warm?" in prompt
    assert schema["required"] == ["welcome", "question"]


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
            return {"reply": "Fine works for me. Let's make it better - what can I pour you?"}, "ok"
        return {"reply": "Have a Negroni instead!"}, "ok"       # adds a drink -> rejected
    llm = FakeLLM(understand=[], rephrase=rephrase)
    arthur, robot, log = run_visit(llm, ["Fine.", "Mojito", "No."])
    assert "Fine works for me. Let's make it better - what can I pour you?" in robot.said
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
