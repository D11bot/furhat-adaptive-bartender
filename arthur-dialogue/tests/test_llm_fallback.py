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
