"""Part 2: LLM per state (S1, S2, S4, S6, S7 + turn-taking), drink facts, memory, instruction files, jokes."""
import os
import re

from dialogue import lines, menu
from dialogue.llm import GUIDES, PERSONA, build_prompt, load_prompt
from dialogue.state_machine import Arthur
from tests.helpers import make


class RecordingLLM:
    """Like GeminiPhraser: records every request. understand: scripted list (then rules), rephrase: function."""

    def __init__(self, understand=None, rephrase=None, joke=None):
        self.u, self.r, self.j = list(understand or []), rephrase, joke
        self.understood, self.rephrased, self.jokes = [], [], []

    def phrase(self, request, timeout_s=3.0):
        return None, "timeout"

    def understand(self, request, timeout_s=3.0):
        self.understood.append(request)
        return (self.u.pop(0), "ok") if self.u else (None, "timeout")

    def rephrase(self, request, timeout_s=3.0):
        self.rephrased.append(request)
        return self.r(request) if self.r else (None, "timeout")

    def joke(self, request, timeout_s=3.0):
        self.jokes.append(request)
        return self.j(request) if self.j else (None, "timeout")


def run_visit(llm, answers, label="neutral", **cfg):
    arthur, robot, log, clock = make([(0, label)], answers=answers, **cfg)
    arthur.phraser = llm
    arthur.state = "S1"
    arthur.visit.label_at_start = label
    arthur.visit.face_seen = True
    arthur.run(max_visits=1, until=400)
    return arthur, robot, log


def u(intent, **kw):
    return dict({"intent": intent, "speech_sentiment": "neutral"}, **kw)


# ------------------------------------------------------------------ instruction files
def test_every_prompt_builds_without_unfilled_placeholders():
    reqs = [
        {"task": "greeting", "mood": "happy", "style": "joke", "humour_allowed": True,
         "seed_welcome": "Hi.", "seed_question": "Drink?"},
        {"task": "understand", "state": "S3", "question": "What can I pour you?", "pending": None, "mood": "neutral",
         "memory": ["is celebrating"], "history": [{"role": "arthur", "text": "Hi."}], "utterance": "a beer"},
        {"task": "joke", "style": "puns", "mood": "happy", "drink": "Mojito", "memory": [], "used": []},
    ] + [{"task": "rephrase", "state": "S4", "guide": g, "mood": "neutral", "humour_allowed": False,
          "memory": ["wants no alcohol"], "facts": [menu.MENU["Mojito"].to_fact()], "seed": "A Mojito?"}
         for g in GUIDES]
    for r in reqs:
        prompt, schema, temperature = build_prompt(r)
        assert not re.search(r"\{[a-z_]+\}", prompt), (r["task"], re.findall(r"\{[a-z_]+\}", prompt))
        assert "<!--" not in prompt
    assert "Smile" in PERSONA and "{gestures}" not in PERSONA


def test_understand_prompt_has_julians_menu_by_category_and_memory():
    p, _, temperature = build_prompt({"task": "understand", "state": "S3", "question": "?", "mood": "neutral",
                                      "memory": ["had a long day at work"], "utterance": "a beer"})
    assert "beer: Franziskaner Weissbier" in p and "Virgin Mojito (no alcohol)" in p
    assert "had a long day at work" in p and '"complete"' in p and '"remember"' in p
    assert temperature < 0.5


def test_state_guides_are_separate_files():
    assert "S4 recommend" in load_prompt("S4_recommend")
    p, _, _ = build_prompt({"task": "rephrase", "state": "S7", "mood": "sad", "seed": "Take care."})
    assert "S7 farewell" in p and "Humour allowed: no" in p


# ------------------------------------------------------------------ who speaks with the LLM
def test_llm_words_lines_only_in_s1_s2_s4_s6_s7():
    llm = RecordingLLM()
    run_visit(llm, ["Fine.", "Mojito", "No."])
    stages = {r["guide"] for r in llm.rephrased}
    assert "S3" not in stages and "S5" not in stages and "S0" not in stages
    assert {"S2", "S6"} <= stages


def test_s4_recommendation_gets_drink_facts_and_memory():
    llm = RecordingLLM()
    arthur, robot, log = run_visit(llm, ["Fine.", "Something fruity, but not sweet", "Yes", "No."])
    rec = next(r for r in llm.rephrased if r["guide"] == "S4")
    assert rec["facts"] and all(":" in f for f in rec["facts"])
    named = Arthur._names_in(rec["seed"])
    assert all(any(f.startswith(n) for f in rec["facts"]) for n in named)
    assert "wants something fruity" in rec["memory"] and "does not want anything sweet" in rec["memory"]


def test_llm_recommendation_is_used_when_valid():
    def rephrase(req):
        if req["guide"] == "S4":
            names = sorted(Arthur._names_in(req["seed"]))
            return {"reply": "Fruity, not sweet, that's the " + " - or the ".join(names) + ". Fancy one?"}, "ok"
        return None, "timeout"
    llm = RecordingLLM(rephrase=rephrase)
    arthur, robot, log = run_visit(llm, ["Fine.", "Something fruity, but not sweet", "Yes", "No."])
    assert any(t.startswith("Fruity, not sweet, that's the") for t in robot.said)
    assert any(e["source"] == "llm" for e in log.kinds("say"))


def test_turn_taking_question_goes_through_llm_even_in_s3():
    def rephrase(req):
        if req["guide"] == "turn_taking":
            return {"reply": "Take your time - anything in mind yet?"}, "ok"
        return None, "timeout"
    llm = RecordingLLM(rephrase=rephrase)
    arthur, robot, log = run_visit(llm, ["Fine.", "I'd like a", "", "A Mojito", "No."])
    assert "Take your time - anything in mind yet?" in robot.said
    assert log.kinds("incomplete")


def test_farewell_may_mention_the_drink_they_had_but_no_new_one():
    def rephrase(req):
        if req["guide"] == "S7":
            return {"reply": "Enjoy the rest of your Mojito, and have a good evening!"}, "ok"
        return None, "timeout"
    arthur, robot, log = run_visit(RecordingLLM(rephrase=rephrase), ["Fine.", "Mojito", "No."])
    assert robot.said[-1] == "Enjoy the rest of your Mojito, and have a good evening!"

    def pushy(req):
        if req["guide"] == "S7":
            return {"reply": "Bye! Next time try the Negroni."}, "ok"
        return None, "timeout"
    arthur, robot, log = run_visit(RecordingLLM(rephrase=pushy), ["Fine.", "Mojito", "No."])
    assert "Negroni" not in robot.said[-1]


def test_drink_names_are_matched_longest_first():
    assert Arthur._names_in("the Virgin Mojito") == {"Virgin Mojito"}
    assert Arthur._names_in("a Mojito or a Virgin Mojito") == {"Mojito", "Virgin Mojito"}
    assert not Arthur._valid_rephrase("The Virgin Mojito?", "The Mojito?")


# ------------------------------------------------------------------ memory
def test_facts_from_understanding_are_remembered_and_passed_on():
    llm = RecordingLLM(understand=[
        u("small_talk", speech_sentiment="positive", remember=["is celebrating a promotion"]),
        u("order", drink="Mojito"),
        u("decline")])
    arthur, robot, log = run_visit(llm, ["Great, I just got promoted!", "A Mojito", "No."])
    assert "is celebrating a promotion" in arthur.visit.memory or "is celebrating a promotion" in llm.understood[-1]["memory"]
    assert any("is celebrating a promotion" in r["memory"] for r in llm.rephrased if r["guide"] in ("S6", "S7"))


def test_declined_drink_is_remembered_and_not_offered_again():
    arthur, robot, log = run_visit(RecordingLLM(), ["Fine.", "Surprise me", "No", "Surprise me", "Yes", "No."])
    first = log.kinds("strategy")
    recs = [e["value"].split(":", 1)[1] for e in first if str(e["value"]).startswith("recommend:")]
    assert recs and recs[0] in arthur.visit.declined
    assert recs.count(recs[0]) == 1


# ------------------------------------------------------------------ understanding: new fields
def test_llm_category_order_gets_the_house_pick():
    llm = RecordingLLM(understand=[u("small_talk"), u("order_category", category="beer"), u("accept"), u("decline")])
    arthur, robot, log = run_visit(llm, ["Fine.", "Just a beer", "Yes", "No."])
    assert any("Franziskaner Weissbier" in t for t in robot.said)


def test_llm_avoid_and_complete_fields_are_used():
    arthur, robot, log, clock = make([(0, "neutral")])
    arthur.phraser = RecordingLLM(understand=[u("preference", preferences={"taste": ["fruity"], "avoid": ["sweet"]},
                                                complete=False, remember=["drives home later", "x " * 20])])
    nlu = arthur.understand("fruity but not sweet and", "S3", "?")
    assert nlu.preferences["taste"] == ["fruity"] and nlu.preferences["avoid"] == ["sweet"]
    assert nlu.complete is False and nlu.remember == ["drives home later"]


def test_whats_in_a_named_drink_explains_it_instead_of_ordering():
    arthur, robot, log = run_visit(RecordingLLM(), ["Fine.", "What's in a Negroni?", "Yes", "No."])
    assert any(menu.MENU["Negroni"].what in t for t in robot.said)
    assert not any(t.startswith("One Negroni") for t in robot.said)
    assert "served:Negroni" in [e["value"] for e in log.kinds("drink")]


# ------------------------------------------------------------------ jokes
def test_llm_joke_in_the_bandits_style_when_switched_on():
    llm = RecordingLLM(joke=lambda r: ({"joke": "I'd raise a glass to you, but I'm a bit short on arms."}, "ok"))
    arthur, robot, log = run_visit(llm, ["Fine.", "Mojito", "No."], label="happy", llm_jokes=True)
    assert llm.jokes, "the happy visit has a joke slot after serving"
    assert "I'd raise a glass to you, but I'm a bit short on arms." in robot.said
    assert llm.jokes[0]["style"] in ("puns", "self_irony", "teasing", "absurd")
    assert llm.jokes[0]["drink"] == "Mojito"


def test_llm_joke_naming_another_drink_falls_back_to_the_fixed_list():
    from dialogue.humour import JOKES
    llm = RecordingLLM(joke=lambda r: ({"joke": "Have a Negroni, it's funnier."}, "ok"))
    arthur, robot, log = run_visit(llm, ["Fine.", "Mojito", "No."], label="happy", llm_jokes=True)
    assert not any("Negroni, it's funnier" in t for t in robot.said)
    assert llm.jokes
    fixed = {j for js in JOKES.values() for j in js}
    assert any(t in fixed for t in robot.said)
    assert "invalid_output" in [e["value"] for e in log.kinds("fallback")]


def test_jokes_stay_fixed_without_the_switch():
    llm = RecordingLLM(joke=lambda r: ({"joke": "LLM joke"}, "ok"))
    run_visit(llm, ["Fine.", "Mojito", "No."], label="happy")
    assert not llm.jokes


# ------------------------------------------------------------------ .env
def test_env_file_is_read_without_overriding_real_variables(tmp_path, monkeypatch):
    import run_arthur
    env = tmp_path / ".env"
    env.write_text("# comment\nGEMINI_API_KEY=abc123\nGEMINI_MODEL=\"gemini-x\"\n", encoding="utf-8")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_MODEL", "already-set")
    run_arthur.load_env(str(env))
    assert os.environ["GEMINI_API_KEY"] == "abc123" and os.environ["GEMINI_MODEL"] == "already-set"


def test_no_key_means_no_llm(monkeypatch, capsys):
    import run_arthur
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert run_arthur.make_phraser("auto") is None
    assert "no GEMINI_API_KEY" in capsys.readouterr().out


# ------------------------------------------------------------------ found in the end-to-end check
def test_yes_to_a_second_alcoholic_recommendation_is_served_as_recommended():
    """The two-suggestion budget limits what Arthur SUGGESTS, not what the guest says yes to."""
    arthur, robot, log = run_visit(RecordingLLM(), ["I had a long day at work.", "Something fruity, but not sweet",
                                                    "Yes", "No."], label="sad")
    served = [e["value"] for e in log.kinds("drink") if str(e["value"]).startswith("served:")]
    rec = [e["value"].split(":", 1)[1] for e in log.kinds("strategy") if str(e["value"]).startswith("recommend:")]
    assert served == [f"served:{rec[-1]}"]


def test_sad_guests_and_soft_drinks_only_get_take_your_time():
    arthur, robot, log = run_visit(RecordingLLM(), ["I had a long day at work.", "Something without alcohol",
                                                    "Yes", "No."], label="sad")
    serve = next(t for t in robot.said if t.startswith(lines.SERVE))
    assert serve == f"{lines.SERVE} {lines.SERVE_TIPS[0]}"


def test_angry_guest_is_asked_for_the_order_only_once():
    arthur, robot, log = run_visit(RecordingLLM(), ["Terrible day.", "Whatever.", "Yes", "No."], label="angry")
    assert not robot.said[1].startswith("What can I get you")


def test_article_before_vowel_drinks():
    arthur, robot, log = run_visit(RecordingLLM(), ["I passed my exam!", "Surprise me", "Yes", "Yes", "No thanks"],
                                   label="happy")
    assert not any(re.search(r"\ba [AEIOU]", t) for t in robot.said)


def test_a_beer_maybe_is_a_finished_sentence():
    from dialogue.nlu import RuleNLU
    r = RuleNLU().understand("Hmm, a beer maybe", "S3")
    assert r.complete and r.intent == "order_category" and r.category == "beer"
    assert RuleNLU().understand("Maybe the", "S3").complete is False


# ------------------------------------------------------------------ first real Gemini run (2026-12-10)
def test_leaked_gesture_names_and_stage_directions_are_removed():
    assert Arthur._clean_reply("‐‐Thoughtful Take care of yourself tonight.") == "Take care of yourself tonight."
    assert Arthur._clean_reply("*smiles* Here you go!") == "Here you go!"
    assert Arthur._clean_reply("Thoughtful choice, that one.") == "Thoughtful choice, that one."


class _Err(Exception):
    def __init__(self, code):
        super().__init__(f"{code} error")
        self.code = code


def _phraser(answers):
    """GeminiPhraser without network: the fake client answers / raises in order and records the model."""
    from concurrent.futures import ThreadPoolExecutor
    from dialogue.llm import GeminiPhraser
    g = GeminiPhraser.__new__(GeminiPhraser)
    g.model, g.models, g._cool, g.no_thinking = "lite", ["lite", "flash"], {}, set()
    g.thinking_override, g.last_model, g._pool = None, "lite", ThreadPoolExecutor(max_workers=1)
    used = []

    class Resp:
        def __init__(self, text):
            self.text = text

    class Models:
        def generate_content(self, model, contents, config):
            used.append(model)
            a = answers.pop(0)
            if isinstance(a, Exception):
                raise a
            return Resp(a)

    g.client = type("C", (), {"models": Models()})()
    return g, used


def test_overloaded_model_asks_the_backup_at_once_and_keeps_it_for_a_while():
    g, used = _phraser([_Err(503), '{"reply": "Hi!"}', '{"reply": "Again"}'])
    assert g.rephrase({"state": "S2", "seed": "Hello there friend."})[0] == {"reply": "Hi!"}
    assert g.rephrase({"state": "S2", "seed": "Hello there friend."})[0] == {"reply": "Again"}
    assert used == ["lite", "flash", "flash"] and g.last_model == "flash"


def test_both_models_down_falls_back_to_the_script():
    g, used = _phraser([_Err(429), _Err(429)])
    data, reason = g.rephrase({"state": "S2", "seed": "Hello there friend."})
    assert data is None and reason.startswith("error") and used == ["lite", "flash"]


def test_llm_may_not_add_a_question_to_a_statement():
    assert not Arthur._valid_rephrase("Great choice. Well, my choice, but you agreed.",
                                      "Great choice. Well, my choice, but you agreed. Ready to pour?")
    assert Arthur._valid_rephrase("Fine is a fine start. What can I pour you? I'm happy to recommend something.",
                                  "Fine works. What can I pour you?")


def test_long_day_is_negative():
    from dialogue.nlu import RuleNLU
    assert RuleNLU().understand("Long day at work, honestly.", "S2").sentiment == "negative"


def test_ping_tries_the_backup_and_stops_on_a_bad_key():
    g, used = _phraser([_Err(429), '{"reply": "Hi!"}'])
    ok, seconds, error = g.ping(timeout_s=2)
    assert ok and used == ["lite", "flash"]
    g, used = _phraser([Exception("400 API key not valid")])
    ok, seconds, error = g.ping(timeout_s=2)
    assert not ok and "API key" in error and used == ["lite"]


def test_lowercase_drink_names_count():
    assert Arthur._valid_rephrase("A Mojito? Or the Water if you'd rather skip the alcohol. Want one?",
                                  "A Mojito, or water if you'd rather skip the alcohol. Want one?")


def test_passing_the_driving_test_is_not_driving():
    from dialogue.nlu import RuleNLU
    r = RuleNLU().understand("I just passed my driving test!", "S2")
    assert not r.driving and r.preferences.get("alcohol") is not False and r.sentiment == "positive"
    assert RuleNLU().understand("Yes, but I'm driving", "S4").driving


def test_three_models_are_tried_in_order():
    g, used = _phraser([_Err(503), _Err(503), '{"reply": "Hi!"}'])
    g.models = ["lite", "lite31", "flash"]
    assert g.rephrase({"state": "S2", "seed": "Hello there friend."})[0] == {"reply": "Hi!"}
    assert used == ["lite", "lite31", "flash"]
