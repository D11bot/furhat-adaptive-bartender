"""S3 without LLM, S4 as a talk the LLM leads (it picks the drink from a list the code filtered and checks),
S6 upsell / replacement through the same talk (Julian, 2026-12-10)."""
from dialogue import lines, menu
from dialogue.llm import build_prompt
from dialogue.moods import Mood
from tests.helpers import make
from tests.test_llm_states import RecordingLLM, run_visit, u


class TalkLLM(RecordingLLM):
    """RecordingLLM + recommend(): scripted answers in order, then timeouts (-> scripted fallback)."""

    def __init__(self, talk=(), **kw):
        super().__init__(**kw)
        self.talk, self.asked = list(talk), []

    def recommend(self, request, timeout_s=3.0):
        self.asked.append(request)
        if not self.talk:
            return None, "timeout"
        a = self.talk.pop(0)
        return (a(request) if callable(a) else a), "ok"


def rec(drink, say):
    return {"action": "recommend", "drink": drink, "say": say, "remember": []}


def drinks(log, prefix):
    return [e["value"].split(":", 1)[1] for e in log.kinds("drink") if str(e["value"]).startswith(prefix)]


# ------------------------------------------------------------------ S3: no LLM
def test_s3_pours_a_menu_drink_without_any_llm_call():
    llm = TalkLLM()
    arthur, robot, log = run_visit(llm, ["Fine.", "A Mojito please", "No."])
    assert "One Mojito, coming right up." in robot.said
    assert not [r for r in llm.understood if r["state"] == "S3"]
    assert not llm.asked                                   # no S4 talk needed
    assert drinks(log, "served:") == ["Mojito"]


def test_s3_turn_taking_and_offtopic_lines_are_fixed():
    llm = TalkLLM(rephrase=lambda r: ({"reply": "LLM words this"}, "ok"))
    arthur, robot, log = run_visit(llm, ["Fine.", "Haha.", "What's the capital of Australia?", "I'd like a", "",
                                         "A Mojito", "No."])
    assert any(t.startswith(lines.OFFTOPIC_GENERIC) for t in robot.said)
    assert lines.STILL_THINKING["S3"] in robot.said
    assert not [r for r in llm.rephrased if r["state"] == "S3"]


# ------------------------------------------------------------------ S4: the LLM leads, the code checks
def test_drink_not_on_the_menu_goes_to_the_llm_and_is_served_after_yes():
    llm = TalkLLM(talk=[rec("Hugo Spritz", "No wine here, sorry. I can recommend the Hugo Spritz - light for a "
                                           "relaxed evening. Want one?"),
                        {"action": "serve", "drink": "Hugo Spritz", "say": "Coming right up!"}])
    arthur, robot, log = run_visit(llm, ["Fine.", "A glass of red wine", "Yes", "No."])
    first = llm.asked[0]
    assert first["guest"] == "A glass of red wine"
    assert any('"red wine" is not on the menu' in n and "Hugo Spritz" in n for n in first["notes"])
    line = next(t for t in robot.said if "I can recommend the Hugo Spritz" in t)
    assert line.endswith("Or the Virgin Hugo if you'd rather skip the alcohol. Want one?")   # added by Arthur
    assert "Coming right up!" in robot.said
    assert drinks(log, "served:") == ["Hugo Spritz"]
    assert "accepted" in [e["value"] for e in log.kinds("recommendation")]


def test_llm_cannot_recommend_alcohol_to_a_driver():
    llm = TalkLLM(talk=[rec("Sex on the Beach", "I can recommend the Sex on the Beach. Want one?")])
    arthur, robot, log = run_visit(llm, ["Fine.", "Something fruity, I'm driving", "Yes", "No."])
    assert not any("Sex on the Beach" in t and "Virgin" not in t for t in robot.said)
    assert "s4:invalid_output" in [e["value"] for e in log.kinds("fallback")]
    served = drinks(log, "served:")
    assert served and not menu.MENU[served[0]].alcohol
    tags = {line.split(" (")[0][2:]: line for line in llm.asked[0]["drinks"]}
    assert tags["Mojito"].endswith("[not now]") and "[recommend]" in tags["Virgin Mojito"]


def test_second_drink_in_a_recommendation_keeps_the_pick_with_a_fixed_sentence():
    llm = TalkLLM(talk=[rec("Mojito", "I can recommend the Mojito or the Negroni. Want one?")])
    arthur, robot, log = run_visit(llm, ["Fine.", "Surprise me", "Yes", "No."])
    assert not any("or the Negroni" in t for t in robot.said)
    assert any(t.startswith(lines.S4_PLAIN.format(drink="Mojito")) for t in robot.said)
    assert [(e["value"], e["why"]) for e in log.kinds("fallback") if e["value"].startswith("s4:")][0] == \
        ("s4:fixed_wording", "other_drink:Negroni")
    assert drinks(log, "served:") == ["Mojito"]


def test_unnamed_pick_keeps_the_pick_with_a_fixed_sentence():
    llm = TalkLLM(talk=[rec("Lagavulin 16", "How about something smoky instead?")])
    arthur, robot, log = run_visit(llm, ["Fine.", "Surprise me", "No", "No", "No."])
    assert any(t.startswith("I can recommend the Lagavulin 16.") for t in robot.said)


def test_serve_needs_a_real_yes():
    llm = TalkLLM(talk=[rec("Mojito", "I can recommend the Mojito. Want one?"),
                        {"action": "serve", "drink": "Mojito", "say": "Coming right up!"}])
    arthur, robot, log = run_visit(llm, ["Fine.", "Surprise me", "No thanks", "No", "No."])
    assert "Coming right up!" not in robot.said
    assert "Mojito" not in drinks(log, "served:")
    assert "declined" in [e["value"] for e in log.kinds("recommendation")]


def test_explanation_only_when_the_guest_asks():
    llm = TalkLLM(talk=[rec("Negroni", "I can recommend the Negroni - a classic for a calm evening. Want one?"),
                        {"action": "explain", "drink": "Negroni",
                         "say": "Gin, Campari and sweet vermouth - bitter and strong. Want one?"},
                        {"action": "serve", "drink": "Negroni", "say": "One Negroni, coming up."}])
    arthur, robot, log = run_visit(llm, ["Fine.", "Surprise me", "What's in it?", "Sounds good", "No."])
    assert [r["guest"] for r in llm.asked[:3]] == ["Surprise me", "What's in it?", "Sounds good"]
    assert llm.asked[2]["pending"] == "Negroni"
    assert drinks(log, "served:") == ["Negroni"]


def test_first_one_of_the_options_can_be_served():
    llm = TalkLLM(talk=[{"action": "options", "drink": "", "say": "I'd say the Mojito, the Negroni or the Pils. "
                                                                  "Which one?"},
                        {"action": "serve", "drink": "Pils", "say": "A cold Pils, coming up."}])
    arthur, robot, log = run_visit(llm, ["Fine.", "What do you have?", "the third one", "No."])
    assert drinks(log, "served:") == ["Pils"]


def test_offtopic_in_the_talk_is_answered_by_the_llm_and_counted():
    llm = TalkLLM(talk=[rec("Mojito", "I can recommend the Mojito. Want one?"),
                        {"action": "off_topic", "drink": "", "say": "Canberra, last I checked. So - the Mojito?"},
                        {"action": "serve", "drink": "Mojito", "say": "Coming right up!"}])
    arthur, robot, log = run_visit(llm, ["Fine.", "Surprise me", "What's the capital of Australia?", "Yes", "No."])
    assert "Canberra, last I checked. So - the Mojito?" in robot.said
    assert [e["value"] for e in log.kinds("offscript")] == ["S4:1"]
    assert [e["value"] for e in log.kinds("redirected")] == ["S4:1"]
    assert drinks(log, "served:") == ["Mojito"]


def test_turn_cap_hands_over_to_the_scripted_rules():
    ask = {"action": "ask", "drink": "", "say": "Beer or something stronger?"}
    llm = TalkLLM(talk=[ask, ask, ask, ask])
    arthur, robot, log = run_visit(llm, ["Fine.", "Surprise me", "Not sure", "Not sure", "Yes", "Yes", "No."],
                                   s4_max_turns=2)
    assert len(llm.asked) == 2
    assert any(str(e["value"]).startswith("recommend:") for e in log.kinds("strategy"))


def test_llm_timeout_uses_the_scripted_recommendation():
    arthur, robot, log = run_visit(TalkLLM(), ["Fine.", "Surprise me", "Yes", "No."])
    assert "s4:timeout" in [e["value"] for e in log.kinds("fallback")]
    assert drinks(log, "served:")


def test_no_alcohol_flag_from_the_llm_is_a_hard_limit():
    llm = TalkLLM(talk=[dict(rec("Mojito", "I can recommend the Mojito. Want one?"), no_alcohol=True)])
    arthur, robot, log = run_visit(llm, ["Fine.", "Haha.", "Something nice, I'm on antibiotics", "Yes", "No."])
    served = drinks(log, "served:")
    assert served and not menu.MENU[served[0]].alcohol


# ------------------------------------------------------------------ mood
def test_sad_guest_gets_beer_and_whiskey_first_and_no_cocktail_tag():
    arthur, robot, log, clock = make([(0, "sad")])
    arthur.phraser = TalkLLM()
    arthur.visit.mood = Mood.SAD
    lists = arthur._s4_lists()
    first = [menu.MENU[n].category for n in lists["rec"][:8]]
    assert set(first) <= {"beer", "whiskey", "liquor"}
    assert menu.MENU[lists["rec"][-1]].category in ("cocktail", "spritz", "longdrink")
    req = arthur._s4_request(None, lists)
    assert req["mood"] == "sad" and "beer, whiskey, liquor" in req["mood_fit"] and "Rather not" in req["mood_fit"]
    line = next(x for x in req["drinks"] if x.startswith("- Mojito"))
    assert "[not for this mood]" in line
    assert req["guest"].startswith("(nothing yet")


def test_baseline_gets_no_mood_hints():
    arthur, robot, log, clock = make([(0, "sad")], adaptive=False)
    arthur.phraser = TalkLLM()
    arthur.visit.mood = Mood.SAD
    req = arthur._s4_request(None, arthur._s4_lists())
    assert req["mood"] == "neutral" and req["mood_fit"] == ""
    assert not any("mood]" in x for x in req["drinks"])


def test_sad_guest_who_orders_in_the_answer_gets_kind_words_in_the_first_s4_line():
    llm = TalkLLM(talk=[rec("Franziskaner Weissbier", "A long day, then. I can recommend the Franziskaner Weissbier. "
                                                      "Want one?"),
                        {"action": "serve", "drink": "Franziskaner Weissbier", "say": "Coming right up."}])
    arthur, robot, log = run_visit(llm, ["I had a long day at work. Surprise me.", "Yes", "No."], label="sad")
    assert lines.S1_LOW["sad_talk"] in llm.asked[0]["situation"]       # the kind words go into the same line
    assert lines.S1_LOW["sad_talk"] not in robot.said
    assert llm.asked[0]["mood"] == "sad" and drinks(log, "served:") == ["Franziskaner Weissbier"]


def test_sad_guest_who_orders_without_an_llm_answer_hears_the_kind_words_first():
    arthur, robot, log = run_visit(TalkLLM(), ["I had a long day at work. Surprise me.", "Yes", "No."], label="sad")
    i = robot.said.index(lines.S1_LOW["sad_talk"])
    assert robot.said[i + 1].endswith("?")                              # then the scripted recommendation
    assert drinks(log, "served:")


def test_alias_counts_as_naming_the_drink():
    llm = TalkLLM(talk=[rec("Lagavulin 16", "Then I can recommend a big, smoky Lagavulin. Want one?")])
    arthur, robot, log = run_visit(llm, ["Fine.", "Something smoky", "No", "No", "No."])
    assert any("smoky Lagavulin" in t for t in robot.said)


def test_yes_to_a_virgin_drink_does_not_switch_alcohol_off():
    llm = TalkLLM(talk=[rec("Virgin Mojito", "I can recommend the Virgin Mojito. Want one?"),
                        dict({"action": "serve", "drink": "Virgin Mojito", "say": "Coming up."}, no_alcohol=True)])
    arthur, robot, log = run_visit(llm, ["Fine.", "Surprise me", "Yes", "No."])
    assert not [e for e in log.kinds("preference") if e["value"] == "alcohol=False"]


def test_recommend_prompt_is_complete():
    import re
    arthur, robot, log, clock = make([(0, "happy")])
    arthur.phraser = TalkLLM()
    arthur.visit.mood = Mood.HAPPY
    prompt, schema, temperature = build_prompt(dict(arthur._s4_request(None, arthur._s4_lists()), task="recommend"))
    assert not re.search(r"\{[a-z_]+\}", prompt) and "<!--" not in prompt
    assert "I can recommend the" in prompt and "[recommend]" in prompt and "Franziskaner Weissbier" in prompt
    assert schema["properties"]["action"]["enum"][0] == "recommend"


# ------------------------------------------------------------------ S6 through the same talk
def test_upsell_is_made_by_the_llm_and_no_ends_the_visit():
    llm = TalkLLM(talk=[rec("Aperol Spritz", "Since you're celebrating, I can recommend the Aperol Spritz next. "
                                             "Want one?"),
                        {"action": "nothing", "drink": "", "say": "No problem - enjoy your Mojito!"}])
    arthur, robot, log = run_visit(llm, ["Great, I just got promoted!", "A Mojito", "No thanks"], label="happy")
    assert "enjoying their Mojito" in llm.asked[0]["situation"]
    assert [e["value"] for e in log.kinds("upsell")] == ["offered:Aperol Spritz", "declined"]
    assert "No problem - enjoy your Mojito!" in robot.said
    assert log.kinds("script_complete")


def test_no_thanks_to_the_upsell_gets_no_second_offer():
    llm = TalkLLM(talk=[rec("Aperol Spritz", "Since you're celebrating, I can recommend the Aperol Spritz next. "
                                             "Want one?"),
                        rec("Hugo Spritz", "Then I can recommend the Hugo Spritz. Want one?")])
    arthur, robot, log = run_visit(llm, ["Great, I just got promoted!", "A Mojito", "No thanks"], label="happy")
    assert [e["value"] for e in log.kinds("upsell")] == ["offered:Aperol Spritz", "declined"]
    assert lines.CHECKBACK_NO["happy"] in robot.said and not any("Hugo Spritz" in t for t in robot.said)
    assert log.kinds("script_complete")


def test_upsell_yes_is_served():
    llm = TalkLLM(talk=[rec("Aperol Spritz", "I can recommend the Aperol Spritz next. Want one?"),
                        {"action": "serve", "drink": "Aperol Spritz", "say": "Another round, coming up!"},
                        {"action": "nothing", "drink": "", "say": "Enjoy!"}])
    arthur, robot, log = run_visit(llm, ["Great, I just got promoted!", "A Mojito", "Sure", "No.", "No."],
                                   label="happy")
    assert drinks(log, "served:")[:2] == ["Mojito", "Aperol Spritz"]
    assert "accepted" in [e["value"] for e in log.kinds("upsell")]


def test_replacement_goes_through_the_llm():
    llm = TalkLLM(talk=[rec("Vodka Soda", "Sorry about that. I can recommend the Vodka Soda - crisp, not sweet. "
                                          "Want one?"),
                        {"action": "serve", "drink": "Vodka Soda", "say": "Coming right up."}])
    arthur, robot, log = run_visit(llm, ["Fine.", "A Mojito", "Too sweet, something else?", "Yes", "No."])
    assert log.kinds("replacement")
    assert "does not like their Mojito" in llm.asked[0]["situation"]
    assert "Mojito" not in llm.asked[0]["drinks"][0]                      # not recommended again
    assert drinks(log, "served:") == ["Mojito", "Vodka Soda"]


def test_wishes_and_memory_reach_the_s4_talk():
    llm = TalkLLM(talk=[rec("Franziskaner Weissbier", "Fruity and not sweet - I can recommend the Franziskaner "
                                                      "Weissbier. Want one?"),
                        {"action": "serve", "drink": "Franziskaner Weissbier", "say": "Coming right up."}])
    arthur, robot, log = run_visit(llm, ["Fine.", "Something fruity, but not sweet", "Yes", "No."])
    req = llm.asked[0]
    assert "wants something fruity" in req["memory"] and "does not want anything sweet" in req["memory"]
    tags = {line.split(" (")[0][2:]: line for line in req["drinks"]}
    assert tags["Mojito"].endswith("[only if they ask]")                  # sweet: only if the guest names it
    assert "[recommend]" in tags["Franziskaner Weissbier"]
    assert drinks(log, "served:") == ["Franziskaner Weissbier"]


def test_turn_taking_in_the_s4_talk_goes_through_the_llm():
    def rephrase(r):
        return ({"reply": "Take your time - was that a yes?"}, "ok") if r["guide"] == "turn_taking" else (None, "timeout")
    llm = TalkLLM(talk=[rec("Mojito", "I can recommend the Mojito. Want one?"),
                        {"action": "serve", "drink": "Mojito", "say": "Coming right up!"}], rephrase=rephrase)
    arthur, robot, log = run_visit(llm, ["Fine.", "Surprise me", "I'd like the", "", "Yes", "No."])
    assert "Take your time - was that a yes?" in robot.said
    assert drinks(log, "served:") == ["Mojito"]


def test_something_else_takes_the_drink_off_the_list_before_the_llm_answers():
    llm = TalkLLM(talk=[rec("Glenmorangie Original", "I can recommend the Glenmorangie Original. Want one?"),
                        rec("Glenmorangie Original", "How about a smooth single malt instead?")])
    arthur, robot, log = run_visit(llm, ["Fine.", "Surprise me", "Something else maybe", "No", "No", "No."])
    second = llm.asked[1]
    assert second["pending"] is None and "said no to: Glenmorangie Original" in second["memory"]
    tags = {line.split(" (")[0][2:]: line for line in second["drinks"]}
    assert tags["Glenmorangie Original"].endswith("[only if they ask]")
    assert [e["why"] for e in log.kinds("fallback") if e["value"] == "s4:invalid_output"][0].startswith("not_allowed")
    assert [e["value"] for e in log.kinds("recommendation")].count("declined") >= 1


def test_missing_question_after_a_recommendation_is_added():
    llm = TalkLLM(talk=[rec("Mojito", "I can recommend the Mojito for a night like this."),
                        {"action": "serve", "drink": "Mojito", "say": "Coming right up!"}])
    arthur, robot, log = run_visit(llm, ["Fine.", "Surprise me", "Yes", "No."])
    assert any(t.startswith("I can recommend the Mojito for a night like this.") and t.endswith(lines.WANT_ONE)
               for t in robot.said)
    assert drinks(log, "served:") == ["Mojito"]


# ------------------------------------------------------------------ memory over the whole visit (S1 -> S7)
def test_facts_from_s2_and_the_s4_talk_reach_s6_and_s7():
    llm = TalkLLM(understand=[u("small_talk", speech_sentiment="positive", remember=["just got promoted"])],
                  talk=[dict(rec("Moscow Mule", "Ginger it is - I can recommend the Moscow Mule. Want one?"),
                             remember=["loves ginger"]),
                        {"action": "serve", "drink": "Moscow Mule", "say": "Coming right up."}])
    arthur, robot, log = run_visit(llm, ["Great, I just got promoted!", "Something with ginger, I love ginger",
                                         "Yes", "No thanks", "No."])
    after = [r for r in llm.rephrased if r["guide"] in ("S6", "S7")] + llm.asked[2:]
    assert after and any(r["guide"] == "S7" for r in llm.rephrased)
    for r in after:                                       # every LLM call after the S4 talk knows S2 and S4
        assert "just got promoted" in r["memory"] and "loves ginger" in r["memory"], r.get("guide")
        assert "already had: Moscow Mule" in r["memory"]
    s7 = [r for r in llm.rephrased if r["guide"] == "S7"][-1]
    said = [t["text"] for t in s7["history"]]
    assert "Great, I just got promoted!" in said                         # the whole visit, not the last 12 lines
    assert any("I can recommend the Moscow Mule" in t for t in said)
    assert [e["value"] for e in log.kinds("memory")] == ["just got promoted", "loves ginger"]


def test_occasion_said_with_a_direct_order_in_s3_is_kept():
    llm = TalkLLM()
    arthur, robot, log = run_visit(llm, ["Fine.", "A Mojito, it's my birthday!", "No."])
    assert any("is celebrating" in r["memory"] for r in llm.rephrased if r["guide"] in ("S6", "S7"))


def test_prompt_gets_the_whole_history():
    turns = [{"role": "customer" if i % 2 else "arthur", "text": f"line {i}"} for i in range(30)]
    prompt, _, _ = build_prompt({"task": "rephrase", "state": "S7", "mood": "neutral", "seed": "Bye now, friend.",
                                 "history": turns})
    assert "line 0" in prompt and "line 29" in prompt


def test_llm_pouring_a_category_order_at_once_becomes_a_plain_recommendation():
    """Real Gemini run: "A beer please" -> the LLM served the Weissbier without a yes. Keep the pick, but ask
    first, in the fixed words (no description)."""
    llm = TalkLLM(talk=[{"action": "serve", "drink": "Franziskaner Weissbier", "say": "Coming right up, a wheat beer."},
                        {"action": "serve", "drink": "Franziskaner Weissbier", "say": "Coming right up!"}])
    arthur, robot, log = run_visit(llm, ["Fine.", "A beer please", "Yes", "No."])
    line = next(t for t in robot.said if t.startswith(lines.S4_PLAIN.format(drink="Franziskaner Weissbier")))
    assert "Munich" not in line and line.endswith(lines.WANT_ONE)
    assert [(e["value"], e["why"]) for e in log.kinds("fallback") if e["value"].startswith("s4:")][0] == \
        ("s4:fixed_wording", "serve_without_yes")
    assert robot.said.index(line) < robot.said.index("Coming right up!")
    assert drinks(log, "served:") == ["Franziskaner Weissbier"]
