"""Julian's bug list (2026-12-10), the problems seen in his Furhat logs, turn-taking and the new drink list."""
from dialogue import lines, menu
from tests.helpers import make


def visit(timeline, answers, start="S1", seed=3, **cfg):
    arthur, robot, log, clock = make(timeline, answers=answers, seed=seed, **cfg)
    arthur.state = start
    arthur.visit.label_at_start = timeline[0][1]
    arthur.visit.face_seen = timeline[0][1] != "no_face"
    arthur.run(max_visits=1, until=600)
    return arthur, robot, log, " | ".join(robot.said)


def served(log):
    return [e["value"].split(":", 1)[1] for e in log.kinds("drink") if str(e["value"]).startswith("served:")]


def offered(log):
    return [e["value"].split(":", 1)[1] for e in log.kinds("strategy") if str(e["value"]).startswith("recommend:")]


# ---------------------------------------------------------------- the 7 bugs
def test_bug1_alcoholic_drink_ordered_without_alcohol_gets_the_alcohol_free_version():
    _, _, log, said = visit([(0, "neutral")], ["Fine.", "A Moscow Mule without alcohol, please.", "Yes.", "No."])
    assert "Moscow Mule" not in served(log)
    assert served(log) and not menu.MENU[served(log)[0]].alcohol
    assert "Without alcohol? Then the Virgin Mojito" in said


def test_bug2_upsell_yes_but_no_alcohol_or_driving_serves_alcohol_free():
    for answer in ("Yes, but no alcohol, please.", "Yes, but I'm driving."):
        arthur, _, log, said = visit([(0, "happy")], ["Great day!", "Mojito", answer, "No.", "No."])
        upsell = [e for e in log.kinds("upsell") if str(e["value"]).startswith("offered:")]
        assert upsell, said
        assert all(not menu.MENU[d].alcohol for d in served(log)[1:]), (answer, served(log))
        if "driving" in answer:
            assert arthur.visit.driving


def test_bug3_preferences_from_the_check_in_are_kept():
    arthur, _, log, said = visit([(0, "neutral")], ["I'm fine. I'd like something warm without alcohol.", "Surprise me.",
                                                    "Yes.", "No."])
    assert arthur.visit.prefs.get("alcohol") is False
    assert offered(log) and all(not menu.MENU[d].alcohol for d in offered(log))
    assert "Warm" not in said and "warm" not in said.replace("warming", "")    # no false "warm" claim


def test_bug4_negation_fruity_but_not_sweet():
    arthur, _, log, said = visit([(0, "neutral")], ["Fine.", "Something fruity, but not sweet.", "Yes.", "No."])
    assert arthur.visit.prefs.get("avoid") == ["sweet"] and "sweet" not in arthur.visit.prefs.get("taste", [])
    d = menu.MENU[offered(log)[0]]
    assert "sweet" not in d.taste and "Sweet and fruity" not in said


def test_bug5_mood_correction_switches_the_s2_branch():
    arthur, _, log, said = visit([(0, "sad")], ["I'm not sad, just tired.", "Good, thanks!", "Mojito", "No."])
    assert log.kinds("mood_correction")[0]["value"] == "unsure->neutral"      # said in S1: mood not fixed yet
    assert arthur.visit.mood_corrected and "S1->S2" in [e["value"] for e in log.kinds("state")]   # no sad skip
    assert lines.S1_LOW["sad_talk"] not in said and "skip_s2:sad" not in [e["value"] for e in log.kinds("strategy")]
    assert menu.role("comfort").name not in offered(log)


def test_bug6_hmm_is_not_a_yes():
    _, _, log, said = visit([(0, "neutral")], ["Fine.", "Surprise me.", "Hmm.", "", "Yes.", "No."])
    pending = offered(log)[0]
    assert lines.HESITATE.format(drink=pending) in said
    accepted = [i for i, e in enumerate(log.events) if e["kind"] == "recommendation" and e["value"] == "accepted"]
    hesitate = [i for i, e in enumerate(log.events) if e["kind"] == "say" and e["value"].startswith("No rush. The")]
    assert accepted and hesitate and hesitate[0] < accepted[0]          # asked again before taking the order


def test_bug7_too_sweet_something_else_offers_a_replacement():
    timeline = [(0, "neutral")]
    _, _, log, said = visit(timeline, ["Fine.", "Hugo Spritz", "It's too sweet. Can I have something else?", "Yes.", "No."])
    assert log.kinds("replacement") and "Sorry it's not your thing" in said
    replacement = offered(log)[-1]
    assert "sweet" not in menu.MENU[replacement].taste and replacement != "Hugo Spritz"
    assert served(log)[:2] == ["Hugo Spritz", replacement]


# ---------------------------------------------------------------- seen in the Furhat logs
def test_log_uh_yes_counts_as_yes():
    _, _, log, said = visit([(0, "neutral")], ["Fine.", "Surprise me.", "uh yes I'd like to have a drink", "No."])
    assert [e["value"] for e in log.kinds("recommendation")] == ["accepted"]


def test_log_which_one_do_you_recommend_explains_instead_of_repeating():
    _, robot, log, said = visit([(0, "neutral")], ["Fine.", "Surprise me.", "which one do you recommend", "Yes.", "No."])
    pending = menu.MENU[offered(log)[0]]
    assert pending.what in said
    assert said.count(lines.TRUST_ME) == 0


# ---------------------------------------------------------------- turn-taking
def test_unfinished_sentence_waits_for_the_rest():
    _, _, log, said = visit([(0, "neutral")], ["Fine.", "I'd like a", "Mojito", "No."])
    assert served(log)[0] == "Mojito"
    assert any(e.get("continued") for e in log.kinds("hear"))


def test_unfinished_sentence_then_silence_asks_if_that_was_all():
    _, _, log, said = visit([(0, "neutral")], ["Fine.", "Haha.", "I'd like a", "", "A Mojito.", "No."])
    assert lines.STILL_THINKING["S3"] in said and served(log)[0] == "Mojito"


def test_no_still_with_me_while_someone_is_talking():
    _, _, log, said = visit([(0, "neutral")], ["Fine.", "Haha.", "<murmur>", "Mojito", "No."])
    assert log.kinds("murmur") and not [e for e in log.kinds("silence") if e.get("state") == "S3"]
    assert lines.SILENCE_1["S3"] not in said


def test_order_silence_waits_longer_and_fits_the_question():
    arthur, _, log, said = visit([(0, "neutral")], ["Fine.", "Haha.", "", "Mojito", "No."])
    assert lines.SILENCE_1["S3"] in said and "No rush. Take your time." not in said
    assert arthur.cfg.think_silence_s > arthur.cfg.silence_s and arthur.cfg.end_speech_s > 1.0


# ---------------------------------------------------------------- Julian's drink list and house picks
def test_house_picks_for_categories():
    for ask, pick in (("I'd like a beer", "Franziskaner Weissbier"), ("Something with vodka", "Moscow Mule"),
                      ("Some liquor, please", "Hennessy"), ("A cocktail", "Mojito")):
        _, _, log, said = visit([(0, "neutral")], ["Fine.", ask, "Yes.", "No."])
        assert offered(log)[0] == pick, (ask, offered(log))
        assert served(log)[0] == pick


def test_serving_is_hard_coded_and_this_time_only_from_the_second_drink():
    _, robot, log, said = visit([(0, "happy")], ["Great day!", "Mojito", "Yes!", "No.", "No."], seed=5)
    serves = [t for t in robot.said if t.startswith(lines.SERVE)]
    assert serves and lines.SERVE_TIP_AGAIN not in serves[0]
    assert all(any(t.endswith(tip.format(drink=d)) for tip in lines.SERVE_TIPS + (lines.SERVE_TIP_AGAIN,)
                   for d in menu.MENU) for t in serves)


def test_drink_list_is_consistent():
    assert len(menu.MENU) >= 25
    for d in menu.MENU.values():
        assert d.what and d.taste and d.best_for, d.name
        if d.alcohol:
            assert not menu.non_alcoholic(d).alcohol, d.name
    for cat in menu.HOUSE:
        assert menu.house_pick(cat) is not None
    assert menu.find("hello there") is None                 # whole words only ("hell" is not Helles)
    assert menu.find("a virgin mojito please").name == "Virgin Mojito"
