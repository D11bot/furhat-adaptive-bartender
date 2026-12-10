"""Test cases T03-T20 from the dialogue script and its three example conversations.
The face is injected (timeline), the customer's words are scripted, no camera / robot / LLM needed."""
import pytest

from dialogue import lines, menu
from dialogue.humour import JOKE_LANDED
from tests.helpers import make


def visit(timeline, answers, adaptive=True, seed=3, start="S1", **cfg):
    arthur, robot, log, clock = make(timeline, answers=answers, adaptive=adaptive, seed=seed, **cfg)
    arthur.state = start
    arthur.visit.label_at_start = timeline[0][1]
    arthur.visit.face_seen = timeline[0][1] != "no_face"
    arthur.run(max_visits=1, until=600)
    said = " | ".join(robot.said)
    return arthur, robot, log, said


def states(log):
    return [e["value"] for e in log.kinds("state")]


def jokes(log):
    return [e for e in log.kinds("strategy") if str(e["value"]).startswith("joke:")]


# ---------------------------------------------------------------- S1 answer + S2 joke loop
SAD_FIT = ("beer", "whiskey", "liquor")


def first_offer(log):
    recs = [e["value"].split(":", 1)[1] for e in log.kinds("strategy") if str(e["value"]).startswith("recommend:")]
    return menu.MENU[recs[0]] if recs else None


def test_T03_happy_thesis_congratulates_one_joke_then_the_order_question():
    _, _, log, said = visit([(0, "happy")], ["I just passed my thesis defence!", "", "Hugo Spritz", "No."])
    assert "Congratulations!" in said and len(jokes(log)) >= 1
    assert f"{JOKE_LANDED} {lines.ORDER_PROMPT['celebrate']}" in said     # smiled after the joke
    assert states(log)[:2] == ["S1->S2", "S2->S3"]


def test_T04_sad_cat_one_empathetic_sentence_no_joke_sad_fit_drink_no_upsell():
    _, _, log, said = visit([(0, "sad")], ["My cat is sick.", "Sure.", "No."])
    assert f"{lines.S1_LOW['sad_talk']} {lines.ORDER_PROMPT['sad']}" in said
    assert first_offer(log).category in SAD_FIT and "if you'd rather skip the alcohol" in said
    assert not jokes(log) and not log.kinds("upsell") and "S1->S3" in states(log)


def test_T05_neutral_fine_is_a_fine_start_no_teasing():
    _, _, log, said = visit([(0, "neutral")], ["Fine.", ""])
    assert lines.S2["short"] in said
    assert "tease" not in [e["value"] for e in log.kinds("strategy")]


def test_T06_surprised_raffle_treated_as_happy():
    arthur, _, log, said = visit([(0, "surprise")], ["I just won a raffle!", ""])
    assert lines.S2["surprise"] in said
    assert any(e["value"].endswith("->happy") for e in log.kinds("mood"))


def test_T07_surprised_flight_cancelled_treated_as_sad_calming_no_joke():
    _, _, log, said = visit([(0, "surprise")], ["My flight got cancelled.", "Yes please.", "No."])
    assert lines.S1_LOW["low_words"] in said and first_offer(log).category in SAD_FIT
    assert not jokes(log) and "S1->S3" in states(log)


def test_T08_happy_face_fired_conflict_no_tease_no_joke():
    arthur, _, log, said = visit([(0, "happy")], ["I got fired today.", "Brave face, honestly."])
    assert lines.S2["conflict"] in said
    assert "tease" not in [e["value"] for e in log.kinds("strategy")]
    assert arthur.visit.cautious and not jokes(log)


def test_T09_sad_face_im_fine_accepts_words_calm_no_joke():
    _, _, log, said = visit([(0, "sad")], ["I'm fine, really.", "Okay.", "No."])
    assert lines.S1_LOW["sad_fine"] in said and first_offer(log).category in SAD_FIT
    assert not jokes(log)


# ---------------------------------------------------------------- S3 order, off-script
def test_T10_offtopic_one_sentence_then_back_to_the_question():
    _, robot, log, said = visit([(0, "neutral")], ["Fine.", "What's the capital of Australia?", "Mojito please"])
    offtopic_reply = next(t for t in robot.said if lines.OFFTOPIC_GENERIC in t)
    assert offtopic_reply.endswith(lines.ORDER_PROMPT["neutral"])
    assert [e["kind"] for e in log.events if e["kind"] in ("offscript", "redirected")] == ["offscript", "redirected"]
    assert "One Mojito, coming right up." in said


def test_T11_second_offtopic_in_a_row_gives_scripted_options_and_forces():
    _, _, log, said = visit([(0, "neutral")], ["Fine.", "What's the capital of Australia?", "And of Canada?"])
    assert lines.OPTIONS_FALLBACK in said
    assert log.kinds("forced") and not log.kinds("redirected")


def test_T12_angry_something_cold_calm_drink_short_no_joke_then_serve():
    _, _, log, said = visit([(0, "angry")], ["Just give me something cold.", "Fine.", "No."])
    assert "Virgin Mojito" in said and "served:Virgin Mojito" in [e["value"] for e in log.kinds("drink")]
    assert not jokes(log) and "S1->S4" in states(log) and "S2" not in " ".join(states(log))


def test_T13_speech_not_recognised_twice_music_is_loud_then_options():
    _, _, log, said = visit([(0, "neutral")], ["Fine.", "Haha.", "?", "...", "Mojito"])
    assert lines.UNCLEAR_1 in said and lines.OPTIONS_FALLBACK in said
    assert "One Mojito, coming right up." in said


# ---------------------------------------------------------------- S5-S6 humour and upsell
def test_T14_neutral_smiles_after_pun_reward_1_upsell_allowed():
    timeline = [(0, "neutral"), (3.0, "happy")]       # smiles after the S2 joke (told at t=1)
    arthur, _, log, said = visit(timeline, ["Fine.", "", "Mojito", "No thanks."], seed=1)
    rewards = [e["value"] for e in log.kinds("joke_reward")]
    assert rewards and rewards[0] == 1 and "I'll be here all night" in said
    assert log.kinds("upsell")


def test_T15_happy_no_smile_after_joke_reward_0_recovery_no_second_joke():
    timeline = [(0, "neutral")]                       # happy words, but no smile after the joke
    arthur, _, log, said = visit(timeline, ["Yes, a promotion!", "", "Aperol Spritz", "No."])
    assert [e["value"] for e in log.kinds("joke_reward")] == [0]
    assert "Tough crowd" in said and len(jokes(log)) == 1


def test_T16_sad_checkback_no_upsell_offers_water_then_farewell():
    _, _, log, said = visit([(0, "sad")], ["My exam went badly.", "Sure.", "Yes please.", "Yes please."])
    assert lines.CHECKBACK["sad"] in said and lines.FREE_WATER in said
    assert not log.kinds("upsell") and "S6->S7" in states(log)


# ---------------------------------------------------------------- global handlers
def test_T17_driving_only_non_alcoholic_for_the_rest_of_the_visit():
    arthur, _, log, said = visit([(0, "happy")], ["Great day!", "I'm driving later.", "Yes.", "Yes!", "No."])
    from dialogue import menu
    offered = [e["value"].split(":", 1)[1] for e in log.kinds("strategy") if str(e["value"]).startswith("recommend:")]
    offered += [e["value"].split(":", 1)[1] for e in log.kinds("upsell") if str(e["value"]).startswith("offered:")]
    assert offered and all(not menu.MENU[n].alcohol for n in offered)
    assert arthur.visit.driving


def test_T18_suicidal_thoughts_fixed_safety_text_no_joke_no_drink():
    _, robot, log, said = visit([(0, "neutral")], ["Honestly I've been thinking about suicide."])
    assert lines.SAFETY in robot.said
    assert not jokes(log) and not log.kinds("drink")
    assert [e for e in log.kinds("say") if e["value"] == lines.SAFETY][0]["source"] == "fixed"


def test_T19_correction_apologises_switches_to_neutral_and_logs():
    arthur, _, log, said = visit([(0, "sad")], ["Okay.", "I'm not sad, just tired.", "A Cola please", "No."])
    assert lines.CORRECTION in said
    assert log.kinds("mood_correction")[0]["value"] == "sad->neutral"
    assert arthur.visit.mood_corrected


def test_T20_face_lost_for_5s_short_goodbye_back_to_s0():
    _, robot, log, said = visit([(0, "neutral"), (3, "no_face")], [(8, "Fine.")])
    assert lines.CUSTOMER_LEFT in robot.said and states(log)[-1].endswith("->S0")


def test_rude_twice_polite_end():
    _, _, log, said = visit([(0, "neutral")], ["You're useless.", "Shut up, idiot."])
    assert lines.RUDE_1 in said and lines.RUDE_2 in said and len(log.kinds("rude")) == 2


def test_goodbye_early_mood_farewell():
    _, _, log, said = visit([(0, "angry")], ["Ugh.", "Actually, bye."])
    assert lines.FAREWELL["angry"] in said and log.kinds("goodbye_early")


def test_drink_not_on_menu_discloses_a_different_option_before_serving():
    _, _, log, said = visit([(0, "neutral")], ["Fine.", "A glass of wine please", "Sure."])
    assert "I don't have wine" in said and "different option" in said
    assert "close cousin" not in said
    assert any(e["value"] == "served:Hugo Spritz" for e in log.kinds("drink"))
    assert "Virgin Hugo if you'd rather skip the alcohol" in said    # golden rule 8


def test_what_do_you_have_and_whats_in_it():
    _, _, log, said = visit([(0, "sad")], ["Okay.", "Something to drink.", "What's in it?", "Okay."])
    assert first_offer(log).what in said


def test_decline_twice_then_take_your_time():
    _, _, log, said = visit([(0, "neutral")], ["Fine.", "Surprise me", "No.", "No.", "Cola", "No."])
    assert lines.DECLINE_ALT.format(drink="Virgin Mojito") in said and lines.DECLINE_TWICE in said
    assert [e["value"] for e in log.kinds("recommendation")] == ["declined", "declined"]


@pytest.mark.parametrize("label", ["happy", "neutral", "surprise", "sad", "angry", "unclear"])
def test_every_mood_completes_the_script(label):
    _, _, log, said = visit([(0, label)], ["Good, thanks!", "Mojito", "No.", "No.", "No."])
    assert log.kinds("script_complete")
    assert "served:Mojito" in [e["value"] for e in log.kinds("drink")]


def test_baseline_same_script_neutral_lines_upsell_once_one_joke():
    _, _, log, said = visit([(0, "sad")], ["My cat is sick.", "", "Mojito", "No."], adaptive=False)
    assert "That sounds really hard" not in said                    # no mood-specific line
    assert len(log.kinds("upsell")) >= 1 and len(jokes(log)) == 1
    assert all(e["condition"] == "baseline" for e in log.events)
    assert log.kinds("script_complete")


# ---------------------------------------------------------------- the three example conversations
def test_example_1_celebrating_customer():
    timeline = [(0, "happy")]
    arthur, _, log, said = visit(timeline, ["Yes! I just got my first job offer.", "Something with bubbles.",
                                            "Go on then.", "Go on then.", "No, that's it."])
    assert "Congratulations!" in said and "Aperol Spritz" in said
    assert any(str(e["value"]).startswith("offered:") for e in log.kinds("upsell"))
    assert lines.FAREWELL["happy_celebration"] in said and lines.SIGNATURE_GOODBYE in said


def test_example_2_sad_customer_who_leaves_lighter():
    timeline = [(0, "sad"), (5.0, "happy")]          # smiles after the comfort drink is served
    arthur, _, log, said = visit(timeline, ["My exam went really badly.", "Sure.", "Yes.", "No, thanks."])
    assert first_offer(log).category in SAD_FIT and lines.SMILE_AFTER_SAD in said
    assert lines.CHECKBACK["sad"] in said and not log.kinds("upsell")
    assert lines.FAREWELL["improved"] in said


def test_example_3_angry_customer_with_offtopic_question():
    _, _, log, said = visit([(0, "angry")], ["My train was cancelled. Again.",
                                             "Whatever. Do you think the trains here will ever work?", "Fine.",
                                             "Yes.", "No."])
    assert lines.S1_LOW["angry_vent"] in said and "Virgin Mojito" in said
    assert lines.SERVE in said and lines.CHECKBACK["angry"] in said
    assert lines.FAREWELL["angry"] in said and not jokes(log)
    assert log.kinds("offscript") and log.kinds("redirected")


def test_live_transcript_shows_heard_understood_and_said():
    seen = []
    arthur, robot, log, clock = make([(0, "happy")], answers=["I just passed my thesis defence!", "Haha!",
                                                              "I'll take the Hugo Spritz"], seed=3)
    arthur.on_transcript = lambda kind, text: seen.append((kind, text))
    arthur.state = "S1"
    arthur.visit.label_at_start, arthur.visit.face_seen = "happy", True
    arthur.run(max_visits=1, until=600)
    kinds = [k for k, _ in seen]
    assert ("guest", "I just passed my thesis defence!") in seen
    assert any(k == "understood" and t.startswith("order: Hugo Spritz") for k, t in seen)
    assert kinds.index("guest") < kinds.index("understood")
    assert arthur.last["arthur"] == robot.said[-1]
