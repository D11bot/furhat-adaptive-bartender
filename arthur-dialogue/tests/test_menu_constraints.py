"""Mandatory menu constraints, explicit substitutes and preference memory."""
import pytest

from dialogue import menu
from dialogue.moods import Mood
from dialogue.nlu import RuleNLU
from tests.helpers import make
from tests.test_llm_states import RecordingLLM, u


def arthur_at(state='S3', answers=(), mood='neutral', prefs=None):
    a, robot, log, clock = make([(0, mood)], answers=answers, llm_enabled=False)
    a.state = state
    a.visit.mood = Mood(mood)
    a.visit.label_at_start = mood
    a.visit.face_seen = True
    a.visit.prefs = dict(prefs or {})
    return a, robot, log


@pytest.mark.parametrize('avoid,candidate', [('sweet', 'Virgin Mojito'), ('bitter', 'Negroni'), ('strong', "Maker's Mark")])
def test_exclusions_cannot_be_outweighed_by_taste_scores(avoid, candidate):
    chosen = menu.recommend(Mood.NEUTRAL,
                            {'taste': list(menu.MENU[candidate].taste), 'avoid': [avoid]},
                            exclude=[n for n in menu.MENU if n not in (candidate, 'Water')])
    assert chosen is not None and chosen.name == 'Water'


def test_no_matching_mocktail_returns_none():
    assert menu.recommend(Mood.NEUTRAL, {'category': 'mocktail', 'alcohol': False, 'avoid': ['sweet']}) is None


def test_hot_request_does_not_select_a_spirit():
    assert menu.recommend(Mood.NEUTRAL, {'temperature': 'hot'}) is None


@pytest.mark.parametrize('text', ['A mocktail, not sweet.', 'A Mojito, but not sweet.'])
def test_incompatible_order_is_an_offer_not_an_automatic_service(text):
    a, robot, log = arthur_at()
    a._handle_order(RuleNLU().understand(text, 'S3'))
    assert a.state == 'S4' and a.visit.order is None
    assert a.visit.pending is not None
    assert 'sweet' not in menu.MENU[a.visit.pending].taste
    assert any('instead' in line.lower() or 'different' in line.lower() for line in robot.said)


def test_cross_category_offer_keeps_requirement_until_explicit_acceptance():
    a, robot, log = arthur_at(answers=['Yes.'])
    a._handle_order(RuleNLU().understand('A mocktail, not sweet.', 'S3'))
    offered = a.visit.pending
    assert a.visit.prefs['category'] == 'mocktail'
    assert a.visit.order is None
    a.s4_recommend()
    assert a.state == 'S5' and a.visit.order == offered
    assert a.visit.prefs.get('category') != 'mocktail'


def test_rejecting_an_alternative_does_not_serve_it_or_drop_exclusions():
    a, robot, log = arthur_at(answers=['No.'])
    a._handle_order(RuleNLU().understand('A mocktail, not sweet.', 'S3'))
    a.s4_recommend()
    assert a.visit.order is None
    assert a.visit.prefs['category'] == 'mocktail'
    assert a.visit.prefs['avoid'] == ['sweet']
    if a.visit.pending:
        assert 'sweet' not in menu.MENU[a.visit.pending].taste


@pytest.mark.parametrize('text', ['An orange juice, please.', 'A coffee, please.', 'A hot chocolate, please.'])
def test_unavailable_orders_are_disclosed_before_substitution(text):
    a, robot, log = arthur_at()
    a._handle_order(RuleNLU().understand(text, 'S3'))
    assert a.visit.order is None
    said = ' '.join(robot.said).lower()
    assert "don't have" in said or "don't serve" in said
    assert 'close cousin' not in said
    assert '?' in said


def test_hot_preference_changes_only_after_accepting_a_cold_alternative():
    a, robot, log = arthur_at(answers=['Yes.'])
    a._handle_order(RuleNLU().understand('A hot chocolate, please.', 'S3'))
    assert a.visit.prefs['temperature'] == 'hot'
    assert a.visit.order is None and a.visit.pending
    a.s4_recommend()
    assert a.state == 'S5'
    assert a.visit.prefs['temperature'] == 'cold'


@pytest.mark.parametrize('reply', ['Yes, but not sweet.', 'Yes, but no alcohol.', "Yes, but I'm driving."])
def test_s4_new_constraints_require_a_new_confirmation(reply):
    a, robot, log = arthur_at('S4', answers=[reply])
    a.visit.pending = 'Hugo Spritz'
    a.s4_recommend()
    assert a.state == 'S4' and a.visit.order is None
    assert a.visit.pending is not None
    proposed = menu.MENU[a.visit.pending]
    if 'sweet' in reply:
        assert 'sweet' not in proposed.taste
    else:
        assert not proposed.alcohol
    assert not log.kinds('recommendation') or not any(e['value'] == 'accepted' for e in log.kinds('recommendation'))


def test_s6_new_exclusion_is_not_ignored_when_accepting_a_round():
    a, robot, log = arthur_at('S6', answers=['Yes, but not sweet.'], mood='happy', prefs={'taste': ['sweet', 'fruity']})
    a.visit.drinks = ['Mojito']
    a.s6_checkback()
    assert a.visit.order is None and a.state == 'S4'
    assert a.visit.pending and 'sweet' not in menu.MENU[a.visit.pending].taste


def test_service_rechecks_constraints_before_speaking_or_recording_a_drink():
    a, robot, log = arthur_at('S5', prefs={'avoid': ['sweet']})
    a.visit.order = 'Virgin Mojito'
    a.s5_serve()
    assert not [e for e in log.kinds('drink') if str(e['value']).startswith('served:')]
    assert 'Virgin Mojito' not in a.visit.drinks
    assert a.state in ('S3', 'S4')


def test_menu_options_respect_exclusions():
    a, robot, log = arthur_at(prefs={'avoid': ['sweet'], 'alcohol': False})
    names = a._names_in(a._three_options())
    assert names
    assert all(not menu.MENU[n].alcohol and 'sweet' not in menu.MENU[n].taste for n in names)


def test_fixed_upsell_cannot_bypass_an_exclusion():
    a, robot, log = arthur_at(prefs={'avoid': ['sweet']})
    chosen = a._upsell_drink(menu.MENU['Hugo Spritz'])
    assert chosen is not None and 'sweet' not in chosen.taste


def test_exhausted_candidates_do_not_crash_or_fall_back_to_an_invalid_drink():
    a, robot, log = arthur_at('S4', prefs={'avoid': ['sweet']})
    a.visit.declined = list(menu.MENU)
    a.s4_recommend()
    assert a.state == 'S3' and a.visit.pending is None and a.visit.order is None
    assert robot.said


def test_answer_to_how_are_you_saves_preferences_and_memory():
    a, robot, log = arthur_at('S1', answers=['Stressed. Nothing sweet; I have an exam tomorrow.'], mood='sad')
    a.cfg.llm_enabled = True
    a.visit.mood = None                                   # S1: the mood is fixed only after the answer
    a.phraser = RecordingLLM(understand=[
        u('preference', speech_sentiment='negative', preferences={'avoid': ['sweet']}, remember=['has an exam tomorrow'])])
    a.s1_greeting()
    assert a.visit.prefs.get('avoid') == ['sweet']
    assert 'has an exam tomorrow' in a.visit.memory and a.visit.mood == Mood.SAD


def test_llm_cannot_erase_explicit_exclusions_or_no_alcohol():
    a, robot, log = arthur_at()
    a.cfg.llm_enabled = True
    a.phraser = RecordingLLM(understand=[u('preference', preferences={'taste': ['sweet'], 'alcohol': True})])
    result = a.understand('Something fruity, but not sweet and without alcohol.', 'S2', '?')
    assert result.preferences.get('alcohol') is False
    assert 'sweet' in result.preferences.get('avoid', [])
    assert 'sweet' not in result.preferences.get('taste', [])


@pytest.mark.parametrize('reply', ['No thanks.', 'Hmm.', 'No thanks, nothing sweet.'])
def test_llm_cannot_turn_refusal_or_hesitation_into_acceptance(reply):
    a, robot, log = arthur_at('S4')
    a.cfg.llm_enabled = True
    a.phraser = RecordingLLM(understand=[u('accept')])
    result = a.understand(reply, 'S4', 'Want one?')
    assert result.intent != 'accept'


@pytest.mark.parametrize('state,mood', [('S4', 'neutral'), ('S6', 'happy'), ('S6', 'neutral'), ('S6', 'sad')])
def test_missing_drink_requested_during_recommendation_or_checkback_is_disclosed(state, mood):
    a, robot, log = arthur_at(state, answers=['An orange juice, please.'], mood=mood)
    a.visit.pending = 'Vodka Soda' if state == 'S4' else None
    a.visit.drinks = ['Mojito'] if state == 'S6' else []
    a.s4_recommend() if state == 'S4' else a.s6_checkback()
    assert a.state == 'S4' and a.visit.order is None
    assert any("don't have orange juice" in text.lower() for text in robot.said)


@pytest.mark.parametrize('category', ['whiskey', 'vodka'])
def test_menu_options_search_beyond_the_mood_trio(category):
    a, robot, log = arthur_at(prefs={'category': category, 'avoid': ['sweet']})
    names = a._names_in(a._three_options())
    assert names
    assert all('sweet' not in menu.MENU[n].taste for n in names)
    if category == 'whiskey':
        assert names <= {'Glenmorangie Original', 'Lagavulin 16', 'Johnnie Walker Black Label', 'Jameson'}
    else:
        assert names <= {'Vodka Soda', 'Absolut Vodka'}


def test_accepting_free_water_after_whiskey_does_not_offer_whiskey_again():
    a, robot, log = arthur_at('S6', answers=['Yes.'], mood='sad', prefs={'category': 'whiskey'})
    a.visit.drinks = ['Glenmorangie Original']
    a.s6_checkback()
    assert a.state == 'S7'
    assert any(e['value'] == 'served:water (free)' for e in log.kinds('drink'))
    assert a.visit.prefs['category'] == 'softdrink'


@pytest.mark.parametrize('name', ['Aperol Spritz', 'Negroni', 'Moscow Mule', 'Vodka Lemon'])
def test_sweet_or_bittersweet_recipes_are_excluded(name):
    assert menu.recommend(Mood.NEUTRAL, {'avoid': ['sweet']},
                          exclude=[n for n in menu.MENU if n != name]) is None
