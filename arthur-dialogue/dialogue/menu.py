"""Arthur's menu, loaded from data/drinks.json (edit that file, not this one).

The file also holds Julian's house picks per category (beer -> Franziskaner Weissbier, liquor -> Hennessy,
cocktail -> Mojito, vodka -> Moscow Mule, ...), the drinks the script uses for special moments (roles) and the
three drinks per mood for "what do you have?" and the kinds of drinks that fit each mood (mood_categories).
With Gemini, S4 lets the LLM pick from a list this code filters first (see Arthur._s4_lists); recommend()
below is the offline / fallback choice.
"""
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from .moods import Mood

DATA = Path(__file__).resolve().parent.parent / "data" / "drinks.json"


@dataclass(frozen=True)
class Drink:
    name: str
    category: str
    what: str                         # description: what it is and how it tastes
    taste: Tuple[str, ...]
    alcohol: bool
    best_for: Tuple[Mood, ...]
    aliases: Tuple[str, ...] = ()
    non_alc: Optional[str] = None     # name of the alcohol-free alternative

    @property
    def serve_note(self) -> str:
        """Short phrase for spoken lists: the first part of the description, lower case."""
        first = re.split(r"(?<![A-Z])\.(?:\s|$)", self.what, maxsplit=1)[0]   # "Hennessy V.S. cognac" stays whole
        return first[0].lower() + first[1:] if first else ""

    @property
    def warming(self) -> bool:
        return self.category in ("whiskey", "liquor")

    def to_fact(self) -> str:
        """One line for LLM prompts."""
        return f"{self.name} ({self.category}, {'alcoholic' if self.alcohol else 'non-alcoholic'}): {self.what}."


def _load(path: Path = DATA):
    raw = json.loads(path.read_text(encoding="utf-8"))
    menu: Dict[str, Drink] = {}
    for d in raw["drinks"]:
        menu[d["name"]] = Drink(
            name=d["name"], category=d["category"], what=d["description"].rstrip("."),
            taste=tuple(d.get("taste", ())), alcohol=bool(d["alcohol"]),
            best_for=tuple(Mood(m) for m in d.get("moods", ())),
            aliases=tuple(a.lower() for a in d.get("aliases", ())), non_alc=d.get("non_alcoholic"))
    clean = lambda obj: {k: v for k, v in obj.items() if not k.startswith("_")}  # noqa: E731
    house, words, roles, three = (clean(raw.get(k, {})) for k in ("house", "category_words", "roles", "three_by_mood"))
    # every name the file mentions must exist, so a typo fails at start and not in the middle of a study
    names = list(house.values()) + [n for v in roles.values() for n in (v if isinstance(v, list) else [v])] \
        + [n for v in three.values() for n in v] + [d.non_alc for d in menu.values() if d.non_alc]
    missing = sorted({n for n in names if n not in menu})
    if missing:
        raise ValueError(f"{path.name}: unknown drink name(s) {missing}")
    return menu, house, words, roles, three


MENU, HOUSE, CATEGORY_WORDS, ROLES, THREE = _load()


def _load_mood_fit(path: Path = DATA) -> Dict[str, Dict[str, List[str]]]:
    """mood -> {"prefer": [categories, best first], "avoid": [categories]} for the LLM recommendation (S4)."""
    raw = json.loads(path.read_text(encoding="utf-8")).get("mood_categories", {})
    fit = {m: {"prefer": list(v.get("prefer", [])), "avoid": list(v.get("avoid", []))}
           for m, v in raw.items() if not m.startswith("_")}
    known = {d.category for d in MENU.values()}
    unknown = sorted({c for v in fit.values() for c in v["prefer"] + v["avoid"] if c not in known})
    if unknown:
        raise ValueError(f"{path.name}: unknown categories in mood_categories {unknown}")
    return fit


MOOD_FIT = _load_mood_fit()


def mood_fit(mood: Optional[Mood]) -> Dict[str, List[str]]:
    return MOOD_FIT.get((mood or Mood.NEUTRAL).value, {"prefer": [], "avoid": []})

# Missing drinks have suggested alternatives, not equivalent recipes. The dialogue must
# disclose the difference and ask before serving. Categories use their house picks.
CLOSEST = {
    "wine": "Hugo Spritz", "red wine": "Hugo Spritz", "white wine": "Hugo Spritz", "rose": "Hugo Spritz",
    "champagne": "Aperol Spritz", "prosecco": "Aperol Spritz", "sekt": "Aperol Spritz", "cider": "Radler",
    "gin": "Negroni", "gin and tonic": "Vodka Soda", "gin tonic": "Vodka Soda", "tequila": "Jaegermeister",
    "margarita": "Mojito", "caipirinha": "Mojito", "daiquiri": "Mojito", "pina colada": "Sex on the Beach",
    "long island": "Cuba Libre", "old fashioned": "Maker's Mark", "martini": "Negroni", "espresso martini": "Vodka Bull",
    "red bull": "Cola", "energy drink": "Cola", "coffee": "Cola", "espresso": "Cola", "latte": "Cola",
    "cappuccino": "Cola", "tea": "Water", "hot chocolate": "Virgin Hugo", "milkshake": "Virgin Sex on the Beach",
    "juice": "Virgin Sex on the Beach", "orange juice": "Fanta", "lemonade": "Sprite", "ice tea": "Sprite",
}


def _word_in(phrase: str, text: str) -> bool:
    return re.search(rf"(?<![a-z']){re.escape(phrase)}(?![a-z])", text) is not None


def find(text: str) -> Optional[Drink]:
    """Menu drink mentioned in the text (whole words; longest alias wins, so 'virgin mojito' beats 'mojito')."""
    t = (text or "").lower()
    best, best_len = None, 0
    for d in MENU.values():
        for a in (d.name.lower(),) + d.aliases:
            if len(a) > best_len and _word_in(a, t):
                best, best_len = d, len(a)
    return best


def category(text: str) -> Optional[str]:
    """'I'd like a beer' -> 'beer' (a category, not one drink). Longest phrase wins."""
    t = (text or "").lower()
    best, best_len = None, 0
    for cat, words in CATEGORY_WORDS.items():
        for w in words:
            if len(w) > best_len and _word_in(w, t):
                best, best_len = cat, len(w)
    return best


def house_pick(cat: str) -> Optional[Drink]:
    name = HOUSE.get(cat)
    return MENU.get(name) if name else None


def role(name: str) -> Drink:
    v = ROLES[name]
    return MENU[v[0] if isinstance(v, list) else v]


def role_list(name: str) -> List[Drink]:
    v = ROLES[name]
    return [MENU[n] for n in (v if isinstance(v, list) else [v])]


def closest_unknown(text: str) -> Optional[Tuple[str, Drink]]:
    t = (text or "").lower()
    hits = [(w, n) for w, n in CLOSEST.items() if _word_in(w, t)]
    if not hits:
        return None
    w, n = max(hits, key=lambda x: len(x[0]))
    return w, MENU[n]


def non_alcoholic(d: Drink) -> Drink:
    """The alcohol-free counterpart named in drinks.json (fallback: the calm role drink)."""
    if not d.alcohol:
        return d
    alt = MENU.get(d.non_alc or "")
    return alt if alt is not None and not alt.alcohol else role("calm")


def matches_category(d: Drink, category: str) -> bool:
    if d.category == category:
        return True
    if category in ("vodka", "rum"):
        return d.alcohol and _word_in(category, d.what.lower())
    if category == "shot":
        return d.alcohol and _word_in("shot", d.what.lower())
    return False


def matches(d: Optional[Drink], prefs: Dict[str, object], alcohol_ok: bool = True,
            check_category: bool = True) -> bool:
    """Mandatory requirements, shared by selection, offers and final confirmation."""
    if d is None or (d.alcohol and (not alcohol_ok or prefs.get("alcohol") is False)):
        return False
    if set(prefs.get("avoid") or ()) & set(d.taste):
        return False
    # This menu has no hot drinks; warming spirits are not a temperature match.
    if prefs.get("temperature") == "hot":
        return False
    category = prefs.get("category")
    return not check_category or not category or matches_category(d, category)


def recommend(mood: Optional[Mood], prefs: Dict[str, object], exclude: Iterable[str] = (),
              alcohol_ok: bool = True, adaptive: bool = True) -> Optional[Drink]:
    """Mood + profile (adaptive) or profile only (baseline).
    Filter explicit requirements first; rank eligible drinks using the existing preferences."""
    exclude = set(exclude)
    want_alcohol = prefs.get("alcohol")
    tastes = list(prefs.get("taste", ()) or ())
    best, best_score = None, -1e9
    for d in MENU.values():
        if d.name in exclude:
            continue
        if not matches(d, prefs, alcohol_ok):
            continue
        score = 0.0
        for t in tastes:
            score += 2.0 if t in d.taste else 0.0
        if prefs.get("category") and d.category == prefs["category"]:
            score += 2.5
        temp = prefs.get("temperature")
        if temp == "cold":
            score += 0.5 if not d.warming else -1.0
        if want_alcohol is True:
            score += 1.0 if d.alcohol else -1.0
        if adaptive and mood is not None:
            score += 1.5 if mood in d.best_for else 0.0
        else:
            score += 0.5 if Mood.NEUTRAL in d.best_for else 0.0
        if d.category in ("softdrink",) and not tastes:
            score -= 0.5              # plain soft drinks only when they really fit
        if d.name in HOUSE.values():
            score += 0.3              # Julian's house picks win ties
        if score > best_score:
            best, best_score = d, score
    return best


def three_for(mood: Optional[Mood], alcohol_ok: bool = True, prefs: Optional[Dict[str, object]] = None) -> List[Drink]:
    names = THREE.get((mood or Mood.NEUTRAL).value, THREE["neutral"])
    out = [MENU[n] if alcohol_ok else non_alcoholic(MENU[n]) for n in names]
    seen, uniq = set(), []
    for d in out:
        if d.name not in seen and matches(d, prefs or {}, alcohol_ok):
            seen.add(d.name)
            uniq.append(d)
    return uniq
