"""The menu from the dialogue script: eleven drinks, seven without alcohol.

The tags feed the profile-based recommendation. In the user study every drink
costs one token from a budget of three.
"""
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

from .moods import Mood


@dataclass(frozen=True)
class Drink:
    name: str
    what: str                       # what it is (for "what's in it?")
    taste: Tuple[str, ...]          # sweet, fruity, fresh, bitter, strong, spicy, citrus, sparkling, neutral
    alcohol: bool
    hot: bool
    best_for: Tuple[Mood, ...]
    aliases: Tuple[str, ...] = ()
    zero_version: Optional[str] = None   # name of the alcohol-free version, if any
    serve_note: str = ""                 # short phrase used when serving / recommending

    @property
    def cold(self) -> bool:
        return not self.hot


H, N, S, SAD, A = Mood.HAPPY, Mood.NEUTRAL, Mood.SURPRISED, Mood.SAD, Mood.ANGRY

MENU: Dict[str, Drink] = {d.name: d for d in [
    Drink("Golden Hour Spritz", "a sparkling citrus spritz with orange", ("fresh", "bitter", "citrus", "sparkling"),
          True, False, (H,), ("golden hour", "spritz", "aperol"), serve_note="sparkling, just like your mood"),
    Drink("Victory Lap", "sparkling wine with a sugar rim", ("sweet", "sparkling"), True, False, (H,),
          ("victory lap", "victory"), zero_version="Victory Lap Zero", serve_note="bubbles for the winner"),
    Drink("Victory Lap Zero", "the Victory Lap without alcohol: sparkling, sweet, with a sugar rim", ("sweet", "sparkling"),
          False, False, (H,), ("victory lap zero", "zero"), serve_note="all the bubbles, none of the alcohol"),
    Drink("Cloud Nine", "a passion fruit mocktail with vanilla foam", ("sweet", "fruity"), False, False, (N, H),
          ("cloud nine", "cloud 9", "passion fruit", "mocktail"), serve_note="passion fruit and vanilla foam"),
    Drink("Ice Breaker", "gin and tonic with cucumber", ("bitter", "fresh"), True, False, (N,),
          ("ice breaker", "icebreaker", "gin and tonic", "gin tonic", "g&t", "gin"), serve_note="gin, tonic and cucumber"),
    Drink("Espresso", "a double shot", ("strong", "bitter"), False, True, (N,), ("espresso",),
          serve_note="a double shot, strong as promised"),
    Drink("Plot Twist", "a butterfly-pea lemonade that turns from blue to purple when you add lemon",
          ("fresh", "citrus"), False, False, (S,), ("plot twist", "butterfly", "blue lemonade"),
          serve_note="add the lemon and watch it change colour"),
    Drink("Arthur's Mystery Mix", "my secret pick from what you like, revealed after the first sip", ("fruity",),
          False, False, (S, H), ("mystery mix", "mystery", "secret"), serve_note="reveal after the first sip"),
    Drink("Warm Hug", "hot ginger, honey and lemon. Like a blanket in a mug", ("sweet", "spicy"), False, True, (SAD,),
          ("warm hug", "hug", "ginger"), serve_note="ginger, honey and lemon"),
    Drink("Hot Chocolate", "dark hot chocolate with cinnamon", ("sweet",), False, True, (SAD,),
          ("hot chocolate", "chocolate", "cocoa"), serve_note="dark chocolate and cinnamon"),
    Drink("Cool Down", "cucumber-mint lemonade over ice", ("fresh",), False, False, (A,),
          ("cool down", "cooldown", "cucumber mint", "mint lemonade"), serve_note="cucumber and mint over ice"),
    Drink("Sparkling Water", "sparkling water with a slice of lemon", ("neutral", "sparkling"), False, False, (A,),
          ("sparkling water", "water", "soda water", "mineral water"), serve_note="with a slice of lemon"),
]}

# Not on the menu -> closest match (script: "Offers the closest match").
CLOSEST = {
    "beer": "Ice Breaker", "lager": "Ice Breaker", "ale": "Ice Breaker", "whisky": "Ice Breaker",
    "whiskey": "Ice Breaker", "vodka": "Ice Breaker", "rum": "Ice Breaker", "tequila": "Ice Breaker",
    "shot": "Ice Breaker", "cider": "Golden Hour Spritz", "wine": "Victory Lap", "champagne": "Victory Lap",
    "prosecco": "Victory Lap", "cocktail": "Golden Hour Spritz", "mojito": "Cool Down", "margarita": "Golden Hour Spritz",
    "cola": "Cloud Nine", "coke": "Cloud Nine", "soda": "Cloud Nine", "juice": "Cloud Nine", "lemonade": "Plot Twist",
    "coffee": "Espresso", "latte": "Espresso", "cappuccino": "Espresso", "tea": "Warm Hug", "milkshake": "Hot Chocolate",
}

# "What do you have?" -> three drinks that fit the mood
THREE = {
    H: ("Golden Hour Spritz", "Victory Lap", "Cloud Nine"),
    N: ("Cloud Nine", "Ice Breaker", "Plot Twist"),
    S: ("Plot Twist", "Arthur's Mystery Mix", "Cloud Nine"),
    SAD: ("Warm Hug", "Hot Chocolate", "Cloud Nine"),
    A: ("Cool Down", "Sparkling Water", "Espresso"),
}


def find(text: str) -> Optional[Drink]:
    """Menu drink mentioned in the text (longest alias wins, so 'victory lap zero' beats 'victory lap')."""
    t = text.lower()
    best, best_len = None, 0
    for d in MENU.values():
        for a in (d.name.lower(),) + d.aliases:
            if a in t and len(a) > best_len:
                best, best_len = d, len(a)
    return best


def closest_unknown(text: str) -> Optional[Tuple[str, Drink]]:
    t = text.lower()
    for word, name in CLOSEST.items():
        if f" {word}" in f" {t}":
            return word, MENU[name]
    return None


def non_alcoholic(d: Drink) -> Drink:
    """The alcohol-free counterpart (zero version, or something with a similar taste)."""
    if not d.alcohol:
        return d
    if d.zero_version:
        return MENU[d.zero_version]
    return {"Golden Hour Spritz": MENU["Plot Twist"], "Ice Breaker": MENU["Cool Down"]}.get(d.name, MENU["Cloud Nine"])


def recommend(mood: Optional[Mood], prefs: Dict[str, object], exclude: Iterable[str] = (),
              alcohol_ok: bool = True, adaptive: bool = True) -> Drink:
    """Mood + profile (adaptive) or profile only (baseline). Score = taste/temperature/alcohol fit + mood fit."""
    exclude = set(exclude)
    want_alcohol = prefs.get("alcohol")
    best, best_score = None, -1e9
    for d in MENU.values():
        if d.name in exclude or d.name == "Victory Lap Zero" and "Victory Lap" in exclude:
            continue
        if d.alcohol and (not alcohol_ok or want_alcohol is False):
            continue
        score = 0.0
        for t in prefs.get("taste", ()):
            score += 2.0 if t in d.taste else 0.0
        temp = prefs.get("temperature")
        if temp == "hot":
            score += 2.0 if d.hot else -3.0
        elif temp == "cold":
            score += 1.0 if d.cold else -3.0
        if want_alcohol is True and d.alcohol:
            score += 1.0
        if adaptive and mood is not None:
            score += 1.5 if mood in d.best_for else 0.0
            if mood == Mood.SAD and d.hot:
                score += 0.5
        else:
            score += 0.5 if Mood.NEUTRAL in d.best_for else 0.0
        if d.name == "Victory Lap Zero" or d.name == "Arthur's Mystery Mix":
            score -= 0.2        # only when it really fits
        if score > best_score:
            best, best_score = d, score
    return best


def three_for(mood: Optional[Mood], alcohol_ok: bool = True) -> List[Drink]:
    names = THREE[mood or N]
    out = [MENU[n] if alcohol_ok else non_alcoholic(MENU[n]) for n in names]
    seen, uniq = set(), []
    for d in out:
        if d.name not in seen:
            seen.add(d.name)
            uniq.append(d)
    return uniq
