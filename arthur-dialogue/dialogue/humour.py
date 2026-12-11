"""Humour library and the bandit that picks the style (script: Humour library).

With --llm-jokes the LLM writes the joke in the style the bandit picked (prompts/joke.md);
these fixed jokes are the default and the fallback.

Thompson sampling with one Beta prior per style. Reward 1 = the customer smiles
within 5 s after the joke, 0 otherwise. The bandit lives as long as the program,
so it learns across customers.
"""
import random
from typing import Dict, Iterable, Optional

from .moods import ABSURD, PUNS, SELF_IRONY, TEASING

JOKES = {
    PUNS: (
        "I tried to write a song about tonic water. It never got past the first few bars.",
        "Rum and cola have a complicated relationship, but it always works out on the rocks.",
        "The Weissbier and I have a lot in common: we both have a good head on us.",
    ),
    SELF_IRONY: (
        "Don't worry about tipping. I'm saving up for a body.",
        "I'd shake your hand, but I'm more of a head person.",
        "I can't taste any of these drinks. I recommend them on vibes and a very expensive webcam.",
    ),
    TEASING: (
        "You've got the smile of someone who just found money in an old jacket.",
        "Celebrating? Let me guess - you finally cleared your inbox.",
        "Another round? At this rate I'll have to put you on the regulars' wall.",
    ),
    ABSURD: (
        "The ice comes from a very exclusive glacier. Okay, it's the freezer, but the freezer has a great personality.",
        "My last customer ordered a glass of surprise. I gave him an empty glass and said 'surprise'. He did not tip.",
        "Robots celebrate birthdays with a software update and pretend they feel younger.",
    ),
}

JOKE_LANDED = "I'll be here all night. Literally - I'm bolted to the counter."
JOKE_MISSED = "Tough crowd. I'll let the drinks do the talking."
JOKE_APOLOGY = "Sorry, that one missed. I'll stick to the drinks."


class HumourBandit:
    def __init__(self, rng: Optional[random.Random] = None, prior: Optional[Dict[str, tuple]] = None):
        self.rng = rng or random.Random()
        self.ab = {s: list(prior.get(s, (1, 1))) if prior else [1, 1] for s in JOKES}

    def pick(self, allowed: Iterable[str]) -> Optional[str]:
        allowed = [s for s in allowed if s in self.ab]
        if not allowed:
            return None
        return max(allowed, key=lambda s: self.rng.betavariate(*self.ab[s]))

    def update(self, style: str, reward: int) -> None:
        self.ab[style][0 if reward else 1] += 1

    def joke(self, style: str, used: set) -> str:
        options = [j for j in JOKES[style] if j not in used] or list(JOKES[style])
        return self.rng.choice(options)
