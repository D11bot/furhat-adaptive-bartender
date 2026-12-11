"""Furhat gestures and how often Arthur uses them per mood.

Furhat's built-in gesture library (19 basic gestures, called by name via the
Realtime API, request.gesture.start with intensity and duration):

  BigSmile, Blink, BrowFrown, BrowRaise, CloseEyes, ExpressAnger,
  ExpressDisgust, ExpressFear, ExpressSad, GazeAway, Nod, Oh, OpenEyes,
  Roll, Shake, Smile, Surprise, Thoughtful, Wink

The dialogue script restricts Arthur to 12 of them (the "gesture library"):
BigSmile, Smile, Wink, Nod, Shake, BrowRaise, Surprise, Oh, Thoughtful,
ExpressSad, GazeAway, CloseEyes. ExpressAnger / ExpressDisgust / ExpressFear /
BrowFrown are never used: Arthur never mirrors anger.
"""
import random
from dataclasses import dataclass
from typing import List, Optional, Tuple

from .moods import Mood

FURHAT_BUILTIN = (
    "BigSmile", "Blink", "BrowFrown", "BrowRaise", "CloseEyes", "ExpressAnger",
    "ExpressDisgust", "ExpressFear", "ExpressSad", "GazeAway", "Nod", "Oh",
    "OpenEyes", "Roll", "Shake", "Smile", "Surprise", "Thoughtful", "Wink",
)

ARTHUR_LIBRARY = (
    "BigSmile", "Smile", "Wink", "Nod", "Shake", "BrowRaise", "Surprise", "Oh",
    "Thoughtful", "ExpressSad", "GazeAway", "CloseEyes",
)


@dataclass(frozen=True)
class G:
    """A gesture call: name, intensity (0..1), duration factor (1.0 = default speed)."""
    name: str
    intensity: float = 1.0
    duration: float = 1.0


@dataclass(frozen=True)
class GestureStyle:
    """How expressive Arthur is for a mood.

    backchannel_p: chance per customer turn that Arthur adds a listening gesture
    backchannel:   gestures to pick from while listening
    mirror:        short mirroring right after the mood is detected (None = no mirroring)
    """
    backchannel_p: float
    backchannel: Tuple[G, ...]
    mirror: Optional[Tuple[G, ...]]


# Mood policy from the dialogue script, turned into frequencies and intensities.
STYLE = {
    # lively: often, full intensity, mirrors the smile
    Mood.HAPPY: GestureStyle(0.8, (G("Smile"), G("BigSmile", 0.7), G("Nod", 0.6, 0.8), G("Wink")),
                             (G("BigSmile"),)),
    # friendly: now and then, medium intensity
    Mood.NEUTRAL: GestureStyle(0.5, (G("Smile", 0.6), G("Nod", 0.5), G("Thoughtful", 0.6)), None),
    # curious: brief mirror (Surprise), then BrowRaise / Oh, then Smile
    Mood.SURPRISED: GestureStyle(0.6, (G("BrowRaise", 0.7), G("Oh", 0.6), G("Smile", 0.6)),
                                 (G("Surprise", 0.6, 0.8), G("Smile", 0.6))),
    # calm: rare, subtle, slow; concern instead of mirroring
    Mood.SAD: GestureStyle(0.3, (G("Nod", 0.4, 1.6), G("CloseEyes", 0.4, 1.4), G("GazeAway", 0.4, 1.2)),
                           (G("ExpressSad", 0.35, 1.5),)),
    # steady: almost no expressions, slow nod, never mirrors anger, no smile
    Mood.ANGRY: GestureStyle(0.15, (G("Nod", 0.4, 1.5),), None),
}

# Baseline condition: Smile and Nod only, independent of the face.
BASELINE_STYLE = GestureStyle(0.5, (G("Smile", 0.6), G("Nod", 0.5)), None)

# S0 idle expressions: neutral things a waiting bartender does, strong enough to be seen.
IDLE_GESTURES = (
    G("Blink"), G("Smile", 0.5, 1.5), G("Thoughtful", 0.8, 1.5), G("BrowRaise", 0.6),
    G("GazeAway", 0.8, 1.5), G("Roll", 0.5, 1.5), G("Nod", 0.5), G("Oh", 0.4),
)

# S0: spots Arthur looks at while nobody is there (meters relative to the robot: x sideways, y up, z ahead).
IDLE_LOOKS = (
    ("left", (0.8, 0.0, 1.5)), ("right", (-0.8, 0.0, 1.5)), ("door", (0.5, 0.15, 3.0)),
    ("counter", (0.0, -0.35, 0.8)), ("ceiling", (-0.3, 0.45, 1.5)), ("ahead", (0.0, 0.0, 1.5)),
)


def style_for(mood: Optional[Mood], adaptive: bool) -> GestureStyle:
    if not adaptive:
        return BASELINE_STYLE
    return STYLE[mood or Mood.NEUTRAL]


def pick_idle(rng: random.Random, last: Optional[str] = None) -> G:
    """A different idle expression than last time."""
    options = [g for g in IDLE_GESTURES if g.name != last] or list(IDLE_GESTURES)
    return rng.choice(options)


def pick_look(rng: random.Random, last: Optional[str] = None):
    """A different spot to look at than last time: (name, (x, y, z))."""
    options = [spot for spot in IDLE_LOOKS if spot[0] != last] or list(IDLE_LOOKS)
    return rng.choice(options)


def backchannel(mood: Optional[Mood], adaptive: bool, rng: random.Random) -> Optional[G]:
    s = style_for(mood, adaptive)
    if s.backchannel and rng.random() < s.backchannel_p:
        return rng.choice(s.backchannel)
    return None


def is_allowed(name: str) -> bool:
    """LLM suggestions are only accepted from Arthur's library."""
    return name in ARTHUR_LIBRARY


def parse(spec: str) -> List[str]:
    """'Surprise, then Smile' -> ['Surprise', 'Smile'] (script notation)."""
    out = []
    for part in spec.replace("then", ",").split(","):
        name = part.strip().split(" ")[-1]
        if name:
            out.append(name)
    return out
