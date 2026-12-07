"""Perception labels from the expression module and Arthur's mood policy.

The expression module returns one of three kinds of output (Dan, slide 4):
  * a confident label: happy / sad / neutral / angry / surprise
  * "unclear": face seen, margin below threshold
  * "no_face": no (or several) faces
Only a confident label changes how Arthur talks.
"""
from dataclasses import dataclass
from enum import Enum
from typing import Optional


class Mood(str, Enum):
    HAPPY = "happy"
    NEUTRAL = "neutral"
    SURPRISED = "surprise"
    SAD = "sad"
    ANGRY = "angry"


# What the module can send. "no face" is accepted as a spelling of "no_face".
CONFIDENT = {m.value for m in Mood}
UNCLEAR = "unclear"
NO_FACE = "no_face"


def normalise_label(raw: Optional[str]) -> str:
    if raw is None:
        return NO_FACE
    s = str(raw).strip().lower().replace(" ", "_").replace("-", "_")
    if s in ("surprised",):
        s = "surprise"
    if s in ("noface", "none", ""):
        s = NO_FACE
    if s in CONFIDENT or s in (UNCLEAR, NO_FACE):
        return s
    return UNCLEAR  # unknown classes (fear, disgust, ...) count as "don't know"


@dataclass(frozen=True)
class Reading:
    """One perception update."""
    label: str                      # normalised label
    margin: Optional[float] = None  # top1 - top2 score, if the module provides it

    @property
    def has_face(self) -> bool:
        return self.label != NO_FACE

    @property
    def confident(self) -> bool:
        return self.label in CONFIDENT

    @property
    def mood(self) -> Optional[Mood]:
        return Mood(self.label) if self.confident else None


@dataclass(frozen=True)
class MoodPolicy:
    """One row of the mood policy table in the dialogue script."""
    humour_styles: tuple          # which joke styles are allowed
    teasing: str                  # "yes" | "after_smile" | "no"
    upsell: str                   # "yes" | "on_positive_signal" | "no"
    speech_rate: float            # relative, used for SSML / voice config where supported
    greeting_gestures: tuple
    listen_gesture: Optional[str]


PUNS, SELF_IRONY, TEASING, ABSURD = "puns", "self_irony", "teasing", "absurd"

POLICY = {
    Mood.HAPPY: MoodPolicy((PUNS, SELF_IRONY, TEASING, ABSURD), "yes", "yes", 1.10,
                           ("BigSmile",), "Smile"),
    Mood.NEUTRAL: MoodPolicy((PUNS, SELF_IRONY, ABSURD), "after_smile", "on_positive_signal", 1.00,
                             ("Smile", "Nod"), "Thoughtful"),
    Mood.SURPRISED: MoodPolicy((PUNS, SELF_IRONY, ABSURD), "no", "on_positive_signal", 1.00,
                               ("Surprise", "Smile"), "BrowRaise"),
    Mood.SAD: MoodPolicy((), "no", "no", 0.85,
                         ("ExpressSad", "Nod"), "Nod"),
    Mood.ANGRY: MoodPolicy((), "no", "no", 1.00,
                           ("Nod",), None),
}


def policy_for(mood: Optional[Mood], adaptive: bool = True) -> MoodPolicy:
    """Golden rule 5: unsure means neutral. Baseline always uses neutral."""
    if not adaptive or mood is None:
        return POLICY[Mood.NEUTRAL]
    return POLICY[mood]
