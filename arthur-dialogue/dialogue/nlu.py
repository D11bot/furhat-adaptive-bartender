"""Understanding the customer's turn.

RuleNLU works offline (simulation, tests, and the fallback when Gemini fails).
GeminiPhraser.understand() returns the same fields as JSON (script: LLM interface).
The state machine decides what to do with the result; this file only classifies.
"""
import re
from dataclasses import dataclass, field
from typing import Dict, Optional

from . import menu

INTENTS = ("order", "order_unknown", "ask_menu", "whats_in", "accept", "decline", "preference", "unsure",
           "small_talk", "off_topic", "sensitive", "about_arthur", "unclear", "goodbye", "correct_mood",
           "rude", "safety")


@dataclass
class NLU:
    text: str
    intent: str = "small_talk"
    drink: Optional[str] = None             # menu drink name
    unknown_drink: Optional[str] = None     # e.g. "beer" (not on the menu)
    preferences: Dict[str, object] = field(default_factory=dict)  # taste: [...], alcohol: bool, temperature
    occasion: str = "none"                  # celebration | bad_day | after_work | none
    sentiment: str = "neutral"              # positive | neutral | negative
    short: bool = False                     # very short / "fine"-type answer: the face decides
    driving: bool = False
    stated_mood: Optional[str] = None       # for correct_mood: the mood the customer says they have
    answer: Optional[str] = None            # one-sentence answer to an off-topic question (LLM only)
    source: str = "rules"


def _has(pattern: str, t: str) -> bool:
    return re.search(pattern, t) is not None


SAFETY = r"suicid|kill myself|end it all|end my life|self[- ]?harm|hurt(ing)? myself|want to die|" \
         r"don'?t want to (live|be alive|be here anymore)|no reason to live"
RUDE = r"\b(idiot|stupid|dumb|useless|shut up|screw you|hate you|moron|piece of (junk|crap|shit)|f+u+c+k|fuck|bitch|" \
       r"bastard|asshole)\b"
GOODBYE = r"\b(bye|goodbye|good night|see you|see ya|gotta go|got to go|have to go|i'?m leaving|i'?m off|cheers,? bye)\b"
CORRECT = r"\bi'?m not (sad|angry|upset|mad|grumpy|happy|surprised|down)\b|\bi am not (sad|angry|upset|mad|happy)\b"
DRIVING = r"\b(driv(e|ing)|my car|designated driver)\b"
WHATS_IN = r"what'?s in (it|that|the|a)|ingredients|what is (it|that|in)\b|what'?s that\b"
ASK_MENU = r"what (do|have|else do) you (have|got|serve)|\bmenu\b|\boptions\b|what('?s| is) there|" \
           r"what can i (get|have|order)|what drinks"
UNSURE = r"don'?t know|not sure|no idea|surprise me|you (choose|pick|decide)|recommend|whatever you|dunno|" \
         r"up to you|anything('s| is)? fine|you tell me|something good"
ACCEPT = r"^(yes|yeah|yep|yup|sure|ok(ay)?|please|go on|sounds (good|great)|why not|absolutely|definitely|" \
         r"of course|let'?s do it|i'?ll (take|have) (it|that|one)|perfect|great|fine|alright|deal|go for it|lovely)\b"
DECLINE = r"^(no|nope|nah|not really|no thanks|no thank you|i'?m good|maybe not|something else|not for me|" \
          r"i'?d rather not|pass)\b"
SENSITIVE = r"\b(politic\w*|election|president|prime minister|religio\w*|god|church|war|vote|abortion|immigra\w*)\b"
ABOUT_ARTHUR = r"are you (real|a robot|human|alive|an? ai|conscious|sentient)|who (made|built) you|" \
               r"can you (see|taste|drink)|what are you\b|do you have (a body|feelings)"
BAR_WORDS = r"drink|menu|order|glass|bar|alcohol|cocktail|mocktail|recommend|sweet|sour|cold|hot|warm|water|" \
            r"price|cost|token|another|round|ice|lemon"

POSITIVE = {"great", "good", "amazing", "awesome", "fantastic", "wonderful", "excellent", "brilliant", "perfect",
            "love", "happy", "glad", "passed", "promotion", "promoted", "won", "win", "winning", "celebrate",
            "celebrating", "birthday", "offer", "engaged", "yay", "nice", "best", "excited", "lovely", "graduated",
            "finished", "free", "holiday", "vacation", "congrats", "cool", "fun", "awesome!"}
NEGATIVE = {"bad", "badly", "sick", "ill", "fired", "cancelled", "canceled", "terrible", "awful", "horrible", "sad",
            "tired", "exhausted", "failed", "fail", "failing", "annoying", "annoyed", "worst", "lost", "broke",
            "stressed", "stress", "stressful", "angry", "rough", "hate", "died", "dead", "sucks", "lonely", "upset",
            "miserable", "frustrated", "frustrating", "delayed", "hard", "difficult", "crying", "dumped", "argh",
            "ugh", "worse", "pain", "hurt", "breakup", "broken"}
SHORT_NEUTRAL = r"^(i'?m |it'?s |it was |pretty |quite )?(fine|ok(ay)?|alright|not bad|so-so|meh|normal|nothing special|" \
                r"same as always|could be worse)[.!]*( really| thanks| thank you)?[.!]*$"
CELEBRATION = r"passed|promot|won\b|win\b|birthday|celebrat|job offer|offer|engaged|graduat|new job|anniversary|raffle"
AFTER_WORK = r"\bwork\b|office|shift|long day|after work|meeting"
MOOD_WORDS = {"tired": "neutral", "fine": "neutral", "ok": "neutral", "okay": "neutral", "happy": "happy",
              "good": "happy", "great": "happy", "sad": "sad", "angry": "angry", "surprised": "surprise"}


def sentiment(t: str):
    words = re.findall(r"[a-z']+!?", t)
    score = 0
    for i, w in enumerate(words):
        w = w.rstrip("!")
        neg = i > 0 and (words[i - 1] in ("not", "never", "no") or words[i - 1].endswith("n't"))
        if w in POSITIVE:
            score += -1 if neg else 1
        elif w in NEGATIVE:
            score += 0 if neg else -1
    short = _has(SHORT_NEUTRAL, t.strip()) or len(words) <= 2 and score == 0
    if short and score <= 0 and not any(w.rstrip("!") in NEGATIVE for w in words):
        return "neutral", True
    if score > 0:
        return "positive", False
    if score < 0:
        return "negative", False
    return "neutral", len(words) <= 3


def preferences(t: str) -> Dict[str, object]:
    p: Dict[str, object] = {}
    taste = [k for k, pat in (("sweet", r"\bsweet"), ("fruity", r"fruit"), ("fresh", r"fresh|refreshing"),
                              ("bitter", r"bitter"), ("citrus", r"citrus|lemon|orange"), ("strong", r"\bstrong"),
                              ("spicy", r"spic|ginger"), ("sparkling", r"sparkl|bubbl|fizz"),
                              ("sour", r"\bsour")) if _has(pat, t)]
    if taste:
        p["taste"] = taste
    if _has(r"no alcohol|non[- ]?alcoholic|alcohol[- ]free|without alcohol|virgin|\bsober\b|zero|mocktail", t):
        p["alcohol"] = False
    elif _has(r"\b(alcohol|boozy|something strong|with a kick)\b", t):
        p["alcohol"] = True
    if _has(r"\b(warm|hot|heat)\b", t) and not _has(r"\bhot chocolate\b", t):
        p["temperature"] = "hot"
    elif _has(r"\b(cold|iced|chilled|cool)\b", t) and not _has(r"cool down", t):
        p["temperature"] = "cold"
    return p


class RuleNLU:
    def understand(self, text: str, state: str = "", pending: Optional[str] = None) -> NLU:
        t = (text or "").strip().lower()
        r = NLU(text=text or "")
        if not t:
            r.intent = "unclear"
            return r
        if len(re.sub(r"[^a-z]", "", t)) < 2:
            r.intent = "unclear"
            return r
        r.sentiment, r.short = sentiment(t)
        r.preferences = preferences(t)
        r.driving = _has(DRIVING, t)
        if r.driving:
            r.preferences["alcohol"] = False
        if _has(CELEBRATION, t) and r.sentiment != "negative":
            r.occasion = "celebration"
        elif r.sentiment == "negative":
            r.occasion = "bad_day"
        elif _has(AFTER_WORK, t):
            r.occasion = "after_work"

        d = menu.find(t)
        if _has(SAFETY, t):
            r.intent = "safety"
        elif _has(RUDE, t):
            r.intent = "rude"
        elif _has(GOODBYE, t) and not d:
            r.intent = "goodbye"
        elif _has(CORRECT, t):
            r.intent = "correct_mood"
            rest = re.split(r"not \w+", t, maxsplit=1)[-1]
            r.stated_mood = next((m for w, m in MOOD_WORDS.items() if re.search(rf"\b{w}\b", rest)), "neutral")
        elif d:
            r.intent, r.drink = "order", d.name
        elif _has(WHATS_IN, t):
            r.intent = "whats_in"
        elif _has(ASK_MENU, t):
            r.intent = "ask_menu"
        elif _has(UNSURE, t):
            r.intent = "unsure"
        elif menu.closest_unknown(t) and not _has(DECLINE, t):
            r.intent, r.unknown_drink = "order_unknown", menu.closest_unknown(t)[0]
        elif _has(ACCEPT, t) and not r.preferences.get("taste"):
            r.intent = "accept"
        elif _has(DECLINE, t):
            r.intent = "decline"
        elif r.preferences or r.driving:
            r.intent = "preference"
        elif _has(SENSITIVE, t):
            r.intent = "sensitive"
        elif _has(ABOUT_ARTHUR, t):
            r.intent = "about_arthur"
        elif "?" in t and not _has(BAR_WORDS, t):
            r.intent = "off_topic"
        else:
            r.intent = "small_talk"
        return r
