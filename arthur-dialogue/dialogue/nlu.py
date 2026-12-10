"""Understanding the customer's turn.

RuleNLU works offline (simulation, tests, and the fallback when Gemini fails).
GeminiPhraser.understand() returns the same fields as JSON (script: LLM interface).
The state machine decides what to do with the result; this file only classifies.
"""
import re
from dataclasses import dataclass, field
from typing import Dict, Optional

from . import menu

INTENTS = ("order", "order_category", "order_unknown", "ask_menu", "whats_in", "accept", "decline", "preference",
           "unsure", "thinking", "small_talk", "off_topic", "sensitive", "about_arthur", "unclear", "goodbye",
           "correct_mood", "rude", "safety")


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
    category: Optional[str] = None          # order_category: beer | cocktail | vodka | liquor | ... (house pick)
    wants_other: bool = False               # "can I have something else?"
    complete: bool = True                   # False: the guest stopped mid-sentence ("I'd like a ...")
    remember: list = field(default_factory=list)   # facts worth remembering for this visit (LLM)
    asked_back: bool = False                # S1: "Good, and you?" (Arthur answers it in one line)
    source: str = "rules"


def _has(pattern: str, t: str) -> bool:
    return re.search(pattern, t) is not None


SAFETY = r"suicid|kill myself|end it all|end my life|self[- ]?harm|hurt(ing)? myself|want to die|" \
         r"don'?t want to (live|be alive|be here anymore)|no reason to live"
RUDE = r"\b(idiot|stupid|dumb|useless|shut up|screw you|hate you|moron|piece of (junk|crap|shit)|f+u+c+k|fuck|bitch|" \
       r"bastard|asshole)\b"
GOODBYE = r"\b(bye|goodbye|good night|see you|see ya|gotta go|got to go|have to go|i'?m leaving|cheers,? bye|" \
          r"i'?m off(?!\s+(the\s+)?(alcohol|booze|drink|drinking|beer|wine|work|duty)))\b"   # "I'm off work" stays
CORRECT = r"\bi'?m not (sad|angry|upset|mad|grumpy|happy|surprised|down)\b|\bi am not (sad|angry|upset|mad|happy)\b"
DRIVING = r"\b(driv(e|ing)|my car|designated driver)\b"
NOT_DRIVING = r"driv(ing|er'?s) (test|lesson|exam|licen[cs]e|school|instructor)|passed my driv"
WHATS_IN = r"what'?s in (it|that|the|a)|ingredients|what is (it|that|in)\b|what'?s that\b|" \
           r"tell me (more )?about (it|that)|how does (it|that) taste|what does (it|that) taste"
# about a named drink: "what's a Hugo?", "tell me about the Negroni", "how does the Mojito taste?"
ABOUT_DRINK = r"\bwhat('?s| is) (a|an|the|in)\b|tell me (more )?about|how does .* taste|what does .* taste|" \
              r"what('?s| is) the difference"
ASK_MENU = r"what (do|have|else do) you (have|got|serve)|\bmenu\b|\boptions\b|what('?s| is) there|" \
           r"what can i (get|have|order)|what drinks"
UNSURE = r"don'?t know|not sure|no idea|surprise me|you (choose|pick|decide)|recommend|whatever you|dunno|" \
         r"best drink|what'?s good|what would you (have|take|get|drink)|" \
         r"up to you|anything('s| is)? fine|you tell me|something good"
ACCEPT = r"^(yes|yeah|yep|yup|sure|ok(ay)?|please|go on|sounds (good|great)|why not|absolutely|definitely|" \
         r"of course|let'?s do it|i'?ll (take|have) (it|that|one)|perfect|great|fine|alright|deal|go for it|lovely)\b"
DECLINE = r"^(no|nope|nah|not really|no thanks|no thank you|i'?m good|maybe not|something else|not for me|" \
          r"i'?d rather not|pass)\b"
WANT_OTHER = r"something else|another (one|drink)|different (one|drink)|other (one|drink)|something different|" \
             r"replace it|swap it|change it"
COMPLAINT = r"\btoo (sweet|strong|bitter|sour|weak|spicy|cold)\b|don'?t like (it|this)|not my (thing|taste)|" \
            r"tastes (bad|weird|awful)|disgusting|gross"
# Leading fillers the speech recogniser keeps ("uh yes I'd like ...")
FILLER = r"^((uh+|um+|er+|erm|hmm+|mm+|oh|ah+|well|so|okay so|ok so|like|yeah so)[ ,.!]+)+"
THINKING = r"^(uh+|um+|er+|erm|hmm+|mm+|let me think|let me see|give me a (sec|second|moment)|one (sec|second|moment)|" \
           r"wait|hold on|good question|i'?m thinking|i don'?t know yet|thinking)[ ,.!?]*$"
# A sentence that stops before the important part: "I'd like a", "can I get the", "maybe"
INCOMPLETE_END = {"a", "an", "the", "some", "and", "or", "but", "with", "of", "to", "like", "um", "uh", "er", "erm",
                  "hmm", "your"}          # "maybe" alone is caught by the start pattern; "a beer maybe" is done
NEGATORS = {"not", "no", "nothing", "without", "less", "too", "isn't", "aren't", "don't", "never", "nor"}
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


# S1: the guest asks back after answering "How are you?"
ASKED_BACK = r"\b(and you|how about you|what about you|and yourself|how are you|how'?s your (day|evening|night)|" \
             r"you\?)"
# S2: a reaction to a joke. "not funny" is not a laugh.
LAUGH = re.compile(r"\b(?:ha){2,}h?\b|\b(?:he){2,}\b|\bhah\b|\blol\b|\blmao\b|\brofl\b|(?<!not )(?<!n't )\bfunny\b|"
                   r"\bgood one\b|\bnice one\b|\bhilarious\b|\blove it\b")
_LAUGH_FILL = {"that's", "thats", "that", "was", "is", "a", "so", "oh", "okay", "ok", "very", "really", "pretty",
               "one", "good", "nice", "yeah", "yes", "wow", "ah", "ha", "he", "man", "you", "are", "too"}


def laugh_only(text: str) -> bool:
    """ "Haha", "Ha, good one!" - a laugh and nothing else to act on (not "Haha. A Mojito, please.")."""
    t = (text or "").lower()
    if not LAUGH.search(t):
        return False
    return all(w in _LAUGH_FILL for w in re.findall(r"[a-z']+", LAUGH.sub(" ", t)))


NEG_PHRASES = r"long (day|week|shift|night)|busy (day|week)|(hard|tough|crazy|hectic|rough) (day|week)|been better|" \
              r"could be better|not (great|good|so good|the best)|so[- ]so|meh\b|draining|drained|knackered|wiped out|burn(t|ed) out"


def sentiment(t: str):
    words = re.findall(r"[a-z']+!?", t)
    score = -1 if _has(NEG_PHRASES, t) else 0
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


TASTES = (("sweet", r"\bsweet"), ("fruity", r"\bfruit"), ("fresh", r"\bfresh|refreshing"), ("bitter", r"\bbitter"),
          ("citrus", r"citrus|\blemon|\borange"), ("strong", r"\bstrong"), ("spicy", r"\bspic|\bginger"),
          ("sparkling", r"sparkl|bubbl|fizz"), ("sour", r"\bsour"), ("smoky", r"\bsmok|\bpeat"))


def _negated(t: str, start: int) -> bool:
    """'not sweet', 'nothing too sweet', 'too sweet', 'without bubbles': a negator in the 3 words before."""
    before = re.findall(r"[a-z']+", t[:start])[-3:]
    return any(w in NEGATORS or w.endswith("n't") for w in before)


def preferences(t: str) -> Dict[str, object]:
    p: Dict[str, object] = {}
    taste, avoid = [], []
    for k, pat in TASTES:
        for m in re.finditer(pat, t):
            (avoid if _negated(t, m.start()) else taste).append(k)
    taste = [k for k in dict.fromkeys(taste) if k not in avoid]
    if taste:
        p["taste"] = taste
    if avoid:
        p["avoid"] = list(dict.fromkeys(avoid))
    if _has(r"no alcohol|non[- ]?alcoholic|alcohol[- ]free|without alcohol|virgin|\bsober\b|zero|mocktail|"
            r"\boff (the )?(alcohol|booze|drinking)|not drinking|don'?t drink|no booze", t):
        p["alcohol"] = False
    elif _has(r"\b(alcohol|boozy|something strong|with a kick)\b", t):
        p["alcohol"] = True
    if _has(r"\b(warm|hot|heat)\b", t):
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
        if _has(THINKING, t):                       # "hmm", "let me think": not an answer yet
            r.intent, r.complete, r.short = "thinking", False, True
            return r
        t = re.sub(FILLER, "", t).strip() or t      # "uh yes I'd like ..." -> "yes I'd like ..."
        words = re.findall(r"[a-z']+", t)
        if words and (words[-1] in INCOMPLETE_END and len(words) <= 6 and words[-2:] != ["you", "like"] or
                      _has(r"^(i'?d like|i want|i'?ll have|i'?ll take|can i (get|have)|could i (get|have)|give me|"
                           r"let me (get|have)|maybe)( a| an| the| some)?[ .,]*$", t)):
            r.complete = False
        if len(re.sub(r"[^a-z]", "", t)) < 2:
            r.intent = "unclear"
            return r
        r.sentiment, r.short = sentiment(t)
        r.preferences = preferences(t)
        r.driving = _has(DRIVING, t) and not _has(NOT_DRIVING, t)
        if r.driving:
            r.preferences["alcohol"] = False
        if _has(CELEBRATION, t) and r.sentiment != "negative":
            r.occasion = "celebration"
        elif r.sentiment == "negative":
            r.occasion = "bad_day"
        elif _has(AFTER_WORK, t):
            r.occasion = "after_work"

        d = menu.find(t)
        cat = menu.category(t) if not d else None
        r.wants_other = _has(WANT_OTHER, t)
        if _has(COMPLAINT, t):
            r.sentiment = "negative"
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
        elif d and (_has(WHATS_IN, t) or _has(ABOUT_DRINK, t)):
            r.intent, r.drink = "whats_in", d.name          # asks about it, does not order it
        elif d:
            r.intent, r.drink = "order", d.name
        elif menu.closest_unknown(t) and not cat and not _has(DECLINE, t):
            r.intent, r.unknown_drink = "order_unknown", menu.closest_unknown(t)[0]
        elif cat and not _has(WHATS_IN, t) and not _has(ASK_MENU, t):
            r.intent, r.category = "order_category", cat
            r.preferences["category"] = cat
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
        elif _has(DECLINE, t) or r.wants_other:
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
        if state == "S1" and _has(ASKED_BACK, t):
            r.asked_back = True                     # "Good, and you?" answers the question, it is not off-topic
            if r.intent in ("off_topic", "about_arthur", "unclear"):
                r.intent = "small_talk"
        return r
