"""Arthur's dialogue state machine (S0-S7 + global handlers).

The script leads: this class decides the state, the allowed humour and the
allowed actions. The phraser (LLM) only words the reply.

States: S0 Wait, S1 Greeting, S2 Check-in, S3 Order, S4 Recommend, S5 Serve,
S6 Check-back, S7 Farewell. Global handlers run inside every customer turn
(get_answer) and return to the state they interrupted.
"""
import random
import re
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from . import lines, menu
from .config import Config
from .events import EventLog
from .gestures import ARTHUR_LIBRARY, BASELINE_STYLE, G, backchannel, is_allowed, pick_idle, style_for
from .humour import JOKE_LANDED, JOKE_MISSED, HumourBandit
from .moods import ABSURD, CONFIDENT, NO_FACE, PUNS, SELF_IRONY, TEASING, UNCLEAR, Mood, Reading, policy_for
from .nlu import NLU, RuleNLU
from .offscript import FORCE, STEER, OffScriptTracker


class CustomerLeft(Exception):
    """No face for customer_left_s seconds."""


class VisitEnded(Exception):
    """Goodbye, safety text or polite end: the visit is over, Arthur already said the last line."""


@dataclass
class Visit:
    """Everything Arthur knows about the current customer. Nothing is saved after the visit."""
    label_at_start: str = NO_FACE          # what the module said when the visit started
    mood: Optional[Mood] = None            # mood Arthur acts on (None = unsure -> neutral)
    mood_corrected: bool = False           # golden rule 4: customer's words override the face
    greeting_style: str = ""
    open_question: str = ""                # question Arthur ended his last turn with
    history: List[dict] = field(default_factory=list)
    face_seen: bool = False
    cautious: bool = False                 # face and words disagree: no teasing, no upsell
    humour_off: bool = False               # mood dropped (after a joke): no more humour this visit
    light_humour: bool = False             # sad/angry customer smiled: puns and self-irony unlocked
    smile_noted: bool = False
    positive_signal: bool = False          # smile or positive words (allows the neutral upsell)
    occasion: str = "none"
    prefs: Dict[str, object] = field(default_factory=dict)
    driving: bool = False
    drinks: List[str] = field(default_factory=list)
    order: Optional[str] = None            # drink to serve in S5
    pending_changes: Dict[str, object] = field(default_factory=dict)  # applied only after accepting a substitute
    pending: Optional[str] = None          # recommended drink waiting for yes / no
    declines: int = 0
    alcohol_suggestions: int = 0
    upsell_for: List[str] = field(default_factory=list)   # drinks after which an upsell was offered
    jokes: int = 0
    jokes_used: set = field(default_factory=set)
    joke_missed_in: Optional[str] = None
    last_was_joke: bool = False
    rude: int = 0
    prompted: bool = False                 # the order question was already asked
    recommended_once: bool = False
    explained: Optional[str] = None        # drink already explained in S4 (then: trust me, then options)
    hesitations: int = 0                   # "hmm" while a recommendation is pending
    memory: List[str] = field(default_factory=list)   # facts the guest told Arthur (this visit only)
    declined: List[str] = field(default_factory=list) # recommendations the guest said no to


class Arthur:
    TICK_S = 0.1

    def __init__(self, robot, perception, log: EventLog, cfg: Optional[Config] = None,
                 phraser=None, clock=time.monotonic, sleep=time.sleep, rng: Optional[random.Random] = None):
        self.robot = robot
        self.perception = perception
        self.log = log
        self.cfg = cfg or Config()
        self.phraser = phraser
        self.clock = clock
        self.sleep = sleep
        self.rng = rng or random.Random()
        self.state = "S0"
        self.visit = Visit()
        self._last_idle: Optional[str] = None
        self.stop_event = None          # optional threading.Event, set it to stop run()
        self.nlu = RuleNLU()
        self.bandit = HumourBandit(self.rng)
        self.offscript = OffScriptTracker(log, self.cfg.offscript_max_turns)
        # live transcript for the webcam window / terminal: what Furhat heard, what Arthur understood, what he said
        self.last = {"guest": "", "understood": "", "arthur": ""}
        self.on_transcript: Optional[Callable[[str, str], None]] = None

    # ------------------------------------------------------------ helpers
    def _should_stop(self, until: Optional[float]) -> bool:
        if self.stop_event is not None and self.stop_event.is_set():
            return True
        return until is not None and self.clock() >= until

    def _goto(self, new_state: str) -> str:
        self.log.log_event("state", f"{self.state}->{new_state}")
        self.state = new_state
        return new_state

    def _gesture(self, g: G) -> None:
        self.robot.gesture(g)
        self.log.log_event("gesture", g.name)

    def _note(self, kind: str, text: str) -> None:
        self.last[kind] = text
        if self.on_transcript is not None:
            try:
                self.on_transcript(kind, text)
            except Exception:
                pass                    # display only, never stops the dialogue

    @staticmethod
    def describe(nlu: NLU) -> str:
        """One line for the screen: intent, drink, preferences, sentiment, rules or LLM."""
        parts = [nlu.intent + (f": {nlu.drink}" if nlu.drink else "")
                 + (f": {nlu.unknown_drink} (not on the menu)" if nlu.unknown_drink else "")]
        if nlu.preferences:
            parts.append(", ".join(f"{k}={'/'.join(v) if isinstance(v, list) else v}" for k, v in nlu.preferences.items()))
        if nlu.occasion != "none":
            parts.append(nlu.occasion)
        if nlu.driving:
            parts.append("driving")
        parts.append(nlu.sentiment)
        return " | ".join(parts) + f"  [{nlu.source}]"

    def _say(self, text: str, source: str = "seed", rate: float = 1.0) -> None:
        self._note("arthur", text)
        self.robot.say(text, rate=rate)
        self.log.log_event("say", text, source=source, state=self.state)
        self.visit.history.append({"role": "arthur", "text": text})

    # ------------------------------------------------------------ main loop
    def run(self, max_visits: Optional[int] = None, until: Optional[float] = None) -> None:
        visits = 0
        handlers = {"S1": self.s1_greeting, "S2": self.s2_checkin, "S3": self.s3_order, "S4": self.s4_recommend,
                    "S5": self.s5_serve, "S6": self.s6_checkback, "S7": self.s7_farewell}
        while max_visits is None or visits < max_visits:
            if self._should_stop(until):
                return
            if self.state == "S0":
                if self.s0_wait(until=until) is None:
                    return
                continue
            try:
                handlers[self.state]()
            except CustomerLeft:
                self._say(lines.CUSTOMER_LEFT)
                self.log.log_event("customer_left", self.state)
                self._goto("S0")
            except VisitEnded:
                self.wait_until_customer_leaves(until=until, say_goodbye=False)
            if self.state == "S0":
                visits += 1

    # ------------------------------------------------------------ S0 Wait
    def s0_wait(self, until: Optional[float] = None) -> Optional[str]:
        """Wait for a face. Change the idle expression about every 20 s.

        Voice but no face -> politely ask the person to step into the frame.
        If they keep talking off-camera after two prompts, greet anyway (no_face small talk).
        """
        cfg = self.cfg
        self.visit = Visit()
        self.robot.start_voice_watch()
        next_idle = self.clock() + self._idle_interval()
        face_since = None
        last_prompt = -1e9
        prompts = 0
        try:
            while True:
                now = self.clock()
                if self._should_stop(until):
                    return None
                reading = self.perception.read()

                if reading.has_face:
                    face_since = face_since if face_since is not None else now
                    if now - face_since >= cfg.face_confirm_s:
                        self.visit.label_at_start = reading.label
                        return self._goto("S1")
                else:
                    face_since = None

                if self.robot.voice_detected() and not reading.has_face:
                    if prompts >= 2 and now - last_prompt >= cfg.voice_no_face_cooldown_s / 2:
                        # still only a voice: greet without a face (Dan: no_face -> small talk)
                        self.log.log_event("voice_no_face", "greet_anyway")
                        self.visit.label_at_start = NO_FACE
                        return self._goto("S1")
                    if now - last_prompt >= cfg.voice_no_face_cooldown_s:
                        self.log.log_event("voice_no_face", f"prompt_{prompts + 1}")
                        self._gesture(G("BrowRaise", 0.6))
                        self._say(lines.STEP_INTO_FRAME[prompts % len(lines.STEP_INTO_FRAME)])
                        last_prompt = self.clock()
                        prompts += 1
                        next_idle = self.clock() + self._idle_interval()

                if now >= next_idle:
                    g = pick_idle(self.rng, self._last_idle)
                    self._last_idle = g.name
                    self.robot.gesture(g, idle=True)
                    self.log.log_event("idle", g.name)
                    next_idle = now + self._idle_interval()

                self.sleep(self.TICK_S)
        finally:
            self.robot.stop_voice_watch()

    def _idle_interval(self) -> float:
        j = min(self.cfg.idle_gesture_jitter_s, 0.2 * self.cfg.idle_gesture_every_s)
        return self.cfg.idle_gesture_every_s + self.rng.uniform(-j, j)

    # ------------------------------------------------------------ S1 Greeting
    def s1_greeting(self) -> str:
        """Greet according to the mood: a joke for good moods, a casual opener for neutral,
        calm for sad, short for angry. Then the transparency line and the opening question.

        happy / surprise  -> joke         (+ mirror BigSmile / Surprise-then-Smile)
        neutral           -> casual       (Smile, Nod)
        sad               -> calm         (subtle ExpressSad, slow Nod, slower voice)
        angry             -> short        (Nod, no smile) and skip the check-in -> S3
        unclear           -> ask          (neutral lines, "How's your day going?")   [Dan 1]
        no_face           -> small_talk   (neutral small talk, no mood adaptation)    [Dan 1]
        adaptive off      -> neutral lines, Smile + Nod, never skips the check-in     [Dan 3]
        """
        cfg = self.cfg
        self.robot.attend_user()
        reading = self._read_mood(cfg.mood_wait_s)
        label = reading.label
        self.visit.label_at_start = label
        self.log.log_event("perception", label, margin=reading.margin, used=cfg.adaptive)

        if not cfg.adaptive:
            mood, bank = None, lines.GREETING[Mood.NEUTRAL]
        elif label in CONFIDENT:
            mood = Mood(label)
            bank = lines.GREETING[mood]
        elif label == UNCLEAR:
            mood, bank = None, lines.GREETING_UNCLEAR
        else:
            mood, bank = None, lines.GREETING_NO_FACE
        self.visit.mood = mood
        style = bank["style"]
        welcome, question = bank[self.rng.choice("AB")]

        gestures = self._greeting_gestures(mood, label)
        transparency = lines.transparency_for(mood, label) if cfg.adaptive else lines.TRANSPARENCY_PLAYFUL
        rate = policy_for(mood, cfg.adaptive).speech_rate

        welcome, question, suggested, source = self._phrase_greeting(welcome, question, mood, label, style)
        if suggested and cfg.adaptive and not gestures:
            gestures = [G(suggested, 0.6)]

        self.log.log_event("strategy", f"greeting:{style}")
        if gestures:
            self._gesture(gestures[0])
        self._say(f"{welcome} {transparency} {question}", source=source, rate=rate)
        for g in gestures[1:]:
            self._gesture(g)

        self.visit.greeting_style = style
        self.visit.open_question = question
        skip_checkin = cfg.adaptive and mood == Mood.ANGRY
        self.visit.prompted = skip_checkin          # the angry greeting already asked for the order
        return self._goto("S3" if skip_checkin else "S2")

    def _read_mood(self, wait_s: float) -> Reading:
        """Give the module up to wait_s (its 2 s window) to become confident."""
        end = self.clock() + wait_s
        reading = self.perception.read()
        while not reading.confident and self.clock() < end:
            self.sleep(self.TICK_S)
            reading = self.perception.read()
        if self.visit.label_at_start == NO_FACE and not reading.has_face:
            return Reading(NO_FACE)
        return reading

    def _greeting_gestures(self, mood: Optional[Mood], label: str) -> List[G]:
        if not self.cfg.adaptive:
            return [G("Smile", 0.6), G("Nod", 0.5)]
        if mood is None:
            return [G("Smile", 0.5)] if label == UNCLEAR else []
        style = style_for(mood, True)
        if style.mirror:                       # happy, surprised, sad (concern)
            out = list(style.mirror)
            if mood == Mood.SAD:
                out.append(G("Nod", 0.4, 1.6))
            return out
        if mood == Mood.NEUTRAL:
            return [G("Smile", 0.7), G("Nod", 0.5)]
        return [G("Nod", 0.5, 1.4)]           # angry: steady, no smile

    def _phrase_greeting(self, welcome: str, question: str, mood: Optional[Mood], label: str, style: str):
        """Let the LLM vary the seed greeting. Any problem -> the seed line."""
        if self.phraser is None or not self.cfg.llm_enabled:
            return welcome, question, None, "seed"
        request = {
            "state": "S1", "task": "greeting", "style": style,
            "mood": mood.value if mood else ("unsure" if label == UNCLEAR else "unknown"),
            "humour_allowed": style in ("joke", "casual"),
            "seed_welcome": welcome, "seed_question": question,
        }
        result, reason = self.phraser.phrase(request, timeout_s=self.cfg.llm_timeout_s)
        if result is not None:
            w, q, g = (self._clean_reply(result.get("welcome")), self._clean_reply(result.get("question")),
                       result.get("gesture") or None)
            ok = (isinstance(w, str) and isinstance(q, str) and w.strip() and q.strip().endswith("?")
                  and len((w + " " + q).split()) <= 40 and (g is None or is_allowed(g)))
            if ok:
                return w.strip(), q.strip(), g, "llm"
            reason = "invalid_output"
        self.log.log_event("fallback", reason, state="S1")
        return welcome, question, None, "seed"

    # ================================================================ S2 Check-in
    def s2_checkin(self) -> str:
        """The customer answers the greeting question. Their words decide the branch (max. 2 turns)."""
        prev = self.visit.mood if self.cfg.adaptive else None
        nlu = self.get_answer("S2", self.visit.open_question)
        if self.visit.mood_corrected:                               # "I'm not sad, just tired" (bug 5)
            prev = self.visit.mood
        self._keep_prefs(nlu)                                       # "... something without alcohol" (bug 3)
        if nlu.intent == "forced":
            return self._goto("S3")
        if nlu.intent in ("order", "order_category", "order_unknown") or (nlu.intent == "preference" and nlu.drink):
            return self._handle_order(nlu)                          # ordered right away in the check-in
        self.visit.occasion = nlu.occasion if nlu.occasion != "none" else self.visit.occasion
        conflict = self._fuse(nlu)
        s = nlu.sentiment

        if not self.cfg.adaptive:                                   # baseline: neutral table only
            key = "neutral_short" if nlu.short else ("neutral_negative" if s == "negative" else "neutral_positive")
            return self._to_order(lines.S2[key], strategy="checkin:neutral")

        if conflict:                                                # smiling face, negative words (T08)
            self._say_line(lines.S2["conflict"], gesture=G("Nod", 0.4, 1.4))
            self.log.log_event("strategy", "checkin:conflict")
            nlu2 = self.get_answer("S2", "Brave face, or good riddance?")
            if nlu2.sentiment == "positive" or "riddance" in nlu2.text.lower():
                self._set_mood(Mood.HAPPY, "words")
                return self._to_order(lines.S2["conflict_riddance"])
            self._set_mood(Mood.SAD, "words")
            return self._to_order(lines.S2["conflict_brave"])

        if prev == Mood.SAD:
            self.log.log_event("strategy", "comfort")
            if nlu.intent in ("preference", "unsure") and self.visit.prefs:
                return self._goto("S4")                             # wishes stated: recommend from them
            if nlu.short or s == "positive":                          # "I'm fine, really." (T09)
                return self._comfort(lines.S2["sad_fine"])
            if nlu.intent in ("preference", "accept", "unsure"):
                return self._comfort(lines.S2["sad_drink"])
            return self._comfort(lines.S2["sad_talk"])               # T04

        if prev == Mood.HAPPY:
            if s == "negative":                                     # face no longer happy -> apologise, ask
                self._say_line(lines.S2["happy_negative"])
                self.log.log_event("strategy", "checkin:apology")
                nlu2 = self.get_answer("S2", "Want to tell me, or shall I just make you something nice?")
                self._fuse(nlu2)
                return self._comfort(lines.S2["sad_talk"]) \
                    if self.visit.mood == Mood.SAD else self._to_order(lines.S2["neutral_negative"])
            line = lines.S2["happy_positive"]
            if self._teasing_ok():
                line += " " + lines.S2["happy_tease"]
                self.log.log_event("strategy", "tease")
            self._set_mood(Mood.HAPPY, "words")
            return self._to_order(line, suggest=[d.name for d in menu.role_list("celebrate")])  # T03

        if prev == Mood.SURPRISED:
            if s == "negative":                                     # T07
                return self._comfort(lines.S2["surprised_negative"])
            self._set_mood(Mood.HAPPY, "words")                     # T06
            return self._to_order(lines.S2["surprised_positive"], suggest=[d.name for d in menu.role_list("surprise")])

        # neutral, unclear or no face: the words decide
        if nlu.intent in ("preference", "unsure") and self.visit.prefs:
            return self._goto("S4")                                 # wishes stated: recommend from them
        if s == "negative":
            return self._to_order(lines.S2["neutral_negative"], strategy="checkin:sympathy")
        if s == "positive":
            face = self.perception.read()
            line = lines.S2["very_positive_neutral_face"] if face.label == "neutral" else lines.S2["neutral_positive"]
            return self._to_order(line)
        return self._to_order(lines.S2["neutral_short"])            # T05

    def _comfort(self, ack: str) -> str:
        d = menu.role("comfort")
        return self._offer(d, f"{ack} " + lines.S2["sad_offer"].format(drink=d.name, what=d.what))

    def _keep_prefs(self, nlu: NLU) -> None:
        """Wishes are remembered for the whole visit, whatever state they were said in."""
        v = self.visit
        for k, val in (nlu.preferences or {}).items():
            if k == "taste":
                v.prefs["taste"] = list(dict.fromkeys(list(v.prefs.get("taste", [])) + list(val)))
                v.prefs["avoid"] = [a for a in v.prefs.get("avoid", []) if a not in val]
            elif k == "avoid":
                v.prefs["avoid"] = list(dict.fromkeys(list(v.prefs.get("avoid", [])) + list(val)))
                v.prefs["taste"] = [t for t in v.prefs.get("taste", []) if t not in val]
            else:
                v.prefs[k] = val
        for fact in nlu.remember or ():
            if fact and fact not in v.memory:
                v.memory.append(str(fact))

    def _to_order(self, ack: str, suggest=(), strategy: Optional[str] = None) -> str:
        """Acknowledge, then ask the order question in the same turn -> S3."""
        if strategy:
            self.log.log_event("strategy", strategy)
        prompt = lines.ORDER_PROMPT[self._mood_key()]
        names = [n for n in suggest if menu.matches(menu.MENU[n], self.visit.prefs, self._alcohol_ok())]
        if names:
            prompt += " The " + " or the ".join(names) + " would fit"
            alt = menu.non_alcoholic(menu.MENU[names[0]])
            if all(menu.MENU[n].alcohol for n in names) and menu.matches(
                    alt, self.visit.prefs, alcohol_ok=False, check_category=False):
                prompt += f" - or the {alt.name} without alcohol"
            prompt += "."
            self._count_alcohol([menu.MENU[n] for n in names])
        self._say_line(f"{ack} {prompt}")
        self.visit.prompted = True
        return self._goto("S3")

    # ================================================================ S3 Order
    def s3_order(self) -> str:
        if not self.visit.prompted:
            self._say_line(lines.ORDER_PROMPT[self._mood_key()])
        self.visit.prompted = False
        nlu = self.get_answer("S3", lines.ORDER_PROMPT[self._mood_key()], options=self._options_line())
        return self._handle_order(nlu)

    def _handle_order(self, nlu: NLU) -> str:
        v = self.visit
        if nlu.intent == "forced":
            return self._goto("S4")
        self._keep_prefs(nlu)
        if nlu.intent == "whats_in" and nlu.drink:             # "what's in a Negroni?" -> explain, then offer
            d = menu.MENU[nlu.drink]
            v.explained = d.name
            if d.alcohol and not self._alcohol_allowed():
                alt = menu.non_alcoholic(d)
                line = f"{lines.WHATS_IN.format(what=d.what)} " + lines.NO_ALC_VERSION.format(drink=alt.name,
                                                                                            note=alt.serve_note)
                d = alt
            else:
                line = f"{lines.WHATS_IN.format(what=d.what)} {lines.WANT_ONE}"
            return self._offer(d, line)
        if nlu.drink:
            d = menu.MENU[nlu.drink]
            v.prefs.pop("category", None)  # a named order explicitly chooses its own category
            if d.alcohol and v.driving:
                alt = menu.non_alcoholic(d)
                return self._offer(alt, lines.DRIVING.format(drink=alt.name) + " Want that instead?")
            if d.alcohol and v.prefs.get("alcohol") is False:      # "a Moscow Mule without alcohol" (bug 1)
                alt = menu.non_alcoholic(d)
                return self._offer(alt, lines.NO_ALC_VERSION.format(drink=alt.name, note=alt.serve_note))
            if not menu.matches(d, v.prefs, self._alcohol_allowed()):
                return self._offer(d, "")
            self._say_line(lines.CONFIRM.format(drink=d.name), gesture=G("Nod", 0.5))
            v.order = d.name
            self.log.log_event("drink", f"ordered:{d.name}")
            return self._goto("S5")
        if nlu.intent == "order_category" and nlu.category and menu.house_pick(nlu.category):
            d = menu.house_pick(nlu.category)
            if d.alcohol and not self._alcohol_ok():
                d = menu.non_alcoholic(d)
            return self._offer(d, lines.HOUSE_PICK.format(category=nlu.category, drink=d.name, note=d.serve_note))
        if nlu.intent == "order_unknown" and nlu.unknown_drink:
            alt = menu.closest_unknown(nlu.unknown_drink)[1]
            if alt.alcohol and not self._alcohol_ok():
                alt = menu.non_alcoholic(alt)
            return self._offer(alt, lines.UNAVAILABLE.format(request=nlu.unknown_drink), different=True)
        if nlu.intent == "ask_menu":
            self._say_line(self._three_options())
            self.visit.prompted = True
            return self._goto("S3")
        if nlu.intent == "thinking" and self.state == "S3" and not v.hesitations:
            v.hesitations += 1                                     # still deciding: no recommendation yet
            self._say_line(lines.STILL_THINKING["S3"], guide="turn_taking")
            v.prompted = True
            return self._goto("S3")
        if nlu.intent == "preference" and nlu.driving and not nlu.preferences.get("taste"):
            alt = menu.recommend(self._rec_mood(), v.prefs, alcohol_ok=False, adaptive=self.cfg.adaptive)
            return self._offer(alt, lines.DRIVING.format(drink=alt.name) + " " + lines.WANT_ONE if alt else "")
        if self.cfg.adaptive and v.mood == Mood.ANGRY and nlu.sentiment == "negative" and nlu.intent == "small_talk":
            d = menu.role("calm")
            return self._offer(d, lines.S2["angry_vent"] + " " + lines.ANGRY_COLD.format(drink=d.name, what=d.what))
        if nlu.intent == "decline":
            self._say_line(lines.DECLINE_TWICE)
            return self._goto("S3")
        return self._goto("S4")            # unsure, preference, small talk -> recommend

    # ================================================================ S4 Recommend
    def s4_recommend(self) -> str:
        v = self.visit
        if v.pending is None:
            d = menu.recommend(self._rec_mood(), v.prefs, exclude=v.drinks + v.declined,
                               alcohol_ok=self._alcohol_ok(), adaptive=self.cfg.adaptive)
            return self._offer(d, self._recommend_line(d) if d else "", goto=False) or self.s4_recommend()
        nlu = self.get_answer("S4", f"Want a {v.pending}?", options=self._options_line())
        pending = menu.MENU[v.pending]
        if nlu.intent == "forced":
            v.pending = None
            self._say_line(lines.DECLINE_TWICE)
            return self._goto("S3")
        if nlu.drink and nlu.drink != pending.name:
            if nlu.intent != "whats_in":
                self.log.log_event("recommendation", "declined")
                v.declined.append(pending.name)
            v.pending = None
            return self._handle_order(nlu)
        if nlu.intent in ("order_category", "order_unknown"):
            v.pending = None
            return self._handle_order(nlu)
        if nlu.intent in ("accept", "order"):                      # only a clear yes counts (bug 6: "Hmm" is not a yes)
            self._keep_prefs(nlu)
            changes = {k: value for k, value in v.pending_changes.items() if k not in nlu.preferences}
            effective = dict(v.prefs, **changes)
            if not menu.matches(pending, effective, self._alcohol_allowed()):
                v.pending = None
                alt = menu.non_alcoholic(pending) if pending.alcohol and not self._alcohol_allowed() else None
                line = lines.NO_ALC_VERSION.format(drink=alt.name, note=alt.serve_note) if alt else ""
                return self._offer(alt, line)
            v.prefs.update(changes)
            v.pending_changes = {}
            self._say_line(lines.ACCEPT_PLAYFUL if self._mood_key() in ("happy", "neutral", "surprise")
                           else lines.ACCEPT_CALM, gesture=G("Nod", 0.5))
            self.log.log_event("recommendation", "accepted")
            v.order, v.pending, v.hesitations = pending.name, None, 0
            return self._goto("S5")
        if nlu.intent in ("whats_in",) or (nlu.intent == "unsure" and v.explained != pending.name):
            v.explained = pending.name                             # "what's in it?" / "which one do you recommend?"
            self._say_line(lines.WHATS_IN.format(what=pending.what) + " " + lines.WANT_ONE, guide="S4")
            return self._goto("S4")
        if nlu.intent in ("thinking", "small_talk", "unsure") and v.hesitations < 1:
            v.hesitations += 1                                     # "Hmm." -> ask again, no order yet
            self._say_line(lines.HESITATE.format(drink=pending.name), guide="turn_taking")
            return self._goto("S4")
        if nlu.intent == "preference":
            self._keep_prefs(nlu)
            v.pending = None
            return self._goto("S4")
        if nlu.intent == "ask_menu":
            v.pending = None
            self._say_line(self._three_options())
            v.prompted = True
            return self._goto("S3")
        if nlu.intent == "decline":
            self.log.log_event("recommendation", "declined")
            v.declined.append(pending.name)
            v.declines += 1
            if v.declines == 1:
                alt = menu.role("decline_alternative")
                if alt.name == pending.name:
                    alt = menu.role("water")
                v.pending = None
                return self._offer(alt, lines.DECLINE_ALT.format(drink=alt.name))
            v.pending = None
            self._say_line(lines.DECLINE_TWICE)
            return self._goto("S3")
        v.pending, v.hesitations = None, 0                         # still no answer: show three options
        self._say_line(self._three_options())
        v.prompted = True
        return self._goto("S3")

    def _offer(self, d: Optional["menu.Drink"], line: str, goto: bool = True, *, different: bool = False):
        """Validate every proposal; any relaxed category/temperature needs a fresh yes."""
        v = self.visit
        v.order = None
        v.pending_changes = {}
        allowed = self._alcohol_ok()
        excluded = v.drinks + v.declined
        if not menu.matches(d, v.prefs, allowed):
            if not different:
                line = lines.CONSTRAINT_MISMATCH if d else ""
            d = menu.recommend(self._rec_mood(), v.prefs, exclude=excluded,
                               alcohol_ok=allowed, adaptive=self.cfg.adaptive)
            different = True
        if d is None:
            relaxed = dict(v.prefs)
            relaxed.pop("category", None)
            if relaxed.get("temperature") == "hot":
                relaxed["temperature"] = "cold"
            water = menu.role("water")
            d = water if water.name not in excluded and menu.matches(water, relaxed, allowed) else menu.recommend(
                self._rec_mood(), relaxed, exclude=excluded, alcohol_ok=allowed, adaptive=self.cfg.adaptive)
            explanation = lines.NO_HOT if v.prefs.get("temperature") == "hot" else lines.NO_MATCH
            line = (line + " " if different and line else "") + explanation
            different = True
            if d is None:
                v.pending = None
                self._say(line + " Which other drink would you like?")
                return self._goto("S3")
            if v.prefs.get("temperature") == "hot":
                v.pending_changes["temperature"] = "cold"
            if v.prefs.get("category") and not menu.matches_category(d, v.prefs["category"]):
                v.pending_changes["category"] = d.category
        if different:
            line = (line + " " if line else "") + lines.DIFFERENT_OPTION.format(drink=d.name, note=d.serve_note)
        if d.alcohol:
            alt = menu.non_alcoholic(d)
            if menu.matches(alt, v.prefs, alcohol_ok=False, check_category=False):
                line += lines.NON_ALC_ADDON.format(drink=alt.name)
        if d.alcohol:
            self._count_alcohol([d])
        if not line.rstrip().endswith("?"):
            line += " " + lines.WANT_ONE
        if different:
            self._say(line)  # keep the missing-item/difference disclosure intact
        else:
            self._say_line(line, gesture=self._mood_gesture(), guide="S4")
        v.pending = d.name
        v.recommended_once = True
        self.log.log_event("strategy", f"recommend:{d.name}")
        if goto:
            return self._goto("S4")
        return None

    def _recommend_line(self, d: "menu.Drink") -> str:
        v = self.visit
        parts = [t for t in v.prefs.get("taste", []) if t in d.taste][:2]          # only what really matches
        parts = [" and ".join(parts)] if parts else []
        if v.prefs.get("avoid") and not set(v.prefs["avoid"]) & set(d.taste):
            parts.append("not " + " or ".join(v.prefs["avoid"][:2]))
        if v.prefs.get("alcohol") is False and not d.alcohol:
            parts.append("no alcohol")
        if parts:
            pref = " and ".join(parts)
            return lines.PREFERENCE_MATCH.format(pref=pref[0].upper() + pref[1:], drink=d.name) + f" {d.what}."
        key = self._mood_key()
        if key in ("sad", "angry"):
            return lines.SUGGEST_CALM.format(drink=d.name, note=d.serve_note)
        return lines.PRESCRIBE.format(drink=d.name)

    # ================================================================ S5 Serve (+ joke slot)
    def s5_serve(self) -> str:
        v = self.visit
        d = menu.MENU[v.order]
        if not menu.matches(d, v.prefs, self._alcohol_allowed()):
            return self._offer(d, "")
        key = self._mood_key()
        tips = [lines.SERVE_TIPS[0]]                                             # "Take your time drinking."
        if d.alcohol and key in ("happy", "neutral", "surprise") and not v.cautious:   # playful ones: never when low
            tips += list(lines.SERVE_TIPS[1:]) + ([lines.SERVE_TIP_AGAIN] if v.drinks else [])
        line = f"{lines.SERVE} {self.rng.choice(tips).format(drink=d.name)}"      # hard-coded, no LLM
        gestures = {"happy": [G("BigSmile"), G("Wink")], "neutral": [G("Smile", 0.7)],
                    "surprise": [G("BrowRaise", 0.7), G("Smile", 0.6)], "sad": [G("Nod", 0.4, 1.6)],
                    "angry": [G("Nod", 0.5)]}[key] if self.cfg.adaptive else [G("Smile", 0.6)]
        self._gesture(gestures[0])
        self._say(line, rate=self._rate())
        for g in gestures[1:]:
            self._gesture(g)
        v.drinks.append(d.name)
        v.order = None
        self.log.log_event("drink", f"served:{d.name}")
        self._check_smile_after_low_mood()
        self._joke_slot("S5")
        self._pause(self.cfg.drink_pause_s)
        return self._goto("S6")

    # ================================================================ S6 Check-back and upsell
    def s6_checkback(self) -> str:
        v = self.visit
        self._fuse(None)
        last = v.drinks[-1] if v.drinks else None
        can_upsell = last not in v.upsell_for and len(v.drinks) < self.cfg.max_drinks
        key = self._mood_key()
        started_low = v.label_at_start in ("sad", "angry") and self.cfg.adaptive

        offer = None
        if not self.cfg.adaptive:
            if can_upsell and not v.upsell_for:                     # baseline: always once, at check-back
                offer, kind = self._upsell_drink(menu.role("upsell_neutral")), "neutral_smile"
        elif can_upsell and not v.cautious and not v.humour_off and not started_low:
            if key == "happy":
                offer, kind = self._upsell_drink(menu.recommend(Mood.HAPPY, v.prefs, exclude=v.drinks,
                                                                alcohol_ok=self._alcohol_ok())), "happy"
            elif key == "neutral" and v.positive_signal:
                offer, kind = self._upsell_drink(menu.role("upsell_neutral")), "neutral_smile"
            elif key == "surprise" and v.positive_signal:
                offer, kind = self._upsell_drink(menu.role("upsell_surprise")), "surprise"

        if offer is not None:
            v.upsell_for.append(last)
            self.log.log_event("upsell", f"offered:{offer.name}")
            self._say_line(lines.CHECKBACK[kind].format(drink=offer.name), gesture=self._mood_gesture())
            nlu = self.get_answer("S6", "Another one?")
            self._keep_prefs(nlu)
            if nlu.intent == "whats_in":                           # "what's in it?" -> explain the offer first
                nlu.drink = nlu.drink or offer.name
                return self._handle_order(nlu)
            if nlu.intent == "order_unknown":
                return self._handle_order(nlu)
            if nlu.drink or nlu.intent == "order_category":
                self.log.log_event("upsell", "accepted")
                return self._handle_order(nlu)
            if nlu.intent == "accept":
                if not menu.matches(offer, v.prefs, self._alcohol_allowed()):
                    alt = menu.non_alcoholic(offer) if offer.alcohol and not self._alcohol_allowed() else None
                    line = lines.NO_ALC_VERSION.format(drink=alt.name, note=alt.serve_note) if alt else ""
                    return self._offer(alt, line)
                self.log.log_event("upsell", "accepted")
                v.order = offer.name
                if kind == "happy":
                    self._say_line(lines.ANOTHER_ROUND.format(drink=offer.name))
                return self._goto("S5")
            self.log.log_event("upsell", "declined")
            self._say_line(lines.CHECKBACK_NO[kind])
            return self._goto("S7")

        if key == "sad" or (started_low and v.label_at_start == "sad"):
            self._say_line(lines.CHECKBACK["sad"], gesture=G("Nod", 0.4, 1.5))
            nlu = self.get_answer("S6", "Can I bring you a glass of water?")
            if nlu.intent == "order_unknown":
                return self._handle_order(nlu)
            if nlu.intent in ("accept", "order") or nlu.drink in ("Water", "Sparkling Water"):
                effective = dict(v.prefs)
                effective.pop("category", None)  # the guest just accepted this specific water offer
                if not menu.matches(menu.role("water"), effective, alcohol_ok=False):
                    return self._offer(menu.role("water"), "")
                if "category" in v.prefs:
                    v.prefs["category"] = menu.role("water").category
                self._say(lines.FREE_WATER, rate=self._rate())
                self.log.log_event("drink", "served:water (free)")
            return self._goto("S7")
        if key == "angry" or started_low:
            self._say_line(lines.CHECKBACK["angry"])
            nlu = self.get_answer("S6", "Anything else I can do for you?")
            if nlu.drink or nlu.intent in ("order_unknown",):
                return self._handle_order(nlu)
            return self._goto("S7")
        self._say_line(lines.CHECKBACK["neutral"])
        nlu = self.get_answer("S6", "How's the drink?")
        self._keep_prefs(nlu)
        if nlu.drink or nlu.intent in ("order_category", "order_unknown"):
            return self._handle_order(nlu)
        if (nlu.wants_other or nlu.sentiment == "negative" and nlu.intent in ("decline", "preference")) \
                and len(v.drinks) < self.cfg.max_drinks:            # "too sweet, something else?" (bug 7)
            self.log.log_event("replacement", v.drinks[-1] if v.drinks else "-")
            d = menu.recommend(self._rec_mood(), v.prefs, exclude=v.drinks + v.declined,
                               alcohol_ok=self._alcohol_ok(), adaptive=self.cfg.adaptive)
            return self._offer(d, lines.REPLACE.format(drink=d.name, what=d.what) if d else "")
        self._say_line(lines.HOW_IS_IT_POSITIVE if nlu.sentiment == "positive" or nlu.intent == "accept"
                       else lines.HOW_IS_IT_OTHER)
        return self._goto("S7")

    def _upsell_drink(self, d: Optional["menu.Drink"]) -> Optional["menu.Drink"]:
        if d is None or d.name in self.visit.drinks or d.name in self.visit.declined or not menu.matches(
                d, self.visit.prefs, self._alcohol_ok()):
            d = menu.recommend(self._rec_mood(), self.visit.prefs, exclude=self.visit.drinks + self.visit.declined,
                               alcohol_ok=self._alcohol_ok(), adaptive=self.cfg.adaptive)
        if d and d.alcohol:
            self._count_alcohol([d])
        return d

    # ================================================================ S7 Farewell
    def s7_farewell(self) -> str:
        v = self.visit
        key = self._mood_key()
        improved = (self.cfg.adaptive and v.label_at_start in ("sad", "angry")
                    and v.mood in (Mood.NEUTRAL, Mood.HAPPY, None) and (v.smile_noted or v.mood is not None))
        if improved:
            line = lines.FAREWELL["improved"]
        elif key == "happy" and v.occasion == "celebration":
            line = lines.FAREWELL["happy_celebration"]
        else:
            line = lines.FAREWELL[key]
        if key in ("happy", "neutral") and not v.humour_off and not v.cautious:
            line += " " + lines.SIGNATURE_GOODBYE
        self._say_line(line, gesture=G("Smile", 0.6) if key in ("happy", "neutral", "surprise") else G("Nod", 0.4))
        self.log.log_event("script_complete", True)
        self.log.log_event("strategy", "farewell:improved" if improved else f"farewell:{key}")
        self._goto("S0")
        raise VisitEnded()

    # ================================================================ customer turn + global handlers
    def get_answer(self, state: str, question: str, options: Optional[str] = None) -> NLU:
        """Listen for one on-script answer. Global handlers run here and then return to the step's question:
        silence, unclear speech, off-topic (max. two turns), rude, safety, goodbye, mood correction, driving."""
        silences = unclear = murmurs = 0
        while True:
            wait = self.cfg.think_silence_s if state in ("S3", "S4") else self.cfg.silence_s
            text = self._listen(wait)
            self._check_left()
            if not text.strip():
                if getattr(self.robot, "last_listen_had_voice", False) and murmurs < 2:
                    murmurs += 1            # they were talking but no words came through: don't interrupt
                    self.log.log_event("murmur", murmurs, state=state)
                    continue
                self._note("guest", "(silence)")
                silences += 1
                self.log.log_event("silence", silences, state=state)
                if silences == 1:
                    self._say_line(self._silence_line(lines.SILENCE_1, state))
                    continue
                if silences == 2:
                    self._say_line(options or self._silence_line(lines.SILENCE_2, state))
                    continue
                return NLU(text="", intent="forced")
            self.log.log_event("hear", text, state=state)
            self.visit.history.append({"role": "customer", "text": text})
            self._note("guest", text)
            nlu = self.understand(text, state, question)
            if not nlu.complete:            # "I'd like a ..." / "hmm": give them up to 3 s for the rest
                more = self._listen(self.cfg.continue_s)
                self._check_left()
                if more.strip():
                    self.log.log_event("hear", more, state=state, continued=True)
                    text = f"{text} {more}"
                    self.visit.history[-1]["text"] = text
                    self._note("guest", text)
                    nlu = self.understand(text, state, question)
                elif not nlu.drink and not nlu.category and nlu.intent not in (
                        "thinking", "accept", "decline", "goodbye", "safety", "rude", "correct_mood", "off_topic"):
                    self.log.log_event("incomplete", text, state=state)
                    self._say_line(lines.STILL_THINKING.get(state, lines.STILL_THINKING["default"]),
                                   guide="turn_taking")
                    continue
            self._keep_prefs(nlu)
            self._note("understood", self.describe(nlu))
            self._backchannel()
            if nlu.driving and not self.visit.driving:
                self.visit.driving = True
                self.visit.prefs["alcohol"] = False
                self.log.log_event("driving", True)

            if nlu.intent == "safety":
                self.log.log_event("safety", state)
                self._note("arthur", lines.SAFETY)
                self.robot.say(lines.SAFETY, rate=0.9)        # fixed text, never from the LLM
                self.log.log_event("say", lines.SAFETY, source="fixed", state=state)
                self.visit.humour_off = True
                self._goto("S0")
                raise VisitEnded()
            if nlu.intent == "rude":
                self.visit.rude += 1
                self.log.log_event("rude", self.visit.rude, state=state)
                self.visit.humour_off = True
                if self.visit.rude >= 2:
                    self._say(lines.RUDE_2)
                    self._goto("S0")
                    raise VisitEnded()
                self._say(f"{lines.RUDE_1} {question}")
                continue
            if nlu.intent == "goodbye":
                self.log.log_event("goodbye_early", state)
                self._say_line(lines.FAREWELL[self._mood_key()])
                self._goto("S0")
                raise VisitEnded()
            if nlu.intent == "correct_mood":
                stated = nlu.stated_mood or "neutral"
                mood = Mood(stated) if stated in CONFIDENT else Mood.NEUTRAL
                self.log.log_event("mood_correction", f"{self.visit.mood.value if self.visit.mood else 'unsure'}->{mood.value}")
                self.visit.mood, self.visit.mood_corrected, self.visit.cautious = mood, True, False
                self._say_line(f"{lines.CORRECTION} {question}")
                continue
            if nlu.intent in ("off_topic", "sensitive", "about_arthur"):
                r = self.offscript.on_turn(state, on_script=False)
                answer = {"sensitive": lines.SENSITIVE, "about_arthur": lines.ABOUT_ARTHUR}.get(
                    nlu.intent, nlu.answer or lines.OFFTOPIC_GENERIC)
                if r == STEER:
                    self._say(f"{answer} {question}", source=nlu.source)
                    continue
                self._say_line(options or self._options_line())          # FORCE (T11)
                return NLU(text=text, intent="forced")
            if nlu.intent == "unclear":
                unclear += 1
                if unclear == 1:
                    self._say_line(lines.UNCLEAR_1)
                    continue
                self._say_line(options or self._options_line())          # T13
                if unclear >= 3:
                    return NLU(text=text, intent="forced")
                continue
            self.offscript.on_turn(state, on_script=True)
            return nlu

    def _listen(self, timeout: float) -> str:
        return self.robot.listen(timeout, end_speech_s=self.cfg.end_speech_s) or ""

    def _silence_line(self, bank: dict, state: str) -> str:
        line = bank.get(state, bank["default"])
        return line.format(pending=self.visit.pending or "drink")

    def understand(self, text: str, state: str, question: str) -> NLU:
        """Gemini if available (script JSON contract), else / on failure the rule-based NLU."""
        rules = self.nlu.understand(text, state, self.visit.pending)
        if self.phraser is None or not self.cfg.llm_enabled or not hasattr(self.phraser, "understand"):
            return rules
        req = {"state": state, "question": question, "utterance": text, "pending": self.visit.pending,
               "mood": self.visit.mood.value if self.visit.mood else "unsure",
               "memory": self._memory_notes(), "history": self.visit.history[-self.cfg.history_turns:]}
        data, reason = self.phraser.understand(req, timeout_s=self.cfg.llm_timeout_s)
        if data is None:
            self.log.log_event("fallback", f"nlu:{reason}", state=state)
            return rules
        from .nlu import INTENTS
        intent = data.get("intent")
        if intent not in INTENTS:
            self.log.log_event("fallback", "nlu:invalid_intent", state=state)
            return rules
        if rules.intent in ("safety", "rude", "thinking", "goodbye", "decline"):  # refusal is never acceptance
            return rules
        drink = menu.find(str(data.get("drink") or "")) if data.get("drink") else None
        out = NLU(text=text, intent=intent, drink=drink.name if drink else None, source="llm")
        cat = str(data.get("category") or "").lower().strip()
        cat = cat if menu.house_pick(cat) else (menu.category(cat) or menu.category(text) or rules.category)
        if intent == "order" and not drink:
            if cat and menu.house_pick(cat):                    # "a beer" named as a drink -> house pick
                out.intent = "order_category"
            else:
                out.intent = "order_unknown" if menu.closest_unknown(str(data.get("drink") or "")) else "unsure"
                out.unknown_drink = str(data.get("drink") or "") or None
        if out.intent == "order_category":
            if cat and menu.house_pick(cat):
                out.category = cat
            else:
                out.intent = "preference"
        prefs = data.get("preferences") or {}
        out.preferences = {k: v for k, v in prefs.items()
                           if k in ("taste", "avoid", "alcohol", "temperature") and v not in (None, "", [])}
        for k in ("taste", "avoid"):
            if isinstance(out.preferences.get(k), str):
                out.preferences[k] = [out.preferences[k]]
            if k in out.preferences:
                out.preferences[k] = [str(w).lower() for w in out.preferences[k]] or None
                if not out.preferences[k]:
                    del out.preferences[k]
        if out.category:
            out.preferences["category"] = out.category
        out.wants_other = bool(data.get("wants_other")) or rules.wants_other
        llm_complete = data.get("complete")
        out.complete = rules.complete and (llm_complete if isinstance(llm_complete, bool) else True) \
            and intent != "thinking"                            # either one hears an unfinished sentence -> wait
        out.remember = [str(f).strip() for f in (data.get("remember") or []) if isinstance(f, str)
                        and 0 < len(f.split()) <= 12][:2]
        out.occasion = data.get("occasion") if data.get("occasion") in ("celebration", "bad_day", "after_work") else "none"
        out.sentiment = data.get("speech_sentiment") if data.get("speech_sentiment") in ("positive", "neutral", "negative") \
            else rules.sentiment
        out.short = rules.short
        out.driving = rules.driving or (bool(data.get("driving")) and not re.search(
            r"driv(ing|er'?s) (test|lesson|exam|licen[cs]e)", text.lower()))
        out.stated_mood = data.get("stated_mood") or rules.stated_mood
        ans = data.get("offtopic_answer")
        out.answer = ans.strip() if isinstance(ans, str) and 0 < len(ans.split()) <= 25 else None
        # Explicit exclusions from the customer's words survive an incomplete LLM interpretation.
        avoid = list(dict.fromkeys(list(out.preferences.get("avoid") or []) + list(rules.preferences.get("avoid") or [])))
        if avoid:
            out.preferences["avoid"] = avoid
            out.preferences["taste"] = [x for x in out.preferences.get("taste", []) if x not in avoid]
        if rules.preferences.get("alcohol") is False or out.driving:
            out.preferences["alcohol"] = False
        if rules.preferences.get("temperature"):
            out.preferences["temperature"] = rules.preferences["temperature"]
        if rules.category:
            out.category = rules.category
            out.preferences["category"] = rules.category
        if rules.intent == "order_unknown":
            out.intent, out.unknown_drink, out.drink = "order_unknown", rules.unknown_drink, None
        return out

    def _check_left(self) -> None:
        """No face for customer_left_s -> CustomerLeft. Voice-only customers (never seen) are not checked."""
        if not self.visit.face_seen:
            if self.perception.read().has_face:
                self.visit.face_seen = True
            return
        end = self.clock() + self.cfg.customer_left_s
        while not self.perception.read().has_face:
            if self.clock() >= end:
                raise CustomerLeft()
            self.sleep(self.TICK_S)

    # ================================================================ mood: fusion of face and words
    def _fuse(self, nlu: Optional[NLU]) -> bool:
        """Script fusion rule. Returns True on a face-words conflict (smile + clearly negative words)."""
        v = self.visit
        if not self.cfg.adaptive:
            return False
        face = self.perception.read()
        if face.has_face:
            v.face_seen = True
        fm = face.mood
        if fm == Mood.HAPPY:
            v.positive_signal = True
        if v.mood_corrected:                       # golden rule 4: the customer's words win for the session
            return False
        prev = v.mood
        s = nlu.sentiment if nlu is not None else "neutral"
        short = nlu.short if nlu is not None else True
        if nlu is not None and s == "positive":
            v.positive_signal = True
        conflict = False
        new = prev
        if s == "positive" and not short:
            new = fm if fm in (Mood.SAD, Mood.ANGRY) else Mood.HAPPY
            if fm in (Mood.SAD, Mood.ANGRY):
                v.cautious = True                  # accept the words, stay calm, no jokes
        elif s == "negative":
            if fm == Mood.HAPPY:
                conflict, v.cautious, new = True, True, Mood.NEUTRAL
            elif fm == Mood.ANGRY or prev == Mood.ANGRY:
                new = Mood.ANGRY
            else:
                new = Mood.SAD
        elif fm is not None:                       # neutral / short words: the face decides
            new = fm
        if prev in (Mood.SAD, Mood.ANGRY) and fm == Mood.HAPPY and s != "negative":
            new = Mood.NEUTRAL
            self._note_smile()
        if prev == Mood.HAPPY and new in (Mood.SAD, Mood.ANGRY):
            if v.last_was_joke:
                self._say_line(lines.MOOD_DROP_AFTER_JOKE)
            v.humour_off = True
        if new != prev:
            self._set_mood(new, "fusion")
        return conflict

    def _set_mood(self, mood: Optional[Mood], why: str) -> None:
        v = self.visit
        if v.mood_corrected and why != "correction":
            return
        if mood != v.mood:
            self.log.log_event("mood", f"{v.mood.value if v.mood else 'unsure'}->{mood.value if mood else 'unsure'}",
                               why=why)
        v.mood = mood

    def _note_smile(self) -> None:
        v = self.visit
        if not v.smile_noted:
            v.smile_noted, v.light_humour = True, True
            self._say_line(lines.SMILE_AFTER_SAD, gesture=G("Smile", 0.6))
            self.log.log_event("strategy", "notice_smile")

    def _check_smile_after_low_mood(self) -> None:
        v = self.visit
        if self.cfg.adaptive and v.mood in (Mood.SAD, Mood.ANGRY) and self.perception.read().mood == Mood.HAPPY:
            self._note_smile()
            self._set_mood(Mood.NEUTRAL, "smile")

    # ================================================================ humour
    def _joke_slot(self, state: str) -> None:
        v = self.visit
        if self.cfg.adaptive:
            if v.jokes >= self.cfg.max_jokes or v.joke_missed_in == state or v.humour_off or v.cautious:
                return
            if v.light_humour:
                styles = (PUNS, SELF_IRONY)
            else:
                styles = tuple(st for st in policy_for(v.mood, True).humour_styles
                               if st != TEASING or self._teasing_ok())
            if not styles:
                return
            style = self.bandit.pick(styles)
        else:
            if v.jokes >= 1:
                return
            style = self.rng.choice((PUNS, SELF_IRONY, TEASING, ABSURD))
        joke, source = self._make_joke(style)
        v.jokes_used.add(joke)
        v.jokes += 1
        self._gesture(G("Wink") if style in (TEASING, SELF_IRONY) and self.cfg.adaptive else G("Smile", 0.6))
        self._say(joke, source=source, rate=self._rate())
        v.last_was_joke = True
        self.log.log_event("strategy", f"joke:{style}")
        reward = self._wait_for_smile(self.cfg.joke_smile_window_s)
        self.bandit.update(style, reward)
        self.log.log_event("joke_reward", reward, style=style)
        if reward:
            v.positive_signal = True
            self._say(JOKE_LANDED)
        else:
            v.joke_missed_in = state
            self._say(JOKE_MISSED)

    def _make_joke(self, style: str):
        """The bandit picked the style; with cfg.llm_jokes the LLM writes a fresh joke in it. Fallback: humour.py."""
        v = self.visit
        fixed = self.bandit.joke(style, v.jokes_used)
        if not (self.cfg.llm_jokes and self.cfg.llm_enabled and self.phraser is not None
                and hasattr(self.phraser, "joke")):
            return fixed, "seed"
        served = v.drinks[-1] if v.drinks else None
        req = {"style": style, "mood": self._mood_key(), "drink": served, "memory": self._memory_notes(),
               "used": sorted(v.jokes_used)}
        data, reason = self.phraser.joke(req, timeout_s=self.cfg.llm_timeout_s)
        j = self._clean_reply(data.get("joke")) if data else None
        if isinstance(j, str) and j.strip() and len(j.split()) <= 35 and not j.rstrip().endswith("?") \
                and self._names_in(j) <= {served} and j.strip() not in v.jokes_used:
            return j.strip(), "llm"
        self.log.log_event("fallback", reason if data is None else "invalid_output", state=self.state)
        return fixed, "seed"

    def _wait_for_smile(self, window_s: float) -> int:
        end = self.clock() + window_s
        while self.clock() < end:
            if self.perception.read().label == "happy":
                return 1
            self.sleep(self.TICK_S)
        return 0

    def _teasing_ok(self) -> bool:
        v = self.visit
        if not self.cfg.adaptive or v.cautious or v.humour_off:
            return False
        return v.mood == Mood.HAPPY or (v.mood == Mood.NEUTRAL and v.positive_signal)

    # ================================================================ small helpers
    def _mood_key(self) -> str:
        if not self.cfg.adaptive or self.visit.mood is None:
            return "neutral"
        return self.visit.mood.value

    def _rec_mood(self) -> Optional[Mood]:
        return self.visit.mood if self.cfg.adaptive else None

    def _rate(self) -> float:
        return policy_for(self.visit.mood, self.cfg.adaptive).speech_rate

    def _mood_gesture(self) -> Optional[G]:
        return {"happy": G("BigSmile", 0.7), "neutral": G("Smile", 0.6), "surprise": G("BrowRaise", 0.6),
                "sad": G("Nod", 0.4, 1.5), "angry": G("Nod", 0.4, 1.4)}[self._mood_key()] \
            if self.cfg.adaptive else G("Smile", 0.5)

    def _alcohol_ok(self) -> bool:
        """May Arthur SUGGEST an alcoholic drink? (golden rule 8: at most two suggestion turns per visit)"""
        return self._alcohol_allowed() and self.visit.alcohol_suggestions < 2

    def _alcohol_allowed(self) -> bool:
        """May Arthur SERVE one the guest asked for or said yes to? Only driving / "no alcohol" stop that."""
        v = self.visit
        return not v.driving and v.prefs.get("alcohol") is not False

    def _count_alcohol(self, drinks) -> None:
        """One suggestion turn that names alcoholic drinks counts once (golden rule 8: at most two per visit)."""
        if any(d.alcohol for d in drinks):
            self.visit.alcohol_suggestions += 1
            self.log.log_event("alcohol_suggestion", self.visit.alcohol_suggestions)

    def _three_options(self) -> str:
        excluded = set(self.visit.drinks + self.visit.declined)
        ds = [d for d in menu.three_for(self._rec_mood(), self._alcohol_ok(), self.visit.prefs)
              if d.name not in excluded]
        for extra in (menu.role("water"), menu.MENU["Sparkling Water"], menu.MENU["Cola"]):
            if len(ds) < 3 and extra not in ds and extra.name not in excluded and menu.matches(
                    extra, self.visit.prefs, self._alcohol_ok()):
                ds.append(extra)
        while len(ds) < 3:
            extra = menu.recommend(self._rec_mood(), self.visit.prefs,
                                   exclude=excluded | {d.name for d in ds},
                                   alcohol_ok=self._alcohol_ok(), adaptive=self.cfg.adaptive)
            if extra is None:
                break
            ds.append(extra)
        self._count_alcohol(ds)
        if len(ds) < 3:
            return ("I can offer " + " or ".join(d.name for d in ds) + ". Which would you like?") if ds else (
                lines.NO_MATCH + " Would you like a different option?")
        return lines.THREE_OPTIONS.format(a=ds[0].name, an=ds[0].serve_note, b=ds[1].name, bn=ds[1].serve_note,
                                          c=ds[2].name, cn=ds[2].serve_note)

    def _options_line(self) -> str:
        return lines.OPTIONS_FALLBACK

    def _backchannel(self) -> None:
        g = backchannel(self.visit.mood, self.cfg.adaptive, self.rng)
        if g:
            self._gesture(g)

    def _pause(self, seconds: float) -> None:
        end = self.clock() + seconds
        while self.clock() < end:
            self._check_left()
            self.sleep(self.TICK_S)

    def _llm_speaks(self, stage: str) -> bool:
        """Julian's plan: the LLM words lines in S1, S2, S4, S6, S7 (cfg.llm_states) and the turn-taking check."""
        return (self.phraser is not None and self.cfg.llm_enabled and self.cfg.llm_rephrase
                and hasattr(self.phraser, "rephrase")
                and (stage in self.cfg.llm_states or stage == "turn_taking"))

    def _say_line(self, seed: str, gesture: Optional[G] = None, guide: Optional[str] = None) -> None:
        """Say a scripted line; in an LLM state the LLM may reword it (same intent, drink facts and memory
        as context), else / on any problem the seed is used. guide: "S4" for recommendations wherever they
        are made, "turn_taking" for "is that everything?"."""
        if gesture is not None:
            self._gesture(gesture)
        seed = re.sub(r"\b([Aa]) (?=[AEIOU])", r"\1n ", seed)   # "a Aperol Spritz" -> "an Aperol Spritz"
        text, source = seed, "seed"
        stage = guide or self.state
        if self._llm_speaks(stage) and len(seed.split()) >= 3:
            names = self._names_in(seed)
            extra = set()
            if stage in ("S6", "S7"):                           # "How's the Mojito?" / the goodbye may name it
                extra = set(self.visit.drinks)
            elif stage == "turn_taking":                        # "A Mojito... or still deciding?"
                last = next((t["text"] for t in reversed(self.visit.history) if t["role"] == "customer"), "")
                extra = {d.name for d in [menu.find(last)] if d}
            req = {"state": self.state, "guide": stage, "seed": seed, "mood": self._mood_key(),
                   "humour_allowed": bool(policy_for(self.visit.mood, self.cfg.adaptive).humour_styles)
                   and not self.visit.cautious and not self.visit.humour_off,
                   "memory": self._memory_notes(),
                   "facts": [menu.MENU[n].to_fact() for n in sorted(names | extra)],
                   "history": self.visit.history[-self.cfg.history_turns:]}
            data, reason = self.phraser.rephrase(req, timeout_s=self.cfg.llm_timeout_s)
            reply = self._clean_reply(data.get("reply")) if data else None
            if self._valid_rephrase(seed, reply, extra):
                text, source = reply.strip(), "llm"
            else:
                self.log.log_event("fallback", reason if data is None else "invalid_output", state=self.state)
        self.visit.last_was_joke = False
        self._say(text, source=source, rate=self._rate())

    @staticmethod
    def _clean_reply(reply):
        """Only the spoken words: drop stage directions ("*smiles*", "[Nod]") and a leaked gesture name
        ("--Thoughtful Take care ..."), which Furhat would read out loud."""
        if not isinstance(reply, str):
            return reply
        r = re.sub(r"\*[^*]*\*|\[[^\]]*\]|\((?:%s)\)" % "|".join(ARTHUR_LIBRARY), " ", reply)
        r = re.sub(r"^[^\w\"']+", "", r.strip())
        head = r.split(" ", 1)
        if len(head) == 2 and head[0].strip(":,.-") in ARTHUR_LIBRARY and head[1][:1].isupper():
            r = head[1]
        return re.sub(r"\s{2,}", " ", r).strip()

    @staticmethod
    def _names_in(text: str) -> set:
        """Menu drinks named in a text, longest name first ("Virgin Mojito" is not also a "Mojito")."""
        found, rest = set(), text or ""
        for name in sorted(menu.MENU, key=len, reverse=True):
            pattern = rf"(?<![\w']){re.escape(name)}(?![\w'])"
            if re.search(pattern, rest, re.I):                  # "water" = "Water"
                found.add(name)
                rest = re.sub(pattern, " ", rest, flags=re.I)
        return found

    @classmethod
    def _valid_rephrase(cls, seed: str, reply, extra=()) -> bool:
        if not isinstance(reply, str) or not reply.strip():
            return False
        if len(reply.split()) > max(45, int(len(seed.split()) * 1.6)):
            return False
        if seed.rstrip().endswith("?") and not reply.rstrip().endswith("?"):
            return False                          # keep the question at the end
        if ("?" in seed) != ("?" in reply):
            return False                          # ... and add none ("Great choice. Ready to pour?" before serving)
        names_seed, names_reply = cls._names_in(seed), cls._names_in(reply)
        # no drink dropped, no new drink added (extra: drinks the line may mention, e.g. the one they had)
        return names_seed <= names_reply <= names_seed | set(extra)

    def _memory_notes(self) -> List[str]:
        """What Arthur knows about the guest this visit, for every LLM call (forgotten after the visit)."""
        v, p = self.visit, self.visit.prefs
        notes = list(v.memory)
        if p.get("taste"):
            notes.append("wants something " + " and ".join(p["taste"]))
        if p.get("avoid"):
            notes.append("does not want anything " + " or ".join(p["avoid"]))
        if p.get("alcohol") is False:
            notes.append("wants no alcohol")
        if v.driving:
            notes.append("is driving")
        if p.get("temperature"):
            notes.append(f"wants something {p['temperature']}")
        if p.get("category"):
            notes.append(f"asked for a {p['category']}")
        occasion = {"celebration": "is celebrating", "bad_day": "is having a bad day",
                    "after_work": "just came from work"}.get(v.occasion)
        if occasion:
            notes.append(occasion)
        if v.drinks:
            notes.append("already had: " + ", ".join(v.drinks))
        if v.declined:
            notes.append("said no to: " + ", ".join(v.declined))
        return notes

    # ------------------------------------------------------------ global: customer leaves
    def wait_until_customer_leaves(self, until: Optional[float] = None, say_goodbye: bool = True) -> None:
        """No face for customer_left_s seconds -> (short goodbye,) back to S0.
        After a farewell Arthur waits silently, at most cfg.after_farewell_max_s."""
        gone_since = None
        start = self.clock()
        limit = self.cfg.customer_left_s if say_goodbye else 2.0
        while True:
            now = self.clock()
            if self._should_stop(until):
                return
            if not say_goodbye and now - start >= self.cfg.after_farewell_max_s:
                self.state = "S0"
                return
            if self.perception.read().has_face:
                gone_since = None
            else:
                gone_since = gone_since if gone_since is not None else now
                if now - gone_since >= limit:
                    if say_goodbye:
                        self._say(lines.CUSTOMER_LEFT)
                        self.log.log_event("customer_left", round(now - gone_since, 1))
                        self._goto("S0")
                    else:
                        self.state = "S0"
                    return
            self.sleep(self.TICK_S)
