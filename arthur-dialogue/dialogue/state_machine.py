"""Arthur's dialogue state machine (S0-S7 + global handlers).

The script leads: this class decides the state, the allowed humour and the
allowed actions. The phraser (LLM) only words the reply.

States: S0 Wait, S1 Greeting, S2 Check-in, S3 Order, S4 Recommend, S5 Serve,
S6 Check-back, S7 Farewell. Global handlers run inside every customer turn
(get_answer) and return to the state they interrupted.

With Gemini, S4 is a talk the LLM leads (prompts/S4_recommend.md): it picks the drink from a list this
class filters first (_s4_lists) and every answer is checked (_s4_check). S3 has no LLM: a drink from the
menu is poured at once, everything else goes to S4. Without the LLM, the scripted rules run S3-S6.
"""
import random
import re
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from . import lines, menu, sounds
from .config import Config
from .events import EventLog
from .gestures import ARTHUR_LIBRARY, G, backchannel, pick_idle, pick_look, style_for
from .humour import JOKE_LANDED, JOKE_MISSED, HumourBandit
from .moods import ABSURD, CONFIDENT, NO_FACE, PUNS, SELF_IRONY, TEASING, Mood, Reading, policy_for
from .nlu import LAUGH, NLU, RuleNLU, laugh_only
from .offscript import FORCE, STEER, OffScriptTracker


class CustomerLeft(Exception):
    """No face for customer_left_s seconds."""


class VisitEnded(Exception):
    """Goodbye, safety text or polite end: the visit is over, Arthur already said the last line."""


@dataclass
class Visit:
    """Everything Arthur knows about the current customer. Nothing is saved after the visit."""
    label_at_start: str = NO_FACE          # what the module said when the guest stepped in (S0 -> S1)
    mood: Optional[Mood] = None            # mood Arthur acts on (None = unsure -> neutral)
    start_mood: Optional[Mood] = None      # mood fixed in S1 after "How are you?" (face + words)
    s1_answer: Optional[NLU] = None        # the answer to "How are you?" (S2 reacts to it)
    s1_face: str = NO_FACE                 # face label right after that answer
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
    s4_mode: str = "order"                 # LLM talk in S4: order (S2/S3) | upsell | replace | another (S6)
    s4_kind: str = ""                      # upsell style (happy / neutral_smile / surprise)
    s4_input: Optional[NLU] = None         # what the guest said before S4 started (handled in the first S4 turn)
    s4_turns: int = 0                      # LLM turns in this S4 talk (cap: cfg.s4_max_turns)
    s4_asked: bool = False                 # Arthur asked something in S4 and waits for the answer
    s4_lead: str = ""                      # kind words the first S4 line starts with (sad / angry guest ordering in S1)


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
        self._last_look: Optional[str] = None
        self._last_tune: str = ""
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
        """Wait for a face, and look alive meanwhile: about every 6 s Arthur looks around the bar or makes a
        small expression, and about every 25 s he whistles a short tune (only while nobody is in view).

        Voice but no face -> politely ask the person to step into the frame (not while he whistles: the
        microphone hears his own speaker). If they keep talking off-camera after two prompts, greet anyway.
        """
        cfg = self.cfg
        self.visit = Visit()
        self.robot.start_voice_watch()
        start = self.clock()
        next_idle = start + min(2.0, self._idle_interval())
        next_whistle = start + cfg.whistle_first_s
        whistling_until = mute_until = -1e9
        watch_paused = False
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
                        if now < whistling_until:
                            self.robot.stop_sound()
                        self.visit.label_at_start = reading.label
                        return self._goto("S1")
                else:
                    face_since = None

                voice = self.robot.voice_detected()
                if voice and now < mute_until:
                    voice = False                          # Arthur's own whistle in the microphone
                if voice and not reading.has_face:
                    if prompts >= 2 and now - last_prompt >= cfg.voice_no_face_cooldown_s / 2:
                        # still only a voice: greet without a face (Dan: no_face -> small talk)
                        self.log.log_event("voice_no_face", "greet_anyway")
                        self.visit.label_at_start = NO_FACE
                        return self._goto("S1")
                    if now - last_prompt >= cfg.voice_no_face_cooldown_s:
                        self.log.log_event("voice_no_face", f"prompt_{prompts + 1}")
                        if now < whistling_until:
                            self.robot.stop_sound()
                        self._gesture(G("BrowRaise", 0.6))
                        self._say(lines.STEP_INTO_FRAME[prompts % len(lines.STEP_INTO_FRAME)])
                        last_prompt = self.clock()
                        mute_until = last_prompt + cfg.whistle_mute_s   # his own voice in the microphone
                        self.robot.voice_detected()
                        prompts += 1
                        next_idle = self.clock() + self._idle_interval()
                        next_whistle = max(next_whistle, self.clock() + cfg.whistle_every_s)

                if cfg.whistle and now >= next_whistle and not reading.has_face and now - last_prompt >= 5.0:
                    self.robot.stop_voice_watch()          # no listening while his own speaker plays (Furhat)
                    watch_paused = True
                    secs = self._whistle()
                    whistling_until = now + secs
                    mute_until = whistling_until + cfg.whistle_mute_s
                    next_whistle = now + secs + self._interval(cfg.whistle_every_s, cfg.whistle_jitter_s)
                if watch_paused and now >= mute_until:
                    self.robot.start_voice_watch()         # the tune is over: listen for guests again
                    watch_paused = False

                if now >= next_idle:
                    self._idle_action(gesture_ok=now >= whistling_until)
                    next_idle = now + self._idle_interval()

                self.sleep(self.TICK_S)
        finally:
            self.robot.stop_voice_watch()

    def _idle_action(self, gesture_ok: bool = True) -> None:
        """Nobody there: look somewhere in the bar or make a small expression (only looks while whistling)."""
        look = getattr(self.robot, "look_at", None)
        if look is not None and (not gesture_ok or self.rng.random() < 0.5):
            name, (x, y, z) = pick_look(self.rng, self._last_look)
            self._last_look = name
            look(x, y, z, name)
            self.log.log_event("idle", f"look:{name}")
            return
        if not gesture_ok:
            return
        g = pick_idle(self.rng, self._last_idle)
        self._last_idle = g.name
        self.robot.gesture(g, idle=True)
        self.log.log_event("idle", g.name)

    def _whistle(self) -> float:
        """Whistle a short tune; returns how long it plays (0 if this robot cannot play sounds)."""
        play = getattr(self.robot, "play_sound", None)
        if play is None:
            return 0.0
        name, pcm, secs = sounds.whistle(self.rng, self._last_tune)
        if play(pcm, sounds.RATE, name) is False:
            self.cfg.whistle = False                  # e.g. an old Furhat without audio streaming: stop trying
            self.log.log_event("whistle", "unavailable")
            return 0.0
        self._last_tune = name
        self.log.log_event("whistle", name, seconds=round(secs, 1))
        return secs

    def _idle_interval(self) -> float:
        return self._interval(self.cfg.idle_gesture_every_s, self.cfg.idle_gesture_jitter_s)

    def _interval(self, every: float, jitter: float) -> float:
        j = min(jitter, 0.5 * every)
        return every + self.rng.uniform(-j, j)

    # ------------------------------------------------------------ S1 Greeting
    def s1_greeting(self) -> str:
        """A short hello with the transparency line (golden rule 3), then "How are you?" as its own turn.
        The mood is NOT taken at the door: only after the guest answered, the face (right after the answer)
        is fused with their words (_start_mood). Then:

        order in the answer   -> served / recommended right away (S3 rules or the S4 talk)
        sad / angry           -> skip S2: one calm line + the order question -> S3
        happy / neutral / surprise / unsure / baseline -> S2 joke loop
        no answer at all      -> the order question -> S3
        """
        cfg, v = self.cfg, self.visit
        self.robot.attend_user()
        no_face = v.label_at_start == NO_FACE
        hello = self.rng.choice(lines.GREETING_SHORT)
        self.log.log_event("strategy", "greeting:short")
        self._gesture(G("Smile", 0.6))
        self._say(f"{hello} {lines.transparency_for(v.label_at_start)}")          # fixed: short, no LLM
        question = self.rng.choice(lines.HOW_ARE_YOU)
        self._gesture(G("BrowRaise", 0.5))
        self._say(question)
        v.greeting_style, v.open_question = "short", question

        nlu = self.get_answer("S1", question)
        answered = nlu.intent != "forced" and bool(nlu.text.strip())
        reading = self._read_mood(cfg.mood_wait_s)                  # the face once they have answered
        self.log.log_event("perception", reading.label, margin=reading.margin, used=cfg.adaptive)
        if cfg.adaptive and not v.mood_corrected:
            self._set_mood(self._start_mood(reading, nlu if answered else None), "s1")
        v.start_mood = v.mood if cfg.adaptive else None
        if reading.has_face:
            v.face_seen = True
        v.s1_answer, v.s1_face = (nlu if answered else None), reading.label
        if nlu.occasion != "none" and v.occasion == "none":
            v.occasion = nlu.occasion
        for g in self._mood_gestures(v.mood, reading.label, no_face):
            self._gesture(g)

        low = cfg.adaptive and v.mood in (Mood.SAD, Mood.ANGRY)
        if answered and self._is_order(nlu):                        # "Good, a Mojito please!"
            ack = self._low_ack(nlu) if low else ""
            talk = self._s4_llm_available() and not (nlu.drink and nlu.intent in ("order", "preference", "accept"))
            if ack and not talk:
                self._say_line(ack)                                 # rules / a drink poured at once: say it first
            nxt = self._route_order(nlu)
            if ack and talk and nxt == "S4":
                v.s4_lead = ack                                     # the LLM starts its first S4 line with it
            return nxt
        if not answered:
            return self._to_order("", strategy="skip_s2:no_answer")
        if low:
            self._answer_back(nlu)
            return self._to_order(self._low_ack(nlu), strategy=f"skip_s2:{v.mood.value}")
        return self._goto("S2")

    def _start_mood(self, face: Reading, nlu: Optional[NLU]) -> Optional[Mood]:
        """The mood Arthur acts on from now on: the face once the guest answered "How are you?", fused with
        their words (script fusion rule). Clear words beat an unsure face; a smile with bad news = conflict
        (cautious: no jokes, no teasing); "I'm great" with a sad face = the face, but cautious."""
        v = self.visit
        fm = face.mood
        if fm == Mood.HAPPY:
            v.positive_signal = True
        if nlu is None:
            return fm
        s = nlu.sentiment
        if s == "positive":
            v.positive_signal = True
            if nlu.short:
                return fm
            if fm in (Mood.SAD, Mood.ANGRY):
                v.cautious = True
                return fm
            return Mood.HAPPY
        if s == "negative":
            if fm == Mood.HAPPY:
                v.cautious = True
                self.log.log_event("strategy", "conflict")
                return Mood.NEUTRAL
            return Mood.ANGRY if fm == Mood.ANGRY else Mood.SAD
        return fm

    @staticmethod
    def _is_order(nlu: NLU) -> bool:
        """Does the answer to "How are you?" already order something (or ask for a recommendation)?"""
        if nlu.intent in ("order", "order_category", "order_unknown", "ask_menu", "whats_in"):
            return True
        if nlu.drink and nlu.intent in ("preference", "accept"):
            return True
        wishes = {k: val for k, val in (nlu.preferences or {}).items() if k != "category"}
        if nlu.intent == "preference" and wishes:
            return True
        return nlu.intent == "unsure" and bool(wishes or re.search(
            r"recommend|surprise me|you (choose|pick|decide)|what'?s good|best drink|something good", nlu.text.lower()))

    def _low_ack(self, nlu: NLU) -> str:
        """Sad or angry guest: one calm line (no joke), then the order question."""
        s = nlu.sentiment
        if self.visit.mood == Mood.ANGRY:
            return lines.S1_LOW["angry_vent" if s == "negative" else "angry_other"]
        if s == "negative":
            face_sad = self.visit.s1_face == "sad"
            return lines.S1_LOW["sad_talk" if face_sad else "low_words"]
        if nlu.short or s == "positive":
            return lines.S1_LOW["sad_fine"]                         # "I'm fine, really." with a sad face (T09)
        return lines.S1_LOW["sad_other"]

    def _answer_back(self, nlu: Optional[NLU]) -> None:
        """ "Good, and you?" -> a short fixed answer first, said on its own: inside a line the LLM rewords,
        the LLM dropped it (real Gemini run, 2026-12-10)."""
        if nlu is not None and nlu.asked_back:
            self._say(lines.ASKED_BACK["happy" if self._mood_key() == "happy" else "default"], rate=self._rate())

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

    def _mood_gestures(self, mood: Optional[Mood], label: str, no_face: bool = False) -> List[G]:
        """Arthur's face once the mood is clear: mirrors a smile, concern for sad, steady for angry."""
        if not self.cfg.adaptive:
            return [G("Nod", 0.5)]
        if mood is None:
            return [] if no_face else [G("Nod", 0.4)]
        style = style_for(mood, True)
        if style.mirror:                       # happy, surprised, sad (concern)
            out = list(style.mirror)
            if mood == Mood.SAD:
                out.append(G("Nod", 0.4, 1.6))
            return out
        if mood == Mood.NEUTRAL:
            return [G("Smile", 0.6), G("Nod", 0.5)]
        return [G("Nod", 0.5, 1.4)]           # angry: steady, no smile

    # ================================================================ S2 Joke loop
    def s2_checkin(self) -> str:
        """Happy / neutral / surprise / unsure guests (sad and angry skipped S2 in S1): a few words on their
        answer, one joke in a style the mood allows (bandit), then up to joke_smile_window_s for the reaction:
        a smile (face) or a laugh / "good one" = landed. Then "I'll be here all night" or "Tough crowd" and
        the order question -> S3. An order in the reaction is handled at once. Baseline: the same loop with
        one random joke per visit. No joke allowed (cautious, humour off) -> the order question straight away."""
        v, cfg = self.visit, self.cfg
        nlu = v.s1_answer
        self._answer_back(nlu)
        ack = self._s2_ack(nlu)
        style = self._joke_style("S2") if cfg.s2_max_jokes > 0 else None
        if style is None:
            return self._to_order(ack, strategy="checkin:no_joke")
        self.log.log_event("strategy", "checkin:joke")
        if ack:
            self._say_line(ack, gesture=self._mood_gesture())
        landed = False
        for n in range(cfg.s2_max_jokes):
            if n:                                                   # s2_max_jokes = 2: one more if it landed
                style = self._joke_style("S2") if landed else None
                if style is None:
                    break
                self._say(lines.S2["one_more"])
            t0 = self._tell_joke(style)
            reaction = self.get_answer("S2", self._order_prompt(), wait=cfg.joke_smile_window_s, quiet=True)
            landed = self._joke_landed(reaction, t0)
            self._joke_reward(style, landed, "S2")
            if cfg.adaptive and reaction.intent != "laugh" and reaction.text.strip() and not reaction.short:
                self._fuse(reaction)                                # "Ha. Actually my day was awful."
            if self._is_order(reaction):
                return self._route_order(reaction)                  # "Haha. A Mojito, please."
            if v.humour_off:                                        # the mood dropped after the joke
                return self._to_order("", llm=False)
        return self._to_order(JOKE_LANDED if landed else JOKE_MISSED, llm=False)

    def _s2_ack(self, nlu: Optional[NLU]) -> str:
        """A few words on the answer to "How are you?" before the joke (the LLM may add a detail they said)."""
        if nlu is None:
            return ""
        s, adaptive, face = nlu.sentiment, self.cfg.adaptive, self.visit.s1_face
        if s == "negative":
            return lines.S2["conflict" if adaptive and face == "happy" else "negative"]
        if adaptive and face == "surprise" and s == "positive":
            return lines.S2["surprise"]
        if nlu.occasion == "celebration":
            return lines.S2["celebrate"]
        if s == "positive":
            if adaptive and face == "neutral" and not nlu.short:
                return lines.S2["positive_neutral_face"]
            return lines.S2["positive"]
        if nlu.short:
            return lines.S2["short"]
        return lines.S2["other"]

    def _joke_landed(self, reaction: NLU, since: float) -> bool:
        """A smile since the punchline, a laugh (or a murmur: no words, just sound), or "good one"."""
        if reaction.intent == "laugh" or LAUGH.search(reaction.text.lower()):
            return True
        if reaction.text.strip() and reaction.sentiment == "positive":
            return True
        if self._smiled_since(since):
            return True
        left = self.cfg.joke_smile_window_s - (self.clock() - since)
        if reaction.intent == "silence" and left > 0:
            return bool(self._wait_for_smile(left))
        return False

    def _smiled_since(self, since: float) -> bool:
        seen = getattr(self.perception, "seen_since", None)
        if callable(seen):
            try:
                if seen("happy", since):
                    return True
            except Exception:
                pass
        return self.perception.read().label == "happy"

    def _s4_from_wishes(self, nlu: NLU) -> str:
        return self._s4_enter("order", nlu) if self._s4_llm_available() else self._goto("S4")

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
            self._remember(fact, nlu.source)
        if nlu.occasion in ("celebration", "after_work") and v.occasion == "none":
            v.occasion = nlu.occasion                   # "A Mojito, it's my birthday" in S3 (rules, no LLM)

    def _remember(self, fact, source: str = "llm") -> None:
        """A fact about the guest for every later LLM call this visit (S2 -> S4 -> S6 -> S7), logged to check."""
        fact = str(fact or "").strip()
        if fact and fact not in self.visit.memory:
            self.visit.memory.append(fact)
            self.log.log_event("memory", fact, source=source, state=self.state)

    def _to_order(self, ack: str, suggest=(), strategy: Optional[str] = None, llm: bool = True) -> str:
        """Acknowledge, then ask the order question in the same turn -> S3. llm=False: fixed words (after a joke)."""
        if strategy:
            self.log.log_event("strategy", strategy)
        prompt = self._order_prompt()
        names = [n for n in suggest if menu.matches(menu.MENU[n], self.visit.prefs, self._alcohol_ok())]
        if names:
            prompt += " The " + " or the ".join(names) + " would fit"
            alt = menu.non_alcoholic(menu.MENU[names[0]])
            if all(menu.MENU[n].alcohol for n in names) and menu.matches(
                    alt, self.visit.prefs, alcohol_ok=False, check_category=False):
                prompt += f" - or the {alt.name} without alcohol"
            prompt += "."
            self._count_alcohol([menu.MENU[n] for n in names])
        text = f"{ack} {prompt}".strip()
        if llm:
            self._say_line(text)
        else:
            self._say(text, rate=self._rate())
        self.visit.prompted = True
        return self._goto("S3")

    # ================================================================ S3 Order
    def s3_order(self) -> str:
        if not self.visit.prompted:
            self._say_line(self._order_prompt())
        self.visit.prompted = False
        nlu = self.get_answer("S3", self._order_prompt(), options=self._options_line())
        return self._route_order(nlu)

    def _route_order(self, nlu: NLU, mode: str = "order") -> str:
        """A drink from the menu is poured at once (no LLM); anything else (a kind of drink, a drink we don't
        have, wishes, "what do you have?", "surprise me") goes to the LLM talk in S4.
        Without the LLM the scripted rules handle it (_handle_order)."""
        v = self.visit
        if not self._s4_llm_available():
            return self._handle_order(nlu)
        if (nlu.drink and nlu.intent in ("order", "preference", "accept")) or \
                (self.state == "S3" and nlu.intent in ("thinking", "decline")):
            self._s4_reset()
            v.s4_mode = mode
            return self._handle_order(nlu)          # pour (driving / "no alcohol" still checked there)
        return self._s4_enter(mode, None if nlu.intent == "forced" else nlu)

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
        """LLM talk (several turns, the LLM picks from the filtered list) or, without the LLM, the scripted rules."""
        if self._s4_llm_active():
            return self._s4_llm()
        return self._s4_rules()

    def _s4_rules(self) -> str:
        v = self.visit
        if v.pending is None:
            d = menu.recommend(self._rec_mood(), v.prefs, exclude=v.drinks + v.declined,
                               alcohol_ok=self._alcohol_ok(), adaptive=self.cfg.adaptive)
            return self._offer(d, self._recommend_line(d) if d else "", goto=False) or self.s4_recommend()
        nlu = self.get_answer("S4", f"Want a {v.pending}?", options=self._options_line())
        return self._s4_rules_answer(nlu)

    def _s4_rules_answer(self, nlu: NLU) -> str:
        """Scripted handling of the answer to a pending offer (also the fallback when the LLM fails)."""
        v = self.visit
        if v.pending is None:
            return self._handle_order(nlu)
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

    # ---------------------------------------------------------------- S4 talk led by the LLM
    def _s4_llm_available(self) -> bool:
        """Gemini runs the S4 talk (cfg.llm_s4). Without it (or a phraser without recommend) the rules do."""
        return (self.phraser is not None and self.cfg.llm_enabled and self.cfg.llm_s4
                and hasattr(self.phraser, "recommend"))

    def _s4_llm_active(self) -> bool:
        return self._s4_llm_available() and self.visit.s4_turns < self.cfg.s4_max_turns

    def _s4_reset(self) -> None:
        v = self.visit
        v.s4_mode, v.s4_kind, v.s4_input, v.s4_turns, v.s4_asked, v.s4_lead = "order", "", None, 0, False, ""

    def _s4_enter(self, mode: str, nlu: Optional[NLU], kind: str = "") -> str:
        """Start an LLM talk in S4. nlu: what the guest just said; the LLM answers it in the first S4 turn."""
        v = self.visit
        self._s4_reset()
        v.s4_mode, v.s4_kind, v.s4_input = mode, kind, nlu
        v.pending, v.pending_changes = None, {}
        return self._goto("S4")

    def _s4_llm(self) -> str:
        """One turn: listen (unless the guest's words came along into S4), the LLM decides and words the next
        step (recommend / explain / serve / ask / options / off_topic / nothing), the code checks it, then acts.
        Any problem -> the scripted rules take this turn and the talk goes on."""
        v = self.visit
        nlu, v.s4_input = v.s4_input, None
        if nlu is None and (v.pending or v.s4_asked):
            nlu = self.get_answer("S4", self._s4_question(), options=self._options_line(), llm_turn=True)
            if nlu.intent == "forced":
                return self._s4_forced()
        upsell_no = False
        if nlu is not None and v.pending and not nlu.drink and (nlu.intent == "decline" or nlu.wants_other):
            self._s4_declined(v.pending)                    # "No" / "something else": never offered again
            v.pending = None
            upsell_no = v.s4_mode == "upsell" and nlu.intent == "decline" and not nlu.wants_other and not nlu.category
        v.s4_turns += 1
        lists = self._s4_lists()
        data, reason = self.phraser.recommend(self._s4_request(nlu, lists), timeout_s=self.cfg.llm_timeout_s)
        lead, v.s4_lead = v.s4_lead, ""
        if isinstance(data, dict) and data.get("no_alcohol") is True and v.prefs.get("alcohol") is not False \
                and data.get("action") not in ("serve", "nothing") and nlu is not None and len(nlu.text.split()) >= 3:
            v.prefs["alcohol"] = False                      # "I'm on antibiotics": a hard limit from now on
            self.log.log_event("preference", "alcohol=False", source="llm")
            lists = self._s4_lists()
        act, why = self._s4_check(data, nlu, lists) if data is not None else (None, reason)
        if upsell_no and (act is None or act["action"] != "nothing"):
            self.log.log_event("fallback", "s4:upsell_no", state="S4")     # "No thanks" ends it: no second offer
            return self._s4_leave(lines.CHECKBACK_NO.get(v.s4_kind, lines.CHECKBACK_NO["neutral_smile"]))
        if act is not None and why:
            self.log.log_event("fallback", "s4:fixed_wording", state="S4", why=why)
        if act is None:
            self.log.log_event("fallback", f"s4:{reason if data is None else 'invalid_output'}", state="S4", why=why)
            return self._s4_fallback(nlu, lead)
        return self._s4_act(act, nlu, lists)

    def _s4_question(self) -> str:
        """The question Arthur's last line ended with (repeated after a rude remark or a mood correction)."""
        last = next((t["text"] for t in reversed(self.visit.history) if t["role"] == "arthur"), "")
        m = re.search(r"([^.!?]*\?)\s*$", last)
        q = m.group(1).strip() if m else ""
        if len(q.split()) >= 3:
            return q
        return f"Want the {self.visit.pending}?" if self.visit.pending else "What would you like?"

    def _arthur_since_guest(self) -> str:
        """What Arthur said since the guest's previous turn (the offer the guest is answering now)."""
        h, out = self.visit.history, []
        i = len(h) - 1
        while i >= 0 and h[i]["role"] == "customer":
            i -= 1
        while i >= 0 and h[i]["role"] == "arthur":
            out.append(h[i]["text"])
            i -= 1
        return " ".join(reversed(out))

    def _s4_lists(self) -> dict:
        """Which drinks the LLM may recommend (rec, best mood fit first) and serve (serve). The code decides:
        driving / "no alcohol" / two alcoholic suggestions per visit (golden rule 8), drinks the guest said no to
        or already had, and the guest's wishes (menu.matches). If nothing is left, wishes are relaxed one by one
        and the LLM is told to say so honestly (Chu's disclosure rule)."""
        v = self.visit
        excluded = set(v.drinks) | set(v.declined)
        serve = [d.name for d in menu.MENU.values() if not d.alcohol or self._alcohol_allowed()]
        prefs, notes = dict(v.prefs), []
        cands = [d for d in menu.MENU.values() if d.name not in excluded]
        rec = [d for d in cands if menu.matches(d, prefs, self._alcohol_ok())]
        relax = (("temperature", "Nothing on this menu is hot. Say so honestly before you recommend something."),
                 ("category", "No {value} can be recommended right now (see the tags). If the guest asked "
                              "for one, say so honestly, then recommend something else."),
                 ("avoid", "Every drink left is {value}. Say so honestly, then recommend the closest one."))
        for key, note in relax:
            if rec or not prefs.get(key):
                continue
            value = prefs.pop(key)
            notes.append(note.format(value=" or ".join(value) if isinstance(value, list) else value))
            rec = [d for d in cands if menu.matches(d, prefs, self._alcohol_ok())]
        if self._alcohol_allowed() and not self._alcohol_ok():
            notes.append("You already suggested alcohol twice: recommend only drinks without alcohol now.")
        fit = menu.mood_fit(self._rec_mood()) if self.cfg.adaptive else {"prefer": [], "avoid": []}

        def rank(d):
            pref = fit["prefer"].index(d.category) if d.category in fit["prefer"] else len(fit["prefer"])
            return d.category in fit["avoid"], pref
        rec.sort(key=rank)
        return {"rec": [d.name for d in rec], "serve": serve, "fit": fit, "notes": notes}

    def _s4_request(self, nlu: Optional[NLU], lists: dict) -> dict:
        v = self.visit
        last = v.drinks[-1] if v.drinks else "drink"
        situation = {
            "order": "The guest is choosing a drink.",
            "upsell": f"The guest is enjoying their {last}. Offer ONE more drink - easy to say no to, no pressure.",
            "replace": f"The guest does not like their {last}. Say sorry in a few words and recommend a "
                       f"different drink.",
            "another": "The guest wants another drink.",
        }[v.s4_mode]
        if v.s4_lead:
            situation += " Begin with a few kind words in your own voice, like: \"" + v.s4_lead + "\""
        fit = lists["fit"]
        mood_fit = ""
        if fit["prefer"]:
            mood_fit = "Kinds of drinks that fit this mood: " + ", ".join(fit["prefer"]) + "."
            if fit["avoid"]:
                mood_fit += " Rather not: " + ", ".join(fit["avoid"]) + "."
        notes = list(lists["notes"])
        if nlu is not None and nlu.unknown_drink:
            close = menu.closest_unknown(nlu.unknown_drink)
            notes.append(f'"{nlu.unknown_drink}" is not on the menu. Say so honestly'
                         + (f"; the closest is the {close[1].name}." if close else "."))
        rec, order = set(lists["rec"]), {n: i for i, n in enumerate(lists["rec"])}
        drinks = sorted(menu.MENU.values(), key=lambda d: (d.name not in rec, order.get(d.name, 0)))
        return {"situation": situation, "mood": self._mood_key(), "mood_fit": mood_fit,
                "memory": self._memory_notes(), "history": v.history[-self.cfg.history_turns:],
                "pending": v.pending, "guest": nlu.text if nlu is not None and nlu.text else
                "(nothing yet - you speak first)",
                "drinks": [self._s4_drink_line(d, lists) for d in drinks],
                "house": "; ".join(f"{c}: {n}" for c, n in menu.HOUSE.items()), "notes": notes}

    @staticmethod
    def _s4_drink_line(d: "menu.Drink", lists: dict) -> str:
        info = d.category + (", alcohol" if d.alcohol else ", no alcohol")
        if d.alcohol and d.non_alc:
            info += f"; alcohol-free: {d.non_alc}"
        if d.name not in lists["serve"]:
            tags = "[not now]"
        elif d.name in lists["rec"]:
            tags = "[recommend]" + (" [fits mood]" if d.category in lists["fit"]["prefer"] else
                                    " [not for this mood]" if d.category in lists["fit"]["avoid"] else "")
        else:
            tags = "[only if they ask]"
        return f"- {d.name} ({info}): {d.what.rstrip('.')}. Tastes: {', '.join(d.taste)}. {tags}"

    def _s4_check(self, data, nlu: Optional[NLU], lists: dict):
        """The LLM's turn is used only if it keeps the rules. Returns (turn, "") or (None, why not) -> the scripted
        fallback takes this turn; why goes into the log."""
        from .llm import S4_ACTIONS
        v = self.visit
        if not isinstance(data, dict) or data.get("action") not in S4_ACTIONS:
            return None, "action"
        action, say = data["action"], self._clean_reply(data.get("say"))
        if not isinstance(say, str) or not say.strip():
            say = ""
        if action != "recommend" and not say:
            return None, "empty"
        if action != "recommend" and len(say.split()) > (60 if action == "explain" else 40):
            return None, "too_long"
        say = re.sub(r"\b([Aa]) (?=[AEIOU])", r"\1n ", say.strip())
        raw = str(data.get("drink") or "").strip()
        d = menu.MENU.get(raw) or next((x for x in menu.MENU.values() if x.name.lower() == raw.lower()), None)
        guest = nlu.text if nlu is not None else ""
        guest_names = self._names_in(guest) | ({nlu.drink} if nlu is not None and nlu.drink else set())
        known = guest_names | ({v.pending} if v.pending else set()) | set(v.drinks)   # "enjoy your Mojito"
        said, asks = self._names_in(say), "?" in say
        own = ({d.name} | ({d.non_alc} if d.non_alc else set())) if d else set()
        if action in ("recommend", "explain", "serve") and not d:
            return None, f"unknown_drink:{raw}"
        fixed = ""
        if action == "recommend":
            if d.name not in lists["rec"]:
                return None, f"not_allowed:{d.name}"
            fixed = ("empty" if not say else "too_long" if len(say.split()) > 40 else
                     "drink_not_named" if not self._mentions(d, say) else
                     "other_drink:" + ",".join(sorted(said - known - own)) if not said <= known | own else "")
            if fixed:                                       # good pick, bad wording: keep the pick, fixed sentence
                say, said, asks = lines.S4_PLAIN.format(drink=d.name) + " " + lines.WANT_ONE, {d.name}, True
        elif action == "explain":
            if not said <= known | own:
                return None, "other_drink:" + ",".join(sorted(said - known - own))
        elif action == "serve":
            offered = self._names_in(self._arthur_since_guest())
            picked = d.name == v.pending or d.name in guest_names or (
                d.name in offered and nlu is not None and nlu.intent in ("accept", "order", "small_talk", "preference"))
            if nlu is not None and nlu.intent not in ("decline", "thinking") and not picked \
                    and d.name in lists["rec"]:
                # "A beer, please" -> the LLM poured the Weissbier at once: a good pick, but only a yes pours it.
                # Keep the pick as a recommendation in the fixed words (no description, Julian's rule).
                action, fixed = "recommend", "serve_without_yes"
                say, said, asks = lines.S4_PLAIN.format(drink=d.name) + " " + lines.WANT_ONE, {d.name}, True
            else:
                if nlu is None or nlu.intent in ("decline", "thinking") or not picked:
                    return None, "serve_without_yes"            # serve only what the guest really said yes to
                if d.name not in lists["serve"]:
                    return None, f"not_allowed:{d.name}"
                if not said <= {d.name} | known:
                    return None, "other_drink:" + ",".join(sorted(said - known - {d.name}))
                say = " ".join(x for x in re.split(r"(?<=[.!?])\s+", say) if not x.endswith("?")) or lines.ACCEPT_CALM
        elif action == "options":
            picks = said - known
            if not 1 <= len(said & set(lists["rec"])) <= 3 or not picks <= set(lists["rec"]):
                return None, "options"
        elif not said <= known:
            return None, "other_drink:" + ",".join(sorted(said - known))   # ask / off_topic / nothing: no new drink
        if action not in ("serve", "nothing") and not asks:  # the turn must end with a question
            if action == "ask":
                return None, "no_question"
            say += " " + {"recommend": lines.WANT_ONE, "explain": lines.WANT_ONE,
                          "options": "Which one sounds good?"}.get(action, self._s4_question())
        remember = [str(f).strip() for f in (data.get("remember") or []) if isinstance(f, str)
                    and 0 < len(f.split()) <= 12][:2]
        return {"action": action, "drink": d.name if d else None, "say": say, "remember": remember,
                "fixed": bool(fixed)}, fixed

    def _s4_act(self, act: dict, nlu: Optional[NLU], lists: dict) -> str:
        v = self.visit
        action, d, say = act["action"], menu.MENU.get(act["drink"] or ""), act["say"]
        for fact in act["remember"]:
            self._remember(fact, "llm")
        self._note("understood", f"S4 {action}" + (f": {d.name}" if d else "") + "  [llm]")
        if nlu is not None and self.offscript.on_turn("S4", on_script=action != "off_topic") == FORCE:
            return self._s4_give_up()                       # off-script twice: scripted options (T11)
        if action == "serve":
            return self._s4_serve(d, say)
        if action == "recommend":
            if v.pending and v.pending != d.name:
                self._s4_declined(v.pending)
            say = self._with_alcohol_free(d, say)
            self._count_alcohol([d])
            self._s4_say(say, gesture=self._mood_gesture(), source="seed" if act.get("fixed") else "llm")
            v.pending, v.recommended_once = d.name, True
            self.log.log_event("strategy", f"recommend:{d.name}")
            if v.s4_mode == "upsell":
                self.log.log_event("upsell", f"offered:{d.name}")
        elif action == "explain":
            v.explained = d.name
            if d.name in lists["serve"]:
                v.pending = d.name
            elif d.non_alc and d.non_alc in self._names_in(say):
                v.pending = d.non_alc                       # driving: the alcohol-free version is on offer
            self._s4_say(say)
        elif action == "options":
            self._count_alcohol([menu.MENU[n] for n in self._names_in(say) if n in menu.MENU])
            v.pending = None
            self._s4_say(say)
        elif action == "nothing":
            if v.pending:
                self._s4_declined(v.pending)
            self._s4_say(say)
            return self._s4_leave()
        else:                                               # ask, off_topic
            self._s4_say(say)
        v.s4_asked = True
        return self._goto("S4")

    def _s4_say(self, text: str, gesture: Optional[G] = None, source: str = "llm") -> None:
        if gesture is not None:
            self._gesture(gesture)
        self.visit.last_was_joke = False
        self._say(text, source=source, rate=self._rate())

    def _s4_serve(self, d: "menu.Drink", say: str) -> str:
        v = self.visit
        if d.name == v.pending:
            self.log.log_event("recommendation", "accepted")
            v.prefs.update(v.pending_changes)
        else:
            if v.pending:
                self._s4_declined(v.pending)            # "No, I'll take a Mojito"
            self.log.log_event("drink", f"ordered:{d.name}")
        if v.s4_mode == "upsell":
            self.log.log_event("upsell", "accepted")
        v.pending_changes = {}
        self._accept_overrides(d)
        self._s4_say(say, gesture=G("Nod", 0.5))
        v.order, v.pending, v.hesitations = d.name, None, 0
        self._s4_reset()
        return self._goto("S5")

    def _accept_overrides(self, d: "menu.Drink") -> None:
        """The guest picked this drink themselves: earlier wishes it breaks give way (S5 checks them again).
        Driving / "no alcohol" never give way - such a drink is not in the serve list at all."""
        p = self.visit.prefs
        if p.get("category") and not menu.matches_category(d, p["category"]):
            p.pop("category")
        if p.get("temperature") == "hot":
            p["temperature"] = "cold"
        if p.get("avoid"):
            p["avoid"] = [a for a in p["avoid"] if a not in d.taste]

    def _with_alcohol_free(self, d: "menu.Drink", say: str) -> str:
        """Golden rule 8: a drink with alcohol is always offered with its alcohol-free option (added by Arthur,
        put before the final question)."""
        alt = menu.non_alcoholic(d)
        if not d.alcohol or alt.name in self._names_in(say) or not menu.matches(
                alt, self.visit.prefs, alcohol_ok=False, check_category=False):
            return say
        addon = self._alcohol_free_addon(alt).strip()
        m = re.search(r"([^.!?]*\?)\s*$", say)
        if m and m.start() > 0:
            return f"{say[:m.start()].rstrip()} {addon} {m.group(1).strip()}"
        return f"{say} {addon[:-1]}?" if m else f"{say} {addon}"

    @staticmethod
    def _alcohol_free_addon(alt: "menu.Drink") -> str:
        """" Or the Virgin Hugo if ..." / " Or just water if ..." / " Or a Sprite if ..." (not "Or the Water")."""
        if alt.name in ("Water", "Sparkling Water"):
            return lines.NON_ALC_ADDON_PLAIN.format(drink="just " + alt.name.lower())
        if alt.category == "softdrink":
            return lines.NON_ALC_ADDON_PLAIN.format(drink="a " + alt.name)
        return lines.NON_ALC_ADDON.format(drink=alt.name)

    def _s4_declined(self, name: str) -> None:
        self.log.log_event("recommendation", "declined")
        if name not in self.visit.declined:
            self.visit.declined.append(name)

    def _s4_leave(self, line: Optional[str] = None) -> str:
        """The guest wants nothing (more). Upsell / replace / another -> farewell; while ordering -> S3, no pressure."""
        v = self.visit
        mode = v.s4_mode
        if line:
            self._say_line(line)
        v.pending = None
        self._s4_reset()
        if mode == "upsell":
            self.log.log_event("upsell", "declined")
        if mode != "order":
            return self._goto("S7")
        v.declines += 1
        v.prompted = True
        return self._goto("S3")

    def _s4_give_up(self) -> str:
        """Off-script twice: the scripted three options (back to S3), or no pressure after an upsell offer."""
        v = self.visit
        if v.s4_mode == "upsell":
            return self._s4_leave(lines.CHECKBACK_NO.get(v.s4_kind, lines.CHECKBACK_NO["neutral_smile"]))
        v.pending = None
        self._s4_reset()
        self._say_line(self._three_options())
        v.prompted = True
        return self._goto("S3")

    def _s4_forced(self) -> str:
        """No usable answer (silence, unclear, off-script) in the talk."""
        v = self.visit
        if v.s4_mode == "upsell":
            return self._s4_leave(lines.CHECKBACK_NO.get(v.s4_kind, lines.CHECKBACK_NO["neutral_smile"]))
        if v.pending:
            self._s4_reset()
            return self._s4_rules_answer(NLU(text="", intent="forced"))   # "just tell me when you know" -> S3
        return self._s4_give_up()

    def _s4_fallback(self, nlu: Optional[NLU], lead: str = "") -> str:
        """The LLM gave no usable answer: the scripted rules take this turn (the talk goes on).
        lead: kind words for a sad / angry guest who ordered in S1 - said first, so they are not lost."""
        v = self.visit
        if lead:
            self._say(lead, rate=self._rate())
        if nlu is None:                                     # Arthur speaks first
            if v.s4_mode == "upsell":
                offer = self._upsell_drink(self._upsell_seed(v.s4_kind))
                if offer is None:
                    return self._s4_leave()
                self.log.log_event("upsell", f"offered:{offer.name}")
                self._say_line(lines.CHECKBACK[v.s4_kind].format(drink=offer.name), gesture=self._mood_gesture())
                v.pending, v.s4_asked = offer.name, True
                return self._goto("S4")
            if v.s4_mode == "replace":
                d = menu.recommend(self._rec_mood(), v.prefs, exclude=v.drinks + v.declined,
                                   alcohol_ok=self._alcohol_ok(), adaptive=self.cfg.adaptive)
                return self._offer(d, lines.REPLACE.format(drink=d.name, what=d.what) if d else "")
            return self._s4_rules()
        r = self.offscript.on_turn("S4", on_script=nlu.intent != "off_topic")
        if r == FORCE:
            return self._s4_give_up()
        if nlu.intent == "off_topic":
            self._say(f"{nlu.answer or lines.OFFTOPIC_GENERIC} {self._s4_question()}")
            v.s4_asked = True
            return self._goto("S4")
        if v.s4_mode == "upsell" and v.pending:
            return self._upsell_answer(nlu, menu.MENU[v.pending], v.s4_kind)
        if nlu.intent == "decline" and not v.pending:       # said no to the offer (taken off the list already)
            if v.s4_mode != "order":
                return self._s4_leave()
            v.declines += 1
            if not nlu.wants_other and v.declines > 1:
                self._say_line(lines.DECLINE_TWICE)
                v.prompted = True
                self._s4_reset()
                return self._goto("S3")
            v.s4_asked = False
            return self._s4_rules()                         # "something else": the scripted next pick
        if v.pending:
            return self._s4_rules_answer(nlu)
        if nlu.drink or nlu.intent in ("order_category", "order_unknown", "whats_in", "ask_menu", "decline"):
            return self._handle_order(nlu)
        v.s4_asked = False
        return self._s4_rules()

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
                line += self._alcohol_free_addon(alt)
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
            return lines.PREFERENCE_MATCH.format(pref=pref[0].upper() + pref[1:], drink=d.name)   # no recipe unless asked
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
        started_low = self.cfg.adaptive and v.start_mood in (Mood.SAD, Mood.ANGRY)

        kind = None                                                 # upsell style, if one is allowed now
        if not self.cfg.adaptive:
            if can_upsell and not v.upsell_for:                     # baseline: always once, at check-back
                kind = "neutral_smile"
        elif can_upsell and not v.cautious and not v.humour_off and not started_low:
            if key == "happy":
                kind = "happy"
            elif key == "neutral" and v.positive_signal:
                kind = "neutral_smile"
            elif key == "surprise" and v.positive_signal:
                kind = "surprise"

        if kind is not None and self._s4_llm_available():           # the LLM makes the offer (S4 talk)
            v.upsell_for.append(last)
            return self._s4_enter("upsell", None, kind=kind)
        offer = self._upsell_drink(self._upsell_seed(kind)) if kind else None
        if offer is not None:
            v.upsell_for.append(last)
            self.log.log_event("upsell", f"offered:{offer.name}")
            self._say_line(lines.CHECKBACK[kind].format(drink=offer.name), gesture=self._mood_gesture())
            nlu = self.get_answer("S6", "Another one?")
            return self._upsell_answer(nlu, offer, kind)

        if key == "sad" or (started_low and v.start_mood == Mood.SAD):
            self._say_line(lines.CHECKBACK["sad"], gesture=G("Nod", 0.4, 1.5))
            nlu = self.get_answer("S6", "Can I bring you a glass of water?")
            if nlu.intent == "order_unknown":
                return self._route_order(nlu, mode="another")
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
                return self._route_order(nlu, mode="another")
            return self._goto("S7")
        self._say_line(lines.CHECKBACK["neutral"])
        nlu = self.get_answer("S6", "How's the drink?")
        self._keep_prefs(nlu)
        if nlu.drink or nlu.intent in ("order_category", "order_unknown"):
            return self._route_order(nlu, mode="another")
        if (nlu.wants_other or nlu.sentiment == "negative" and nlu.intent in ("decline", "preference")) \
                and len(v.drinks) < self.cfg.max_drinks:            # "too sweet, something else?" (bug 7)
            self.log.log_event("replacement", v.drinks[-1] if v.drinks else "-")
            if self._s4_llm_available():
                return self._s4_enter("replace", nlu)
            d = menu.recommend(self._rec_mood(), v.prefs, exclude=v.drinks + v.declined,
                               alcohol_ok=self._alcohol_ok(), adaptive=self.cfg.adaptive)
            return self._offer(d, lines.REPLACE.format(drink=d.name, what=d.what) if d else "")
        self._say_line(lines.HOW_IS_IT_POSITIVE if nlu.sentiment == "positive" or nlu.intent == "accept"
                       else lines.HOW_IS_IT_OTHER)
        return self._goto("S7")

    def _upsell_seed(self, kind: str) -> Optional["menu.Drink"]:
        """Scripted upsell drink (no LLM, or the LLM failed): happy -> mood pick, surprise / neutral -> roles."""
        if kind == "happy":
            return menu.recommend(Mood.HAPPY, self.visit.prefs, exclude=self.visit.drinks, alcohol_ok=self._alcohol_ok())
        return menu.role("upsell_surprise" if kind == "surprise" else "upsell_neutral")

    def _upsell_answer(self, nlu: NLU, offer: "menu.Drink", kind: str) -> str:
        """Scripted answer to an upsell offer."""
        v = self.visit
        self._keep_prefs(nlu)
        self._s4_reset()
        v.pending = None
        if nlu.intent == "whats_in":                               # "what's in it?" -> explain the offer first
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
        improved = (self.cfg.adaptive and v.start_mood in (Mood.SAD, Mood.ANGRY)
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
    def get_answer(self, state: str, question: str, options: Optional[str] = None, llm_turn: bool = False,
                   wait: Optional[float] = None, quiet: bool = False) -> NLU:
        """Listen for one on-script answer. Global handlers run here and then return to the step's question:
        silence, unclear speech, off-topic (max. two turns), rude, safety, goodbye, mood correction, driving.
        llm_turn: the S4 LLM talk reads this turn itself - rules only here (no second LLM call), an off-topic
        turn is passed on and the off-script count is left to the caller.
        quiet: the reaction to a joke (S2) - silence, a laugh or a murmur is an answer too (intent "silence" /
        "laugh"), no nudge and no "say that again". wait: how long to listen (default silence_s / think_silence_s)."""
        silences = unclear = murmurs = 0
        while True:
            timeout = wait or (self.cfg.think_silence_s if state in ("S3", "S4") else self.cfg.silence_s)
            text = self._listen(timeout)
            self._check_left()
            if quiet and not text.strip():
                voiced = getattr(self.robot, "last_listen_had_voice", False)
                self.log.log_event("reaction", "murmur" if voiced else "silence", state=state, **self._listen_info())
                return NLU(text="", intent="laugh" if voiced else "silence")
            if quiet and laugh_only(text):
                self.log.log_event("hear", text, state=state)
                self.visit.history.append({"role": "customer", "text": text})
                self._note("guest", text)
                self._note("understood", "laugh")
                return NLU(text=text, intent="laugh", sentiment="positive", short=True)
            if not text.strip():
                if getattr(self.robot, "last_listen_had_voice", False) and murmurs < 2:
                    murmurs += 1            # they were talking but no words came through: don't interrupt
                    self.log.log_event("murmur", murmurs, state=state)
                    continue
                self._note("guest", "(nothing heard)")
                silences += 1
                self.log.log_event("silence", silences, state=state, **self._listen_info())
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
            nlu = self.understand(text, state, question, llm=not llm_turn and not quiet)
            if not nlu.complete:            # "I'd like a ..." / "hmm": give them up to 3 s for the rest
                more = self._listen(self.cfg.continue_s)
                self._check_left()
                if more.strip():
                    self.log.log_event("hear", more, state=state, continued=True)
                    text = f"{text} {more}"
                    self.visit.history[-1]["text"] = text
                    self._note("guest", text)
                    nlu = self.understand(text, state, question, llm=not llm_turn and not quiet)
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
                if state == "S1":               # "I'm not sad, just tired" as the answer: Arthur misread nothing yet
                    nlu.intent = "small_talk"
                    return nlu
                self._say_line(f"{lines.CORRECTION} {question}")
                continue
            if nlu.intent == "off_topic" and llm_turn:
                return nlu                                      # the S4 talk answers it (LLM) and counts it
            if nlu.intent in ("off_topic", "sensitive", "about_arthur"):
                r = self.offscript.on_turn(state, on_script=False)
                answer = {"sensitive": lines.SENSITIVE, "about_arthur": lines.ABOUT_ARTHUR}.get(
                    nlu.intent, nlu.answer or lines.OFFTOPIC_GENERIC)
                if r == STEER:
                    self._say(f"{answer} {question}", source=nlu.source)
                    continue
                self._say_line(options or self._options_line())          # FORCE (T11)
                return NLU(text=text, intent="forced")
            if nlu.intent == "unclear" and quiet:
                return nlu                      # after a joke: no "say that again"
            if nlu.intent == "unclear":
                unclear += 1
                if unclear == 1:
                    self._say_line(lines.UNCLEAR_1)
                    continue
                self._say_line(options or self._options_line())          # T13
                if unclear >= 3:
                    return NLU(text=text, intent="forced")
                continue
            if not llm_turn:
                self.offscript.on_turn(state, on_script=True)
            return nlu

    def _listen(self, timeout: float) -> str:
        return self.robot.listen(timeout, end_speech_s=self.cfg.end_speech_s) or ""

    def _listen_info(self) -> dict:
        """Why Furhat's last listen ended (cause, seconds), for the silence events in the log."""
        info = getattr(self.robot, "last_listen", None)
        return {k: info[k] for k in ("cause", "secs") if k in info} if isinstance(info, dict) else {}

    def _silence_line(self, bank: dict, state: str) -> str:
        line = bank.get(state, bank["default"])
        return line.format(pending=self.visit.pending or "drink")

    def understand(self, text: str, state: str, question: str, llm: bool = True) -> NLU:
        """Gemini if available (script JSON contract) in cfg.llm_understand_states, else / on failure the
        rule-based NLU. S3 is rules only: a drink from the menu is poured, the rest goes to the S4 talk."""
        rules = self.nlu.understand(text, state, self.visit.pending)
        if not llm or state not in self.cfg.llm_understand_states or self.phraser is None \
                or not self.cfg.llm_enabled or not hasattr(self.phraser, "understand"):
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
        out.asked_back = rules.asked_back
        if rules.asked_back and out.intent in ("off_topic", "about_arthur", "unclear"):
            out.intent = "small_talk"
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
        """S5: a joke after serving, only if there was none yet this visit (the guest ordered in S1 and skipped
        the S2 joke loop) and the mood allows one; reward = a smile within joke_smile_window_s."""
        style = self._joke_style(state) if not self.visit.jokes else None
        if style is None:
            return
        self._tell_joke(style)
        reward = self._wait_for_smile(self.cfg.joke_smile_window_s)
        self._joke_reward(style, bool(reward), state)
        self._say(JOKE_LANDED if reward else JOKE_MISSED)

    def _joke_style(self, state: str) -> Optional[str]:
        """The joke style Arthur may use now, None = no joke. Adaptive: the bandit picks among the styles the
        mood allows; after a joke that missed ("Tough crowd") no more jokes this visit. Baseline: one joke per
        visit in a random style (same script for everyone)."""
        v = self.visit
        if self.cfg.adaptive:
            if v.jokes >= self.cfg.max_jokes or v.joke_missed_in or v.humour_off or v.cautious:
                return None
            if v.light_humour:
                styles = (PUNS, SELF_IRONY)
            else:
                styles = tuple(st for st in policy_for(v.mood, True).humour_styles
                               if st != TEASING or self._teasing_ok())
            return self.bandit.pick(styles) if styles else None
        if v.jokes >= 1:
            return None
        return self.rng.choice((PUNS, SELF_IRONY, TEASING, ABSURD))

    def _tell_joke(self, style: str) -> float:
        """Say one joke in this style; returns the time the punchline ended (the reaction window starts)."""
        v = self.visit
        joke, source = self._make_joke(style)
        v.jokes_used.add(joke)
        v.jokes += 1
        self._gesture(G("Wink") if style in (TEASING, SELF_IRONY) and self.cfg.adaptive else G("Smile", 0.6))
        self._say(joke, source=source, rate=self._rate())
        v.last_was_joke = True
        self.log.log_event("strategy", f"joke:{style}")
        return self.clock()

    def _joke_reward(self, style: str, landed: bool, state: str) -> None:
        v = self.visit
        self.bandit.update(style, int(landed))
        self.log.log_event("joke_reward", int(landed), style=style, state=state)
        if landed:
            v.positive_signal = True
        else:
            v.joke_missed_in = state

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
    def _order_prompt(self) -> str:
        key = self._mood_key()
        if key == "happy" and self.visit.occasion == "celebration":
            key = "celebrate"
        return lines.ORDER_PROMPT[key]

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
        """The LLM rewords scripted lines in S1, S2, S6, S7 (cfg.llm_states) and the turn-taking check there and
        in the S4 talk. S0 / S3 fixed, S5 hard-coded; S4 lines come from the S4 talk itself (_s4_llm)."""
        if self.phraser is None or not self.cfg.llm_enabled or not self.cfg.llm_rephrase \
                or not hasattr(self.phraser, "rephrase"):
            return False
        if stage == "turn_taking":
            return self.state in self.cfg.llm_states or (self.state == "S4" and self._s4_llm_active())
        return stage in self.cfg.llm_states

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
            if stage in ("S1", "S2") and isinstance(reply, str) and len(reply.split()) > len(seed.split()) + 10:
                reply = None                                    # S1 / S2 stay short (Julian: too much talking)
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
    def _mentions(cls, d: "menu.Drink", text: str) -> bool:
        """The text names this drink: exact name or an alias ("a smoky Lagavulin"), not inside another drink's name."""
        names = cls._names_in(text)
        if d.name in names:
            return True
        rest = text or ""
        for n in names:
            rest = re.sub(rf"(?<![\w']){re.escape(n)}(?![\w'])", " ", rest, flags=re.I)
        return any(re.search(rf"(?<![\w']){re.escape(a)}(?![\w'])", rest.lower()) for a in d.aliases)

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
