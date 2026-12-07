"""Arthur's dialogue state machine (S0-S7 + global handlers).

The script leads: this class decides the state, the allowed humour and the
allowed actions. The phraser (LLM) only words the reply.

Implemented so far: S0 Wait, S1 Greeting, "customer leaves" handler.
"""
import random
import time
from dataclasses import dataclass, field
from typing import List, Optional

from . import lines
from .config import Config
from .events import EventLog
from .gestures import BASELINE_STYLE, G, is_allowed, pick_idle, style_for
from .moods import CONFIDENT, NO_FACE, UNCLEAR, Mood, Reading, policy_for


@dataclass
class Visit:
    """Everything Arthur knows about the current customer. Nothing is saved after the visit."""
    label_at_start: str = NO_FACE          # what the module said when the visit started
    mood: Optional[Mood] = None            # mood Arthur acts on (None = unsure -> neutral)
    mood_corrected: bool = False           # golden rule 4: customer's words override the face
    greeting_style: str = ""
    open_question: str = ""                # question Arthur ended his last turn with
    history: List[dict] = field(default_factory=list)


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

    def _say(self, text: str, source: str = "seed", rate: float = 1.0) -> None:
        self.robot.say(text, rate=rate)
        self.log.log_event("say", text, source=source, state=self.state)
        self.visit.history.append({"role": "arthur", "text": text})

    # ------------------------------------------------------------ main loop
    def run(self, max_visits: Optional[int] = None, until: Optional[float] = None) -> None:
        visits = 0
        while max_visits is None or visits < max_visits:
            if self._should_stop(until):
                return
            if self.state == "S0":
                nxt = self.s0_wait(until=until)
                if nxt is None:
                    return
            elif self.state == "S1":
                self.s1_greeting()
            else:
                # S2-S7 are the next iteration. Until then: wait until the customer leaves.
                self.wait_until_customer_leaves(until=until)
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
                    self.robot.gesture(g)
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
            w, q, g = result.get("welcome"), result.get("question"), result.get("gesture") or None
            ok = (isinstance(w, str) and isinstance(q, str) and w.strip() and q.strip().endswith("?")
                  and len((w + " " + q).split()) <= 40 and (g is None or is_allowed(g)))
            if ok:
                return w.strip(), q.strip(), g, "llm"
            reason = "invalid_output"
        self.log.log_event("fallback", reason, state="S1")
        return welcome, question, None, "seed"

    # ------------------------------------------------------------ global: customer leaves
    def wait_until_customer_leaves(self, until: Optional[float] = None) -> None:
        """No face for customer_left_s seconds -> short goodbye, back to S0."""
        gone_since = None
        while True:
            now = self.clock()
            if self._should_stop(until):
                return
            if self.perception.read().has_face:
                gone_since = None
            else:
                gone_since = gone_since if gone_since is not None else now
                if now - gone_since >= self.cfg.customer_left_s:
                    self._say(lines.CUSTOMER_LEFT)
                    self.log.log_event("customer_left", round(now - gone_since, 1))
                    self._goto("S0")
                    return
            self.sleep(self.TICK_S)
