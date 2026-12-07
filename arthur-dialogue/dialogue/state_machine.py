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
from .gestures import G, pick_idle
from .moods import NO_FACE, Mood, Reading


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

    # ------------------------------------------------------------ helpers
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
            if until is not None and self.clock() >= until:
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
                if until is not None and now >= until:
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
        j = self.cfg.idle_gesture_jitter_s
        return self.cfg.idle_gesture_every_s + self.rng.uniform(-j, j)

    # ------------------------------------------------------------ S1 Greeting
    def s1_greeting(self) -> str:
        """Placeholder until the next commit."""
        return self._goto("S2")

    # ------------------------------------------------------------ global: customer leaves
    def wait_until_customer_leaves(self, until: Optional[float] = None) -> None:
        """No face for customer_left_s seconds -> short goodbye, back to S0."""
        gone_since = None
        while True:
            now = self.clock()
            if until is not None and now >= until:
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
