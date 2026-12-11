import random

from dialogue.config import Config
from dialogue.events import EventLog
from dialogue.perception import TimelinePerception
from dialogue.robot import ConsoleRobot
from dialogue.state_machine import Arthur


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, dt):
        self.now += dt


class ScriptedRobot(ConsoleRobot):
    """Console robot whose voice activity and customer answers follow a timeline."""

    def __init__(self, clock, voice_at=(), answers=()):
        super().__init__(listen_fn=self._answer, out=lambda *_: None)
        self.clock = clock
        self.voice_at = sorted(voice_at)
        self.answers = list(answers)

    def voice_detected(self):
        while self.voice_at and self.voice_at[0] <= self.clock():
            self.voice_at.pop(0)
            return True
        return False

    def _answer(self, timeout):
        """Answers can be text, or (seconds_to_wait, text) so the face timeline can move on."""
        if not self.answers:
            self.clock.now += timeout          # nobody speaks: the listen call times out
            return ""
        a = self.answers.pop(0)
        if isinstance(a, tuple):
            self.clock.now += a[0]
            a = a[1]
        if a == "<murmur>":                    # someone talked, but no words came through
            self.last_listen_had_voice = True
            self.clock.now += 2.0
            return ""
        self.last_listen_had_voice = bool(a)
        self.clock.now += 1.0 if a else timeout   # the customer talks for a moment / stays silent
        return a


def make(timeline, voice_at=(), answers=(), adaptive=True, seed=1, **cfg):
    clock = FakeClock()
    robot = ScriptedRobot(clock, voice_at, answers)
    perception = TimelinePerception(clock, timeline)
    log = EventLog(adaptive=adaptive, log_dir=None, clock=clock)
    arthur = Arthur(robot, perception, log, Config(adaptive=adaptive, **cfg),
                    clock=clock, sleep=clock.sleep, rng=random.Random(seed))
    return arthur, robot, log, clock
