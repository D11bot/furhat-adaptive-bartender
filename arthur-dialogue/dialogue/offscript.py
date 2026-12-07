"""Off-script turns (Dan's point 2, teacher's comment).

The LLM answers an off-script turn briefly (one sentence) and ends with the
current step's question. Back on script within two turns -> "redirected".
Still off-script after two turns -> scripted options and the transition is
forced ("forced"). Redirection rate for the report = redirected / (redirected + forced).
"""
import json
from typing import Iterable

STEER, FORCE, REDIRECTED, ON_SCRIPT = "steer", "force", "redirected", "on_script"


class OffScriptTracker:
    def __init__(self, log, max_turns: int = 2):
        self.log = log
        self.max_turns = max_turns
        self.count = 0
        self.state = None

    def on_turn(self, state: str, on_script: bool) -> str:
        if state != self.state:          # a new step starts with a clean count
            self.state, self.count = state, 0
        if on_script:
            if self.count:
                self.log.log_event("redirected", self.count, state=state)
                self.count = 0
                return REDIRECTED
            return ON_SCRIPT
        self.count += 1
        self.log.log_event("offscript", self.count, state=state)
        if self.count >= self.max_turns:
            self.log.log_event("forced", self.count, state=state)
            self.count = 0
            return FORCE
        return STEER


def redirection_rate(events: Iterable[dict]) -> float:
    events = list(events)
    red = sum(1 for e in events if e["kind"] == "redirected")
    forced = sum(1 for e in events if e["kind"] == "forced")
    return red / (red + forced) if red + forced else float("nan")


def redirection_rate_from_file(path: str) -> float:
    with open(path, encoding="utf-8") as fh:
        return redirection_rate(json.loads(line) for line in fh if line.strip())
