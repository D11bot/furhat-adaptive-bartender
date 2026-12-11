"""Off-script turns (Dan's point 2, teacher's comment).

The LLM answers an off-script turn briefly (one sentence) and ends with the
current step's question. Event names match Dan's SessionTrajectory /
study_analysis.py, which computes  redirect_success = #redirected / #offscript:

  offscript   once per excursion, when the customer first leaves the script   value "S3:1"
  redirected  the customer is back on script within two turns (success)       value "S3:1"
  forced      still off-script on the second turn: scripted options, the
              transition is forced (counts as NOT redirected)                 value "S3:2"

Target in the plan: >= 80 % of excursions redirected.
"""
import csv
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
                self.log.log_event("redirected", f"{state}:{self.count}")
                self.count = 0
                return REDIRECTED
            return ON_SCRIPT
        self.count += 1
        if self.count == 1:
            self.log.log_event("offscript", f"{state}:1")
        if self.count >= self.max_turns:
            self.log.log_event("forced", f"{state}:{self.count}")
            self.count = 0
            return FORCE
        return STEER


def redirection_rate(events: Iterable[dict]) -> float:
    """Same formula as study_analysis.py: redirected / offscript."""
    events = list(events)
    off = sum(1 for e in events if e["kind"] == "offscript")
    red = sum(1 for e in events if e["kind"] == "redirected")
    return red / off if off else float("nan")


def redirection_rate_from_file(path: str) -> float:
    """Reads our JSONL log or Dan's SessionTrajectory CSV."""
    with open(path, encoding="utf-8") as fh:
        if path.endswith(".csv"):
            rows = [r for r in csv.DictReader(fh) if r["kind"] == "event"]
            return redirection_rate({"kind": r["value"].partition("=")[0]} for r in rows)
        return redirection_rate(json.loads(line) for line in fh if line.strip())
