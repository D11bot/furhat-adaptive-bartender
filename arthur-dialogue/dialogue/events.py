"""One log line per event (Dan's point 3).

Writes JSON lines to logs/<session>.jsonl and, if Dan's SessionTrajectory
object is passed in, forwards every event to its log_event(kind, value), so
both logs stay in sync.

Kinds used by the dialogue:
  state        "S0->S1"
  perception   label the dialogue acted on, e.g. "happy" / "unclear" / "no_face"
  strategy     humour or comfort strategy, e.g. "greeting:joke" / "greeting:calm"
  gesture      Furhat gesture name
  say          what Arthur said (source: llm | seed)
  hear         what the customer said
  offscript    customer went off-script (value = turn count)
  redirected   Arthur got back on script (value = turns needed)
  forced       off-script for too long, transition forced
  fallback     LLM failed, seed line used (value = reason)
  drink        offered / accepted / declined
  idle         S0 idle expression change
  voice_no_face  voice heard but nobody in the frame
"""
import json
import os
import time
import uuid
from typing import Any, Optional


class EventLog:
    def __init__(self, adaptive: bool, log_dir: str = "logs", trajectory: Any = None,
                 session_id: Optional[str] = None, echo: bool = False, clock=time.time):
        self.adaptive = adaptive
        self.trajectory = trajectory
        self.session_id = session_id or time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        self.echo = echo
        self.clock = clock
        self.events = []           # kept in memory too, handy for tests and the report
        self._fh = None
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
            self._fh = open(os.path.join(log_dir, f"{self.session_id}.jsonl"), "a", encoding="utf-8")

    def log_event(self, kind: str, value: Any = None, **extra) -> dict:
        rec = {"t": round(self.clock(), 3), "session": self.session_id,
               "condition": "adaptive" if self.adaptive else "baseline",
               "kind": kind, "value": value}
        rec.update(extra)
        self.events.append(rec)
        if self._fh:
            self._fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self._fh.flush()
        if self.trajectory is not None and hasattr(self.trajectory, "log_event"):
            try:
                self.trajectory.log_event(kind, value)
            except Exception:  # the dialogue must never crash because of logging
                pass
        if self.echo:
            print(f"  [log] {kind}: {value}")
        return rec

    def kinds(self, kind: str):
        return [e for e in self.events if e["kind"] == kind]

    def close(self):
        if self._fh:
            self._fh.close()
            self._fh = None
