"""Where the face label comes from.

Every source returns a moods.Reading (label + optional margin). The dialogue
only needs read(); everything else (window, margin threshold tau = 1.0) lives
in Dan's expression module.
"""
import threading
import time
from typing import Any, Callable, List, Optional, Tuple

from .moods import Reading, normalise_label


def to_reading(raw: Any) -> Reading:
    """Accepts 'happy', ('happy', 1.3), {'label': 'happy', 'margin': 1.3} or a Reading."""
    if isinstance(raw, Reading):
        return raw
    if hasattr(raw, "label"):          # Dan's EmotionState (label, margin, raw_label, scores, ...)
        return Reading(normalise_label(raw.label), getattr(raw, "margin", None))
    if isinstance(raw, dict):
        return Reading(normalise_label(raw.get("label")), raw.get("margin"))
    if isinstance(raw, (tuple, list)):
        return Reading(normalise_label(raw[0]), raw[1] if len(raw) > 1 else None)
    return Reading(normalise_label(raw))


class ManualPerception:
    """Label set by hand: keyboard in the simulator, or a test."""

    def __init__(self, label: str = "no_face"):
        self._lock = threading.Lock()
        self._reading = to_reading(label)

    def set(self, label: Any) -> None:
        with self._lock:
            self._reading = to_reading(label)

    def read(self) -> Reading:
        with self._lock:
            return self._reading


class TimelinePerception:
    """Label changes at given times (seconds on the dialogue clock). For tests."""

    def __init__(self, clock: Callable[[], float], timeline: List[Tuple[float, Any]]):
        self.clock = clock
        self.timeline = sorted(timeline, key=lambda x: x[0])

    def read(self) -> Reading:
        now = self.clock()
        current = "no_face"
        for t, label in self.timeline:
            if t <= now:
                current = label
        return to_reading(current)


class CallablePerception:
    """Wraps any function that returns the module's current output.

    This is the hook for Dan's live module (live/arthur_live.py): pass a function
    that returns its latest label (and margin, if available).
    """

    def __init__(self, fn: Callable[[], Any]):
        self.fn = fn

    def read(self) -> Reading:
        try:
            return to_reading(self.fn())
        except Exception:
            return Reading("unclear")


class WebcamPerception:
    """Dan's EmotionTracker on the webcam, running in its own thread next to the dialogue.

    The thread reads frames, calls tracker.update(frame) (which throttles itself to ~8 fps)
    and pushes every new EmotionState into the SessionTrajectory, so the CSV log has the
    emotion rows that analyze_session() / study_analysis.py need. read() returns the latest state.
    """

    def __init__(self, yunet: str, hse: str, camera: int = 0, tau: float = 1.0, trajectory=None):
        import cv2
        from .expression import arthur_live
        live = arthur_live()
        self.tracker = live.EmotionTracker(str(yunet), str(hse), tau=tau)
        self.cap = cv2.VideoCapture(camera)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open camera {camera} (on Windows try --camera 1)")
        self.trajectory = trajectory
        self.state = live.EmotionState()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        last = None
        while not self._stop.is_set():
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.05)
                continue
            st = self.tracker.update(frame)
            if st is not last:
                self.state, last = st, st
                if self.trajectory is not None:
                    self.trajectory.push(st)

    def read(self) -> Reading:
        return to_reading(self.state)

    def close(self):
        self._stop.set()
        self._thread.join(timeout=1.0)
        self.cap.release()
