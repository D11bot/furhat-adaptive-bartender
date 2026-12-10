"""Where the face label comes from.

Every source returns a moods.Reading (label + optional margin). The dialogue
only needs read(); everything else (window, margin threshold tau = 1.0) lives
in Dan's expression module. seen_since(label, t) answers "did they smile while
Arthur was listening?" (S2 joke reaction); sources without it fall back to read().
"""
import collections
import textwrap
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


class LabelHistory:
    """Recent label changes with their time (the dialogue clock: time.monotonic in the live system)."""

    def __init__(self, clock: Callable[[], float] = time.monotonic, keep_s: float = 120.0):
        self.clock = clock
        self.keep_s = keep_s
        self._lock = threading.Lock()
        self._items = collections.deque()        # (t, label)

    def push(self, label: str) -> None:
        now = self.clock()
        with self._lock:
            if self._items and self._items[-1][1] == label:
                return
            self._items.append((now, label))
            while len(self._items) > 1 and now - self._items[1][0] > self.keep_s:
                self._items.popleft()

    def seen_since(self, label: str, since: float) -> bool:
        with self._lock:
            items = list(self._items)
        current = None
        for t, lab in items:
            if t <= since:
                current = lab
            elif lab == label:
                return True
        return current == label


class ManualPerception:
    """Label set by hand: keyboard in the simulator, or a test."""

    def __init__(self, label: str = "no_face"):
        self._lock = threading.Lock()
        self._reading = to_reading(label)
        self.history = LabelHistory()
        self.history.push(self._reading.label)

    def set(self, label: Any) -> None:
        with self._lock:
            self._reading = to_reading(label)
        self.history.push(self._reading.label)

    def read(self) -> Reading:
        with self._lock:
            return self._reading

    def seen_since(self, label: str, since: float) -> bool:
        return self.history.seen_since(label, since)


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

    def seen_since(self, label: str, since: float) -> bool:
        now, current = self.clock(), "no_face"
        for t, lab in self.timeline:
            if t <= since:
                current = lab
            elif t <= now and to_reading(lab).label == label:
                return True
        return to_reading(current).label == label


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

    WINDOW = "Arthur - webcam (q closes this window)"

    def __init__(self, yunet: str, hse: str, camera: int = 0, tau: float = 1.0, trajectory=None,
                 preview: bool = False, status_fn: Optional[Callable[[], str]] = None, mirror: bool = True,
                 subtitles=None):
        import cv2
        from .expression import arthur_live
        self._cv2 = cv2
        self.preview = preview          # live window: frame, face box, label (like Dan's demo)
        self.status_fn = status_fn      # extra line in the window, e.g. Arthur's dialogue state
        self.mirror = mirror            # window only: the tracker always gets the original frame
        self.subtitles = subtitles      # SubtitleWindow drawn from this thread (one GUI thread for both windows)
        live = arthur_live()
        self.tracker = live.EmotionTracker(str(yunet), str(hse), tau=tau)
        self.cap = cv2.VideoCapture(camera)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open camera {camera} (on Windows try --camera 1)")
        self.trajectory = trajectory
        self.state = live.EmotionState()
        self.history = LabelHistory()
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
                self.history.push(to_reading(st).label)
                if self.trajectory is not None:
                    self.trajectory.push(st)
            gui = False
            if self.preview:
                self._show(frame, self.state)
                gui = True
            if self.subtitles is not None and self.subtitles.enabled:
                self.subtitles.tick()
                gui = True
            if gui:
                self._pump()

    def _pump(self):
        """One waitKey for all windows of this thread; q closes the webcam window only."""
        cv2 = self._cv2
        try:
            if cv2.waitKey(1) & 0xFF == ord("q") and self.preview:
                self.preview = False
                cv2.destroyWindow(self.WINDOW)
        except Exception:
            pass

    def _show(self, frame, st):
        """Draw the frame like Dan's arthur_live demo. Runs in the camera thread (no second
        camera handle needed). Any GUI problem only switches the window off, never the tracker."""
        cv2 = self._cv2
        try:
            box = getattr(st, "face_box", None)
            if box:
                x, y, w, h = box
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 200, 0), 2)
            if self.mirror:                  # like a mirror; box drawn before, text after, so text stays readable
                frame = cv2.flip(frame, 1)
            label = getattr(st, "label", "?")
            colour = (0, 200, 0) if label not in ("unclear", "no_face") else (0, 165, 255)
            cv2.putText(frame, f"{label}  (raw {getattr(st, 'raw_label', '?')}, margin {getattr(st, 'margin', 0.0):.2f})",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2)
            if self.status_fn is not None:   # dialogue state + transcript on a dark band at the bottom
                rows = []
                for line in str(self.status_fn()).split("\n"):
                    rows += (textwrap.wrap(line, 62) or [""])[:3]
                top = frame.shape[0] - 24 * len(rows) - 8
                band = frame[top:].copy()
                band[:] = (0, 0, 0)
                frame[top:] = cv2.addWeighted(frame[top:], 0.35, band, 0.65, 0)
                for i, row in enumerate(rows):
                    cv2.putText(frame, row, (10, top + 22 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1,
                                cv2.LINE_AA)
            cv2.imshow(self.WINDOW, frame)
        except Exception as e:
            self.preview = False
            print(f"  [webcam window off: {e}]")

    def read(self) -> Reading:
        return to_reading(self.state)

    def seen_since(self, label: str, since: float) -> bool:
        return self.history.seen_since(label, since)

    def close(self):
        self._stop.set()
        self._thread.join(timeout=1.0)
        self.cap.release()
        if self.preview:
            try:
                self._cv2.destroyAllWindows()
            except Exception:
                pass
