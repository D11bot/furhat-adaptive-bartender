"""Subtitle window: what Furhat heard, what Arthur understood and what Arthur says.

The Realtime API cannot draw text into Furhat's own window or web interface, so this is a small
separate window that stays on top; put it right under Furhat's face. OpenCV only (already needed
for the webcam). It is drawn by whichever thread calls tick(): the camera thread when --camera is
on (one GUI thread for both windows), otherwise its own thread (start()).
"""
import textwrap
import threading
from typing import Callable, List, Optional, Tuple

# BGR colours per line label
COLOURS = {
    "You": (255, 220, 120),          # light blue: what Furhat heard
    "Understood": (90, 220, 255),    # yellow: what Arthur made of it
    "Arthur": (255, 255, 255),       # white: what Arthur says
    "State": (150, 150, 150),        # grey: dialogue step and mood
}
ORDER = ("You", "Understood", "Arthur", "State")
MAX_ROWS = {"You": 2, "Understood": 1, "Arthur": 3, "State": 1}


class SubtitleWindow:
    WINDOW = "Arthur - subtitles"

    def __init__(self, status_fn: Optional[Callable[[], str]] = None, width: int = 960, scale: float = 0.75):
        import cv2
        import numpy as np
        self._cv2, self._np = cv2, np
        self.status_fn = status_fn      # returns "Label: text" lines (State / You / Understood / Arthur)
        self.width, self.scale = width, scale
        self.line_h = int(44 * scale)
        self.chars = int(width / (15.5 * scale))      # wrap width for FONT_HERSHEY_SIMPLEX at this scale
        self.height = self.line_h * sum(MAX_ROWS.values()) + 24
        self.enabled = True
        self._created = False
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    # ------------------------------------------------------------ drawing
    def rows(self) -> List[Tuple[str, Tuple[int, int, int]]]:
        lines = {}
        for line in str(self.status_fn() if self.status_fn else "").split("\n"):
            label = line.split(":", 1)[0].strip()
            if label in COLOURS:
                lines[label] = line
        out = []
        for label in ORDER:
            if label in lines:
                wrapped = textwrap.wrap(lines[label], self.chars) or [lines[label]]
                cut = wrapped[:MAX_ROWS[label]]
                if len(wrapped) > len(cut):
                    cut[-1] = cut[-1][: max(0, self.chars - 3)] + "..."
                out += [(row, COLOURS[label]) for row in cut]
        return out

    def render(self):
        cv2, np = self._cv2, self._np
        img = np.full((self.height, self.width, 3), 28, dtype=np.uint8)
        for i, (row, colour) in enumerate(self.rows()):
            y = 12 + self.line_h * (i + 1) - int(12 * self.scale)
            cv2.putText(img, row, (16, y), cv2.FONT_HERSHEY_SIMPLEX, self.scale, colour, 2 if i == 0 else 1, cv2.LINE_AA)
        return img

    # ------------------------------------------------------------ window
    def tick(self) -> None:
        """Draw once. The caller pumps the GUI with cv2.waitKey (camera thread or start())."""
        if not self.enabled or self.status_fn is None:
            return
        cv2 = self._cv2
        try:
            if self._created and cv2.getWindowProperty(self.WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                self.enabled = False            # closed with the X: stay closed
                return
            cv2.imshow(self.WINDOW, self.render())
            if not self._created:
                self._created = True
                try:
                    cv2.setWindowProperty(self.WINDOW, cv2.WND_PROP_TOPMOST, 1)
                except Exception:
                    pass                        # older OpenCV: window works, just not always on top
        except Exception as e:
            self.enabled = False
            print(f"  [subtitle window off: {e}]")

    def start(self) -> None:
        """Own GUI thread, for runs without the webcam."""
        def loop():
            while not self._stop.is_set() and self.enabled:
                self.tick()
                self._cv2.waitKey(100)
        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self._created:
            try:
                self._cv2.destroyWindow(self.WINDOW)
            except Exception:
                pass
