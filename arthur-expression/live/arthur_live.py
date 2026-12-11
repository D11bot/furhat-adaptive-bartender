"""Track facial expressions for Arthur's dialogue.

I used YuNet to detect one face per frame and align the crop at the eyes. I then
ran HSEmotion on the crop and averaged its logits for Arthur's five expressions.
The default window spans two seconds at up to eight frames per second. The
tracker returns a label when at least four scores are available and the two
highest mean logits differ by at least 1.0. It returns "unclear" for a smaller
margin or too few scores, and "no_face" when no detection remains in the window.

From the arthur-expression directory, install the live dependencies and models.
    python -m pip install -r live/requirements.txt
    python live/get_models.py

From a dialogue script that can import arthur_live, process a webcam frame.
    from arthur_live import EmotionTracker, SessionTrajectory, fuse
    tracker = EmotionTracker("live/models/face_detection_yunet_2023mar.onnx", "live/models/enet_b0_8_best_afew.onnx")
    state = tracker.update(frame_bgr)
    traj = SessionTrajectory(log_path="session.csv")
    traj.push(state)
    traj.log_event("strategy", "light_joke")
    prompt_summary = traj.summary()
    decision = fuse(state, text_emotion="sad")

The state includes the label, the gap between the two highest mean logits and
the mean logit for each class. The webcam demo can log labels, margins and processing times to CSV.
    python live/arthur_live.py --yunet live/models/face_detection_yunet_2023mar.onnx --hse live/models/enet_b0_8_best_afew.onnx --log session.csv
"""
from __future__ import annotations

import argparse
import csv
import math
import time
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np
import onnxruntime as ort

# HSEmotion returns eight logits in this order. The mapping below keeps seven.
HSE_CLASSES = ["anger", "contempt", "disgust", "fear", "happiness", "neutral", "sadness", "surprise"]
HSE_TO_ARTHUR = {"anger": "angry", "disgust": "disgust", "fear": "fear", "happiness": "happy",
                 "neutral": "neutral", "sadness": "sad", "surprise": "surprise"}
DEMO_CLASSES = ("neutral", "happy", "sad", "surprise", "angry")      # Five expressions used by the bartender.
CROP_MARGIN = 0.10
ALIGN_EYES = True


@dataclass
class EmotionState:
    label: str = "no_face"            # the decided label, "unclear", or "no_face"
    raw_label: str = "no_face"        # the argmax of the window mean, ignoring tau
    margin: float = 0.0
    scores: dict = field(default_factory=dict)
    n_frames: int = 0                 # how many frames are in the window
    face_box: tuple | None = None     # (x, y, w, h) in the last processed frame
    t: float = 0.0
    proc_ms: float = 0.0              # detection + crop + network time of the last processed frame


def align_crop(bgr, det, margin=CROP_MARGIN, align=ALIGN_EYES):
    """Crop a square around the YuNet box, with optional eye alignment and border padding."""
    x, y, w, h = map(float, det[:4])
    cx, cy = x + w / 2, y + h / 2
    side = max(w, h) * (1 + 2 * margin)
    angle = 0.0
    if align:
        rx, ry, lx, ly = map(float, det[4:8])
        angle = math.degrees(math.atan2(ly - ry, lx - rx))
        if angle > 90:
            angle -= 180
        elif angle < -90:
            angle += 180
    pad = int(math.ceil(side))
    padded = cv2.copyMakeBorder(bgr, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    centre = (cx + pad, cy + pad)
    M = cv2.getRotationMatrix2D(centre, angle, 1.0)
    rotated = cv2.warpAffine(padded, M, (padded.shape[1], padded.shape[0]), flags=cv2.INTER_LINEAR)
    s = int(round(side))
    x0, y0 = int(round(centre[0] - side / 2)), int(round(centre[1] - side / 2))
    return rotated[y0:y0 + s, x0:x0 + s]


class HSEmotionONNX:
    """Run HSEmotion on 224 x 224 RGB crops scaled to [0, 1] and normalised with ImageNet statistics."""

    def __init__(self, onnx_path, providers=("CPUExecutionProvider",)):
        self.session = ort.InferenceSession(str(onnx_path), providers=list(providers))
        self.input_name = self.session.get_inputs()[0].name
        self.img_size = 224
        self.mean = np.array([0.485, 0.456, 0.406], np.float32)
        self.std = np.array([0.229, 0.224, 0.225], np.float32)

    def logits(self, crop_bgr):
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        x = cv2.resize(rgb, (self.img_size, self.img_size)).astype(np.float32) / 255.0
        x = (x - self.mean) / self.std
        x = x.transpose(2, 0, 1)[np.newaxis].astype(np.float32)
        return self.session.run(None, {self.input_name: x})[0][0]          # shape (8,)


class EmotionTracker:
    def __init__(self, yunet_path, hse_path, tau=1.0, window_s=2.0, target_fps=8.0, min_frames=4,
                 classes=DEMO_CLASSES, score_threshold=0.9, providers=("CPUExecutionProvider",)):
        self.detector = cv2.FaceDetectorYN.create(str(yunet_path), "", (320, 320), float(score_threshold))
        self.hse = HSEmotionONNX(hse_path, providers)
        self.tau, self.window_s, self.min_frames = float(tau), float(window_s), int(min_frames)
        self.period = 1.0 / float(target_fps)
        self.classes = tuple(classes)
        self.idx = [HSE_CLASSES.index(k) for k, v in HSE_TO_ARTHUR.items() if v in self.classes]
        self.names = [HSE_TO_ARTHUR[HSE_CLASSES[i]] for i in self.idx]
        self.window: deque[tuple[float, np.ndarray]] = deque()
        self.last_t = -1e9
        self.state = EmotionState()

    def detect_single(self, bgr):
        h, w = bgr.shape[:2]
        self.detector.setInputSize((w, h))
        _, dets = self.detector.detect(bgr)
        if dets is None or len(dets) != 1:       # Score frames with exactly one detected face.
            return None
        return dets[0]

    def update(self, frame_bgr, t=None):
        """Return the current expression state, processing at most target_fps frames per second."""
        t = time.monotonic() if t is None else float(t)
        if t - self.last_t < self.period:
            return self.state
        self.last_t = t
        t_start = time.perf_counter()
        det = self.detect_single(frame_bgr)
        if det is None:
            self._prune(t)
            if not self.window:
                self.state = EmotionState(label="no_face", raw_label="no_face", t=t)
            else:                                   # Recent scores can still provide a decision during a short gap.
                self.state = self._decide(t, face_box=None)
            self.state.proc_ms = (time.perf_counter() - t_start) * 1000
            return self.state
        crop = align_crop(frame_bgr, det)
        logits = self.hse.logits(crop)[self.idx]    # 5 classes
        self.window.append((t, logits))
        self._prune(t)
        self.state = self._decide(t, face_box=tuple(int(v) for v in det[:4]))
        self.state.proc_ms = (time.perf_counter() - t_start) * 1000
        return self.state

    def _prune(self, t):
        while self.window and t - self.window[0][0] > self.window_s:
            self.window.popleft()

    def _decide(self, t, face_box):
        mean = np.mean([s for _, s in self.window], axis=0)
        order = np.argsort(mean)[::-1]
        margin = float(mean[order[0]] - mean[order[1]])
        raw = self.names[order[0]]
        enough = len(self.window) >= self.min_frames
        label = raw if (enough and margin >= self.tau) else "unclear"
        return EmotionState(label=label, raw_label=raw, margin=margin,
                            scores={n: float(v) for n, v in zip(self.names, mean)},
                            n_frames=len(self.window), face_box=face_box, t=t)

    def reset(self):
        self.window.clear(); self.state = EmotionState()



# Session history for the dialogue prompt
VALENCE = {"happy": 1.0, "surprise": 0.0, "neutral": 0.0, "sad": -1.0, "angry": -1.0}
DECIDED = set(DEMO_CLASSES)


class SessionTrajectory:
    """Collect expression estimates and dialogue events for one session, with optional CSV logging."""

    def __init__(self, log_path=None, initial_window_s=30.0):
        self.initial_window_s = float(initial_window_s)
        self.states: list[EmotionState] = []           # every processed state
        self.decided: list[tuple[float, str]] = []     # (t, label) for the confident states only
        self.events: list[tuple[float, str, str]] = [] # (t, kind, value)
        self.t0 = None
        self._log = open(log_path, "w", newline="", encoding="utf-8") if log_path else None
        if self._log:
            self._w = csv.writer(self._log)
            self._w.writerow(["t", "kind", "label", "raw_label", "margin", "n_frames", "proc_ms", "value"])

    def _rel(self, t):
        if self.t0 is None:
            self.t0 = t
        return t - self.t0

    def push(self, state: EmotionState):
        if not state.t:
            return
        t = self._rel(state.t)
        self.states.append(state)
        if state.label in DECIDED:
            self.decided.append((t, state.label))
        if self._log:
            self._w.writerow([round(t, 3), "emotion", state.label, state.raw_label, round(state.margin, 3),
                              state.n_frames, round(state.proc_ms, 1), ""])

    def log_event(self, kind, value, t=None):
        """Record an event such as a strategy change, a drink recommendation or a return to the script."""
        t = self._rel(time.monotonic() if t is None else t)
        self.events.append((t, str(kind), str(value)))
        if self._log:
            self._w.writerow([round(t, 3), "event", "", "", "", "", "", f"{kind}={value}"])
            self._log.flush()

    @staticmethod
    def _dominant(pairs):
        if not pairs:
            return None
        counts = {}
        for _, lab in pairs:
            counts[lab] = counts.get(lab, 0) + 1
        return max(counts, key=counts.get)

    @property
    def initial(self):
        return self._dominant([p for p in self.decided if p[0] <= self.initial_window_s])

    @property
    def current(self):
        return self.decided[-1][1] if self.decided else None

    @property
    def last_change(self):
        """Return the time and labels of the most recent change between confident predictions, if any."""
        for i in range(len(self.decided) - 1, 0, -1):
            if self.decided[i][1] != self.decided[i - 1][1]:
                return (self.decided[i][0], self.decided[i - 1][1], self.decided[i][1])
        return None

    def summary(self, now=None):
        """Summarise the initial and current expression estimates and the most recent label change."""
        if not self.decided:
            return "Customer's expression is unclear so far."
        t_now = self._rel(time.monotonic() if now is None else now) if self.t0 is not None else self.decided[-1][0]
        t_cur = next((t for t, lab in reversed(self.decided) if lab != self.current), None)
        held = t_now - (t_cur if t_cur is not None else self.decided[0][0])
        parts = [f"Customer started {self.initial or 'unclear'}", f"currently {self.current} (for {max(held, 0):.0f} s)"]
        ch = self.last_change
        if ch:
            before = [e for e in self.events if e[1] == "strategy" and e[0] <= ch[0]]
            after = f" after strategy={before[-1][2]}" if before else ""
            parts.append(f"last change {ch[1]}\u2192{ch[2]} at {ch[0]:.0f} s{after}")
        return "; ".join(parts) + "."

    def close(self):
        if self._log:
            self._log.close(); self._log = None


# Combine facial expression and text estimates
@dataclass
class FusedState:
    label: str          # one of DEMO_CLASSES or "unclear"
    source: str         # "face" | "text" | "none"
    ask: bool           # True means Arthur should check in instead of assuming


def fuse(face: EmotionState, text_emotion: str | None = None, text_valence: float | None = None,
         conflict_margin: float = 2.0):
    """Combine the facial expression with a text label or a valence score from -1 to 1.

    A confident face label takes priority. Opposing valences below the conflict
    margin trigger a check-in. An unclear or missing face leaves the choice to
    the text estimate. With neither estimate available, Arthur asks the guest."""
    text_label = text_emotion if text_emotion in DECIDED else None
    if text_label is None and text_valence is not None:
        text_label = "happy" if text_valence > 0.3 else ("sad" if text_valence < -0.3 else "neutral")
    if face.label in DECIDED:
        conflict = (text_label is not None and VALENCE[text_label] * VALENCE[face.label] < 0
                    and face.margin < conflict_margin)     # Opposite valences with a face margin below the conflict threshold.
        return FusedState(face.label, "face", ask=conflict)
    if text_label is not None:
        return FusedState(text_label, "text", ask=False)
    return FusedState("unclear", "none", ask=True)


# Session metrics for the user study
def analyze_session(csv_path, edge_s=30.0):
    """Summarise label coverage, mean processing time and dominant expressions at the session boundaries.
    Compare the mean valence of confident predictions on either side of each strategy event."""
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    emo = [r for r in rows if r["kind"] == "emotion"]
    ev = [r for r in rows if r["kind"] == "event"]
    if not emo:
        return {"error": "no emotion rows"}
    t_end = float(emo[-1]["t"])
    if t_end < 2 * edge_s:                      # Use the first and last thirds for shorter sessions.
        edge_s = t_end / 3
    dec = [(float(r["t"]), r["label"]) for r in emo if r["label"] in DECIDED]

    def dominant(pairs):
        c = {}
        for _, l in pairs:
            c[l] = c.get(l, 0) + 1
        return max(c, key=c.get) if c else None

    def mean_val(pairs):
        return float(np.mean([VALENCE[l] for _, l in pairs])) if pairs else float("nan")

    out = {"duration_s": round(t_end, 1), "edge_s": round(edge_s, 1), "n_updates": len(emo),
           "decided_fraction": round(len(dec) / len(emo), 3),
           "first_dominant": dominant([p for p in dec if p[0] <= edge_s]),
           "last_dominant": dominant([p for p in dec if p[0] >= t_end - edge_s]),
           "valence_first": round(mean_val([p for p in dec if p[0] <= edge_s]), 2),
           "valence_last": round(mean_val([p for p in dec if p[0] >= t_end - edge_s]), 2),
           "mean_proc_ms": round(float(np.mean([float(r["proc_ms"]) for r in emo if r["proc_ms"]])), 1),
           "strategies": []}
    for r in ev:
        kind, _, value = r["value"].partition("=")
        if kind != "strategy":
            continue
        t = float(r["t"])
        before = [p for p in dec if t - edge_s <= p[0] < t]; after = [p for p in dec if t < p[0] <= t + edge_s]
        out["strategies"].append({"t": round(t, 1), "strategy": value, "valence_before": round(mean_val(before), 2),
                                  "valence_after": round(mean_val(after), 2),
                                  "improved": (mean_val(after) > mean_val(before)) if before and after else None})
    out["offscript"] = sum(1 for r in ev if r["value"].startswith("offscript="))
    out["redirected"] = sum(1 for r in ev if r["value"].startswith("redirected="))
    return out


# Webcam demo
def run_webcam(args):
    tracker = EmotionTracker(args.yunet, args.hse, tau=args.tau, window_s=args.window, target_fps=args.fps)
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera {args.camera}")
    traj = SessionTrajectory(log_path=args.log or None)
    last_pushed = None
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            st = tracker.update(frame)
            if st is not last_pushed:
                traj.push(st); last_pushed = st
            if st.face_box:
                x, y, w, h = st.face_box
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 200, 0), 2)
            colour = (0, 200, 0) if st.label not in ("unclear", "no_face") else (0, 165, 255)
            cv2.putText(frame, f"{st.label}  (raw {st.raw_label}, margin {st.margin:.2f}, n={st.n_frames}, {st.proc_ms:.0f} ms)",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, colour, 2)
            cv2.putText(frame, traj.summary(), (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.imshow("Arthur - emotion tracker (q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release(); cv2.destroyAllWindows(); traj.close()
        if args.log:
            print(analyze_session(args.log))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Arthur live emotion tracker")
    ap.add_argument("--yunet", required=True, help="path to face_detection_yunet_2023mar.onnx")
    ap.add_argument("--hse", required=True, help="path to enet_b0_8_best_afew.onnx")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--tau", type=float, default=1.0, help="minimum gap between the two highest window-mean logits for an expression label")
    ap.add_argument("--window", type=float, default=2.0, help="sliding window in seconds")
    ap.add_argument("--fps", type=float, default=8.0, help="processing rate (frames/s)")
    ap.add_argument("--log", default="", help="save expression estimates and dialogue events to a CSV file")
    run_webcam(ap.parse_args())
