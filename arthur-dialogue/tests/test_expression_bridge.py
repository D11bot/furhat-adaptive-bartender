"""Dan's module is used unchanged: these tests only need its dependencies, not the model files or a camera."""
import time

import pytest

pytest.importorskip("cv2")
pytest.importorskip("onnxruntime")

from dialogue.expression import arthur_live  # noqa: E402
from dialogue.perception import WebcamPerception  # noqa: E402


def test_webcam_perception_runs_dans_tracker_in_parallel(monkeypatch, tmp_path):
    live = arthur_live()
    labels = iter(["no_face", "unclear", "happy"] + ["happy"] * 1000)

    class FakeTracker:
        def __init__(self, yunet, hse, tau=1.0):
            self.args = (yunet, hse, tau)

        def update(self, frame):
            return live.EmotionState(label=next(labels), margin=1.5, t=time.monotonic())

    class FakeCap:
        def __init__(self, cam):
            pass

        def isOpened(self):
            return True

        def read(self):
            time.sleep(0.01)
            return True, object()

        def release(self):
            pass

    import cv2
    monkeypatch.setattr(live, "EmotionTracker", FakeTracker)
    monkeypatch.setattr(cv2, "VideoCapture", FakeCap)
    traj = live.SessionTrajectory(str(tmp_path / "s.csv"))
    cam = WebcamPerception("y.onnx", "h.onnx", camera=0, trajectory=traj)
    time.sleep(0.2)
    reading = cam.read()
    cam.close()
    traj.close()
    assert reading.label == "happy" and reading.margin == 1.5
    assert [s.label for s in traj.states[:3]] == ["no_face", "unclear", "happy"]


def test_webcam_window_draws_frame_label_and_state(monkeypatch):
    np = pytest.importorskip("numpy")
    live = arthur_live()
    shown = []

    class FakeTracker:
        def __init__(self, yunet, hse, tau=1.0):
            pass

        def update(self, frame):
            return live.EmotionState(label="happy", raw_label="happy", margin=1.5, face_box=(10, 10, 50, 50),
                                     t=time.monotonic())

    class FakeCap:
        def __init__(self, cam):
            pass

        def isOpened(self):
            return True

        def read(self):
            time.sleep(0.01)
            return True, np.zeros((120, 160, 3), dtype=np.uint8)

        def release(self):
            pass

    import cv2
    monkeypatch.setattr(live, "EmotionTracker", FakeTracker)
    monkeypatch.setattr(cv2, "VideoCapture", FakeCap)
    monkeypatch.setattr(cv2, "imshow", lambda name, frame: shown.append((name, frame.sum())))
    monkeypatch.setattr(cv2, "waitKey", lambda ms: -1)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    cam = WebcamPerception("y.onnx", "h.onnx", camera=0, preview=True, status_fn=lambda: "Arthur: S2 | mood: happy")
    time.sleep(0.2)
    cam.close()
    assert shown and shown[-1][0] == WebcamPerception.WINDOW
    assert shown[-1][1] > 0              # box and text were drawn on the black frame
    assert cam.preview is True           # no GUI error switched it off


def test_webcam_window_is_mirrored_but_tracker_gets_original(monkeypatch):
    np = pytest.importorskip("numpy")
    live = arthur_live()
    shown, tracked = [], []
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    frame[:, :40] = 255                  # white stripe on the left of the camera image

    class FakeTracker:
        def __init__(self, yunet, hse, tau=1.0):
            pass

        def update(self, f):
            tracked.append(f[:, :40].mean())
            return live.EmotionState(label="neutral", t=time.monotonic())

    class FakeCap:
        def __init__(self, cam):
            pass

        def isOpened(self):
            return True

        def read(self):
            time.sleep(0.01)
            return True, frame.copy()

        def release(self):
            pass

    import cv2
    monkeypatch.setattr(live, "EmotionTracker", FakeTracker)
    monkeypatch.setattr(cv2, "VideoCapture", FakeCap)
    monkeypatch.setattr(cv2, "imshow", lambda name, f: shown.append(f.copy()))
    monkeypatch.setattr(cv2, "waitKey", lambda ms: -1)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    cam = WebcamPerception("y.onnx", "h.onnx", camera=0, preview=True)
    time.sleep(0.15)
    cam.close()
    assert tracked[0] == 255                         # tracker sees the original
    assert shown[-1][60:, -40:].mean() == 255        # window shows the stripe on the right


def test_camera_thread_also_draws_the_subtitle_window(monkeypatch):
    np = pytest.importorskip("numpy")
    live = arthur_live()
    ticks, keys = [], []

    class FakeTracker:
        def __init__(self, yunet, hse, tau=1.0):
            pass

        def update(self, f):
            return live.EmotionState(label="neutral", t=time.monotonic())

    class FakeCap:
        def __init__(self, cam):
            pass

        def isOpened(self):
            return True

        def read(self):
            time.sleep(0.01)
            return True, np.zeros((120, 160, 3), dtype=np.uint8)

        def release(self):
            pass

    class FakeSubs:
        enabled = True

        def tick(self):
            ticks.append(1)

    import cv2
    monkeypatch.setattr(live, "EmotionTracker", FakeTracker)
    monkeypatch.setattr(cv2, "VideoCapture", FakeCap)
    monkeypatch.setattr(cv2, "waitKey", lambda ms: keys.append(ms) or -1)
    cam = WebcamPerception("y.onnx", "h.onnx", camera=0, preview=False, subtitles=FakeSubs())
    time.sleep(0.15)
    cam.close()
    assert ticks and len(keys) >= len(ticks) - 1      # drawn and pumped from the camera thread
