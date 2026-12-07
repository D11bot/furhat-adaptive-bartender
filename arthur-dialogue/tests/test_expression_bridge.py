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
