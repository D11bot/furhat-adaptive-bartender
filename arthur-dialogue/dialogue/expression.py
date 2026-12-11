"""Bridge to Dan's expression module (../arthur-expression/live/arthur_live.py).

Dan's code is used as it is: nothing in arthur-expression/ is changed. This
file only puts his live/ folder on the import path, the same way his
study/study_analysis.py does.
"""
import sys
from pathlib import Path

LIVE_DIR = Path(__file__).resolve().parents[2] / "arthur-expression" / "live"
MODELS_DIR = LIVE_DIR / "models"
DEFAULT_YUNET = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
DEFAULT_HSE = MODELS_DIR / "enet_b0_8_best_afew.onnx"


def arthur_live():
    """Import and return Dan's arthur_live module (needs numpy, opencv-python, onnxruntime)."""
    if str(LIVE_DIR) not in sys.path:
        sys.path.insert(0, str(LIVE_DIR))
    import arthur_live  # noqa: E402
    return arthur_live


def try_arthur_live():
    """Same, but returns None if the module or its dependencies are missing (simulation still works)."""
    try:
        return arthur_live()
    except ImportError:
        return None
