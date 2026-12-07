"""Download the two model files for Dan's webcam tracker into arthur-expression/live/models/.

Only a fallback in case Dan's own get_models.py is not in the repo yet.
    python tools/get_models.py
The files are git-ignored (*.onnx) and never pushed.
"""
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dialogue.expression import DEFAULT_HSE, DEFAULT_YUNET  # noqa: E402

SOURCES = {
    DEFAULT_YUNET: [
        "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx",
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/"
        "face_detection_yunet_2023mar.onnx",
    ],
    DEFAULT_HSE: [
        "https://github.com/HSE-asavchenko/face-emotion-recognition/raw/main/models/affectnet_emotions/onnx/"
        "enet_b0_8_best_afew.onnx",
    ],
}


def fetch(path: Path, urls) -> bool:
    if path.exists() and path.stat().st_size > 100_000:
        print(f"ok (already there): {path.name}")
        return True
    path.parent.mkdir(parents=True, exist_ok=True)
    for url in urls:
        try:
            print(f"downloading {path.name} ...")
            urllib.request.urlretrieve(url, path)
            if path.stat().st_size > 100_000:          # a few hundred KB (YuNet) / ~16 MB (HSEmotion)
                print(f"ok: {path} ({path.stat().st_size / 1e6:.1f} MB)")
                return True
            print(f"  file too small, probably not the model: {url}")
        except Exception as e:  # try the next mirror
            print(f"  failed: {url} ({e})")
    path.unlink(missing_ok=True)
    return False


if __name__ == "__main__":
    ok = all([fetch(p, urls) for p, urls in SOURCES.items()])
    if ok:
        print("\nnext: python run_arthur.py --simulate --camera 0")
    else:
        print("\nsome downloads failed - ask Dan for the two .onnx files and put them in", DEFAULT_YUNET.parent)
    sys.exit(0 if ok else 1)
