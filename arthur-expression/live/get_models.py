"""Download the YuNet face detector and HSEmotion classifier to live/models/.

From the arthur-expression directory, run:
    python -m pip install -r live/requirements.txt
    python live/get_models.py

The script prints the webcam command with the paths to both ONNX files.
"""
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "models"
FILES = {
    "face_detection_yunet_2023mar.onnx":
        "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx",
    "enet_b0_8_best_afew.onnx":
        "https://github.com/HSE-asavchenko/face-emotion-recognition/blob/main/models/affectnet_emotions/onnx/enet_b0_8_best_afew.onnx?raw=true",
}


def main():
    OUT.mkdir(exist_ok=True)
    for name, url in FILES.items():
        dst = OUT / name
        if dst.is_file() and dst.stat().st_size > 100_000:
            print(f"already here: {dst}")
            continue
        print(f"downloading {name} ...")
        urllib.request.urlretrieve(url, dst)
        print(f"saved {dst}  ({dst.stat().st_size / 1e6:.1f} MB)")
    print("\nRun the webcam demo from the arthur-expression directory:")
    print(f'  python live/arthur_live.py --yunet "{OUT / "face_detection_yunet_2023mar.onnx"}" '
          f'--hse "{OUT / "enet_b0_8_best_afew.onnx"}" --camera 0 --log demo.csv')


if __name__ == "__main__":
    main()
