"""
get_models.py: I download the two model files the live module needs into live/models/ and print the demo command.

    python live/get_models.py

Files (about 0.3 MB and 16 MB):
    face_detection_yunet_2023mar.onnx   YuNet face detector, from Hugging Face (opencv/face_detection_yunet)
    enet_b0_8_best_afew.onnx            HSEmotion EfficientNet-B0, from GitHub (HSE-asavchenko/face-emotion-recognition)
Nothing else is needed: pip install numpy opencv-python onnxruntime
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
        urllib.request.urlretrieve(url, dst)            # I let a network error raise, so the message says which file failed
        print(f"saved {dst}  ({dst.stat().st_size / 1e6:.1f} MB)")
    print("\nNow run the webcam demo from the repo root:")
    print(f'  python live/arthur_live.py --yunet "{OUT / "face_detection_yunet_2023mar.onnx"}" '
          f'--hse "{OUT / "enet_b0_8_best_afew.onnx"}" --camera 0 --log demo.csv')


if __name__ == "__main__":
    main()
