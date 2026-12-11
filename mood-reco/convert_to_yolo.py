#!/usr/bin/env python3
"""Convert a class-folder dataset (src/{train,test}/<class>/*.jpg, e.g. DiffusionEmotion_S2) into the YOLO layout
used by AffectNet-YOLO:

    dst/
      data.yaml
      train/{images,labels}
      valid/{images,labels}      <- carved out of the source train split (the source has no valid split)
      test/{images,labels}

Every label file holds one line "<class_id> 0.5 0.5 1.0 1.0" (a dummy box covering the whole image; the box is
not needed for classification but keeps the files valid YOLO labels).

Class ids follow --classes, so they match the other dataset. Source folder names are mapped to ids by name
(case-insensitive; common variants like angry/anger, surprised/surprise, sadness/sad are accepted, see ALIASES). Default order = AffectNet-YOLO order (8 classes, incl. contempt).

Usage:
    python convert_to_yolo.py
    python convert_to_yolo.py --src DiffusionEmotion_S2 --dst DiffusionEmotion_YOLO --val-ratio 0.15 --seed 0
    python convert_to_yolo.py --classes anger contempt disgust fear happy neutral sad surprise
    python convert_to_yolo.py --symlink          # link the images instead of copying them (saves disk space)
"""
import argparse
import os
import random
import shutil
from pathlib import Path

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_CLASSES = ["anger", "contempt", "disgust", "fear", "happy", "neutral", "sad", "surprise"]


# Alternative folder names -> canonical class name (so "angry" is treated as "anger", etc.)
ALIASES = {
    "angry": "anger", "anger": "anger", "mad": "anger",
    "disgusted": "disgust", "disgust": "disgust",
    "fearful": "fear", "afraid": "fear", "scared": "fear", "fear": "fear",
    "happiness": "happy", "joy": "happy", "happy": "happy",
    "neutral": "neutral",
    "sadness": "sad", "sad": "sad",
    "surprised": "surprise", "surprise": "surprise",
    "contemptuous": "contempt", "contempt": "contempt",
}


def collect(split_dir: Path, class_to_id: dict):
    """[(image path, class id, class name), ...] for src/<split>/<class>/*"""
    items = []
    for cdir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
        key = cdir.name.strip().lower()
        key = ALIASES.get(key, key)                  # e.g. "angry" -> "anger"
        if key not in class_to_id:
            raise ValueError(f"Folder '{cdir.name}' in {split_dir} is not in --classes {list(class_to_id)}")
        for f in sorted(cdir.iterdir()):
            if f.is_file() and f.suffix.lower() in IMG_EXT:
                items.append((f, class_to_id[key], key))
    return items


def stratified_split(items, ratio, rng):
    """Splits `items` per class: `ratio` of every class goes to the second list."""
    by_class = {}
    for it in items:
        by_class.setdefault(it[1], []).append(it)
    a, b = [], []
    for cid in sorted(by_class):
        lst = by_class[cid][:]
        rng.shuffle(lst)
        n_b = round(len(lst) * ratio)
        b += lst[:n_b]
        a += lst[n_b:]
    return a, b


def write_split(items, dst_split: Path, prefix: str, symlink: bool):
    img_dir, lbl_dir = dst_split / "images", dst_split / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    for f, cid, cname in items:
        stem = f"{prefix}{cname}_{f.stem}"          # class name in the file name -> no collisions between classes
        out_img = img_dir / (stem + f.suffix.lower())
        if symlink:
            if out_img.exists() or out_img.is_symlink():
                out_img.unlink()
            os.symlink(f.resolve(), out_img)
        else:
            shutil.copy2(f, out_img)
        (lbl_dir / (stem + ".txt")).write_text(f"{cid} 0.5 0.5 1.0 1.0\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=Path("DiffusionEmotion_S2"))
    ap.add_argument("--dst", type=Path, default=Path("DiffusionEmotion_YOLO"))
    ap.add_argument("--classes", nargs="+", default=DEFAULT_CLASSES, help="class names; the position is the class id")
    ap.add_argument("--val-ratio", type=float, default=0.15, help="fraction of the source train split used as valid")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prefix", default="diff_", help="file-name prefix (useful if you later merge datasets)")
    ap.add_argument("--symlink", action="store_true", help="symlink images instead of copying")
    args, _ = ap.parse_known_args()      # ignores Jupyter's extra arguments

    if not args.src.is_dir():
        raise FileNotFoundError(f"Source directory not found: {args.src.resolve()}")
    if args.dst.exists():
        raise FileExistsError(f"Destination exists: {args.dst.resolve()} (remove it or choose another --dst)")
    if not 0.0 <= args.val_ratio < 1.0:
        raise ValueError("--val-ratio must be in [0, 1)")

    class_to_id = {c.strip().lower(): i for i, c in enumerate(args.classes)}
    rng = random.Random(args.seed)

    train_items = collect(args.src / "train", class_to_id)
    test_items = collect(args.src / "test", class_to_id)
    train_items, val_items = stratified_split(train_items, args.val_ratio, rng)

    for name, items in (("train", train_items), ("valid", val_items), ("test", test_items)):
        write_split(items, args.dst / name, args.prefix, args.symlink)
        counts = {c: 0 for c in args.classes}
        for _, cid, _ in items:
            counts[args.classes[cid]] += 1
        print(f"{name:5s}: {len(items):6d} images | " + ", ".join(f"{k}:{v}" for k, v in counts.items()))

    (args.dst / "data.yaml").write_text(
        "path: .\ntrain: train/images\nval: valid/images\ntest: test/images\n"
        f"nc: {len(args.classes)}\nnames: {args.classes}\n")
    print(f"\nWrote YOLO dataset to {args.dst.resolve()}")


if __name__ == "__main__":
    main()
