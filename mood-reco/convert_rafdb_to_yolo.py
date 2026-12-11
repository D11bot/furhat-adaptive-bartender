#!/usr/bin/env python3
"""Convert RAF-DB (Kaggle: shuvoalok/raf-db-dataset) into the same YOLO layout as AffectNet-YOLO:

    dst/
      data.yaml
      train/{images,labels}
      valid/{images,labels}      <- carved out of the RAF-DB train split (stratified, --val-ratio)
      test/{images,labels}

Each label file contains one line "<class_id> 0.5 0.5 1.0 1.0" (dummy whole-image box; only the class id is used).

Supported source layouts (auto-detected, the folder that holds train/ and test/ is searched for under --src):
  A) src/{train,test}/<class folder>/*.jpg      class folder = 1..7 (RAF-DB numbering) or an emotion name
  B) src/{train,test}/*.jpg + a label csv       csv with  <file name>,<label>  (name contains "train"/"test" and "label")

RAF-DB numbering used for numeric labels (override with --numeric-map if your copy is different):
    1=surprise 2=fear 3=disgust 4=happy 5=sad 6=anger 7=neutral
RAF-DB has no "contempt"; that class stays empty because class ids follow --classes (default = AffectNet-YOLO order).

IMPORTANT: check the class mapping visually -> run with --preview and open  <dst>/mapping_preview.jpg
(one row per class; every row must show the expression written on its label).

Usage:
    python convert_rafdb_to_yolo.py --src raf-db-dataset --dst RAFDB_YOLO --preview
    python convert_rafdb_to_yolo.py --src raf-db-dataset --dst RAFDB_YOLO --numeric-map 0=surprise,1=fear,2=disgust,3=happy,4=sad,5=anger,6=neutral
    python convert_rafdb_to_yolo.py ... --symlink        # link the images instead of copying
"""
import argparse
import csv
import os
import random
import shutil
from pathlib import Path

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_CLASSES = ["anger", "contempt", "disgust", "fear", "happy", "neutral", "sad", "surprise"]
RAF_NUMERIC = {1: "surprise", 2: "fear", 3: "disgust", 4: "happy", 5: "sad", 6: "anger", 7: "neutral"}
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


def parse_numeric_map(text):
    return {int(k): v.strip().lower() for k, v in (kv.split("=") for kv in text.split(","))}


def to_class(token, numeric_map, class_to_id):
    """Folder name / csv label -> (class id, class name). Raises ValueError if unknown."""
    t = str(token).strip().lower()
    name = numeric_map[int(t)] if t.lstrip("-").isdigit() and int(t) in numeric_map else ALIASES.get(t, t)
    if name not in class_to_id:
        raise ValueError(f"label '{token}' -> '{name}' is not one of {list(class_to_id)} "
                         f"(use --numeric-map / --classes)")
    return class_to_id[name], name


def find_root(src: Path) -> Path:
    if (src / "train").is_dir() and (src / "test").is_dir():
        return src
    for d in sorted(src.rglob("*")):
        if d.is_dir() and (d / "train").is_dir() and (d / "test").is_dir():
            return d
    raise FileNotFoundError(f"No folder containing both train/ and test/ found under {src.resolve()}")


def find_csv(root: Path, split: str):
    for p in sorted(root.rglob("*.csv")) + sorted(root.parent.glob("*.csv")):
        n = p.name.lower()
        if split in n and "label" in n:
            return p
    return None


def collect(root: Path, split: str, numeric_map, class_to_id):
    """[(image path, class id, class name)] for one source split."""
    split_dir = root / split
    items = []
    sub = [d for d in sorted(split_dir.iterdir()) if d.is_dir()]
    if sub:                                                   # layout A: class folders
        for d in sub:
            cid, cname = to_class(d.name, numeric_map, class_to_id)
            items += [(f, cid, cname) for f in sorted(d.iterdir()) if f.suffix.lower() in IMG_EXT]
        return items
    csv_path = find_csv(root, split)                          # layout B: flat folder + csv
    if csv_path is None:
        raise FileNotFoundError(f"{split_dir} has no class sub-folders and no '*{split}*label*.csv' was found")
    files = {f.name: f for f in split_dir.rglob("*") if f.suffix.lower() in IMG_EXT}
    with open(csv_path, newline="") as fh:
        for k, row in enumerate(csv.reader(fh)):
            if len(row) < 2:
                continue
            try:
                cid, cname = to_class(row[1], numeric_map, class_to_id)
            except ValueError:
                if k == 0:
                    continue                                  # header row
                raise
            f = files.get(Path(row[0]).name)
            if f is None:
                raise FileNotFoundError(f"{row[0]} (listed in {csv_path.name}) not found in {split_dir}")
            items.append((f, cid, cname))
    return items


def stratified_split(items, ratio, rng):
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
        stem = f"{prefix}{cname}_{f.stem}"
        out = img_dir / (stem + f.suffix.lower())
        if symlink:
            if out.is_symlink() or out.exists():
                out.unlink()
            os.symlink(f.resolve(), out)
        else:
            shutil.copy2(f, out)
        (lbl_dir / (stem + ".txt")).write_text(f"{cid} 0.5 0.5 1.0 1.0\n")


def make_preview(items, classes, path: Path, per_class=8, size=96, seed=0):
    """Contact sheet: one row per class with random training images -> check the label mapping by eye."""
    from PIL import Image, ImageDraw
    rng = random.Random(seed)
    rows = [(c, [it for it in items if it[1] == i]) for i, c in enumerate(classes)]
    rows = [(c, its) for c, its in rows if its]
    label_w = 110
    sheet = Image.new("RGB", (label_w + per_class * size, len(rows) * size), "white")
    draw = ImageDraw.Draw(sheet)
    for r, (c, its) in enumerate(rows):
        draw.text((6, r * size + size // 2 - 5), f"{c} ({len(its)})", fill="black")
        for k, (f, _, _) in enumerate(rng.sample(its, min(per_class, len(its)))):
            sheet.paste(Image.open(f).convert("RGB").resize((size, size)), (label_w + k * size, r * size))
    sheet.save(path, quality=90)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=Path("raf-db-dataset"))
    ap.add_argument("--dst", type=Path, default=Path("RAFDB_YOLO"))
    ap.add_argument("--classes", nargs="+", default=DEFAULT_CLASSES, help="class names; position = class id")
    ap.add_argument("--numeric-map", default=None,
                    help="numeric folder/csv labels, e.g. '1=surprise,2=fear,3=disgust,4=happy,5=sad,6=anger,7=neutral'")
    ap.add_argument("--val-ratio", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prefix", default="raf_")
    ap.add_argument("--symlink", action="store_true")
    ap.add_argument("--preview", action="store_true", help="write <dst>/mapping_preview.jpg")
    args, _ = ap.parse_known_args()

    if not args.src.is_dir():
        raise FileNotFoundError(f"Source directory not found: {args.src.resolve()}")
    if args.dst.exists():
        raise FileExistsError(f"Destination exists: {args.dst.resolve()} (remove it or choose another --dst)")

    classes = [c.strip().lower() for c in args.classes]
    class_to_id = {c: i for i, c in enumerate(classes)}
    numeric_map = parse_numeric_map(args.numeric_map) if args.numeric_map else RAF_NUMERIC
    root = find_root(args.src)
    print("source root:", root.resolve())
    print("numeric label mapping:", numeric_map)

    train_items = collect(root, "train", numeric_map, class_to_id)
    test_items = collect(root, "test", numeric_map, class_to_id)
    train_items, val_items = stratified_split(train_items, args.val_ratio, random.Random(args.seed))

    for name, items in (("train", train_items), ("valid", val_items), ("test", test_items)):
        write_split(items, args.dst / name, args.prefix, args.symlink)
        cnt = {c: 0 for c in classes}
        for _, cid, _ in items:
            cnt[classes[cid]] += 1
        print(f"{name:5s}: {len(items):6d} images | " + ", ".join(f"{k}:{v}" for k, v in cnt.items()))

    (args.dst / "data.yaml").write_text(
        "path: .\ntrain: train/images\nval: valid/images\ntest: test/images\n"
        f"nc: {len(classes)}\nnames: {classes}\n")
    if args.preview:
        make_preview(train_items, classes, args.dst / "mapping_preview.jpg")
        print("preview:", (args.dst / "mapping_preview.jpg").resolve())
    print(f"\nWrote YOLO dataset to {args.dst.resolve()}")


if __name__ == "__main__":
    main()
