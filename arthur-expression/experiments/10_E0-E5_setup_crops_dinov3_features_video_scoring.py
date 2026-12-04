# =====================================================================================
# Arthur, experiment 2. I use one crop function for everything, I cache the features, and I try a neutral calibration.
# I paste each "# %% Cell" block as its own Kaggle cell. It works in a fresh session
# (E0 rebuilds the split and loads DINOv3, YuNet and the P02/P03 recordings) and also in a session
# where my original notebook already ran (then E0 skips what is already loaded).
# =====================================================================================

# %% Cell E0: I set up the same split, the backbone, the face detector and the recordings. I skip anything that is already in memory.
import os
import json
import tempfile
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
from IPython.display import display

INPUT = Path("/kaggle/input")
OUTPUT_ROOT = Path("/kaggle/working/furhat_emotion")
CSV_PATH = globals().get("CSV_PATH")
IMAGE_ROOT = globals().get("IMAGE_ROOT")
MODEL_DIR = globals().get("MODEL_DIR")
MODEL_ID = globals().get("MODEL_ID", "facebook/dinov3-vits16-pretrain-lvd1689m")
SEED = globals().get("SEED", 42)
BATCH_SIZE = globals().get("BATCH_SIZE", 16)
CLASS_NAMES = ["neutral", "happy", "sad", "surprise", "fear", "disgust", "angry"]
LABELS = list(range(len(CLASS_NAMES)))

# --- Data and split. I copied the logic of my original cell 4 line by line, so the split is exactly the same one. ---
if "faces" not in globals() or "train" not in globals():
    from sklearn.model_selection import train_test_split

    def find_sheet():
        if CSV_PATH is not None:
            sheet = Path(CSV_PATH)
            if not sheet.is_file():
                raise FileNotFoundError(f"Check CSV_PATH: {sheet}")
            return sheet
        matches = sorted(p for p in INPUT.rglob("dataset_sheet.csv") if "__MACOSX" not in p.parts)
        if len(matches) != 1:
            raise ValueError(f"Found {len(matches)} dataset_sheet.csv files: {matches}. "
                             "Attach the extracted Assignment 1 data or set CSV_PATH.")
        return matches[0]

    def find_face(root, csv_key):
        key = Path(csv_key.replace("\\", "/"))
        if key.is_absolute() or ".." in key.parts or not key.name:
            raise ValueError(f"Expected a relative image path in the CSV: {csv_key}")
        prefixes = {"diffusionemotion_s_cropped", "difussionemotion_s_cropped", "cropped"}
        tail = Path(*key.parts[1:]) if key.parts[0].lower() in prefixes else key
        candidates = (root / key, root / "cropped" / tail, root / "DiffusionEmotion_S_cropped" / tail,
                      root / "DifussionEmotion_S_cropped" / tail, root / tail, root / "cropped" / key,
                      root / "cropped" / tail.parent / tail, root / tail.parent / tail)
        return next((path.resolve() for path in candidates if path.is_file()), None)

    sheet = find_sheet()
    root = Path(IMAGE_ROOT) if IMAGE_ROOT is not None else sheet.parent
    rows = pd.read_csv(sheet, encoding="utf-8-sig")
    labels = pd.to_numeric(rows["expression"], errors="raise")
    if not labels.isin(LABELS).all():
        raise ValueError("Unexpected expression IDs.")
    rows = rows.assign(csv_path=rows["subDirectory_filePath"].str.strip().str.replace("\\", "/", regex=False),
                       expression=labels.astype(int))
    rows["emotion_label"] = rows["expression"].map(dict(enumerate(CLASS_NAMES)))
    rows["resolved_path"] = [find_face(root, key) for key in rows["csv_path"]]
    rows["available"] = rows["resolved_path"].notna()
    faces = rows.loc[rows["available"]].reset_index(drop=True).copy()
    if faces["resolved_path"].duplicated().any():
        raise ValueError("More than one CSV row resolves to the same image.")
    indices = np.arange(len(faces))
    y = faces["expression"].to_numpy()
    trainval, test = train_test_split(indices, test_size=0.15, stratify=y, random_state=SEED)
    train, val = train_test_split(trainval, test_size=0.15 / 0.85, stratify=y[trainval], random_state=SEED)
    split_ids = {"train": train, "val": val, "test": test}
    print(f"CSV: {sheet} | usable {len(faces)}/{len(rows)} | split "
          f"{ {k: len(v) for k, v in split_ids.items()} }")

if "out" not in globals():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="exp2-", dir=OUTPUT_ROOT))
print("Run directory:", out)

# --- Backbone. I copied the logic of my original cell 7. ---
if "model" not in globals() or "processor" not in globals():
    import torch
    from transformers import AutoImageProcessor, AutoModel
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if MODEL_DIR is not None:
        model_source, load_args = str(Path(MODEL_DIR)), {"local_files_only": True}
    else:
        token = os.environ.get("HF_TOKEN")
        if not token:
            from kaggle_secrets import UserSecretsClient
            token = UserSecretsClient().get_secret("HF_TOKEN")
        model_source, load_args = MODEL_ID, {"token": token}
    processor = AutoImageProcessor.from_pretrained(model_source, **load_args)
    model = AutoModel.from_pretrained(model_source, **load_args).to(device).eval()
    model.requires_grad_(False)
    if model.config.model_type != "dinov3_vit" or model.config.hidden_size != 384:
        raise ValueError("Expected the DINOv3 ViT-S/16 checkpoint.")
print("Backbone:", model.config.model_type, "| hidden", model.config.hidden_size, "| device", device)

# --- YuNet face detector ---
if "yunet" not in globals():
    from huggingface_hub import hf_hub_download
    weights = hf_hub_download("opencv/face_detection_yunet", "face_detection_yunet_2023mar.onnx")
    yunet = cv2.FaceDetectorYN.create(weights, "", (320, 320), 0.90)

# --- P02 / P03 recordings. I copied the logic of my original cell 22. ---
if "recordings" not in globals():
    recordings = {}
    for person in ["P02", "P03"]:
        matches = list(INPUT.rglob(f"arthur_meeting_{person}.json"))
        if len(matches) != 1:
            raise ValueError(f"{person}: expected 1 JSON file, found {len(matches)}")
        meta = json.loads(matches[0].read_text(encoding="utf-8-sig"))
        video_file = matches[0].parent / meta["video"]
        if not video_file.is_file():
            raise FileNotFoundError(f"Missing video: {video_file}")
        recordings[person] = {"video": video_file, "segments": meta["segments"]}
print("Recordings:", {p: len(r["segments"]) for p, r in recordings.items()})


# %% Cell E1: I write one crop function and I use it for both the dataset images and the video frames.
import math
from PIL import Image

MARGIN = 0.10       # I add this much context around the YuNet box, as a fraction of its size. I tried 0.0 / 0.1 / 0.2.
ALIGN_EYES = True   # I rotate the face so the two eyes are level before I crop.


def detect_single(detector, bgr):
    """I return one YuNet row (x, y, w, h, 5 landmarks, score), or None when there are 0 or more than 1 faces."""
    h, w = bgr.shape[:2]
    detector.setInputSize((w, h))
    _, dets = detector.detect(bgr)
    if dets is None or len(dets) != 1:
        return None
    return dets[0]


def align_crop(bgr, det, margin=MARGIN, align=ALIGN_EYES):
    """I cut a square crop centred on the YuNet box, with the eyes levelled, using the same geometry for every source."""
    x, y, w, h = map(float, det[:4])
    cx, cy = x + w / 2, y + h / 2
    side = max(w, h) * (1 + 2 * margin)
    angle = 0.0
    if align:
        rx, ry, lx, ly = map(float, det[4:8])        # YuNet gives me the right eye and the left eye in image coordinates.
        angle = math.degrees(math.atan2(ly - ry, lx - rx))
        if angle > 90:
            angle -= 180
        elif angle < -90:
            angle += 180
    pad = int(math.ceil(side))                       # I pad this much so the crop never leaves the image.
    padded = cv2.copyMakeBorder(bgr, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    centre = (cx + pad, cy + pad)
    M = cv2.getRotationMatrix2D(centre, angle, 1.0)  # In OpenCV a positive angle rotates counter-clockwise on screen.
    rotated = cv2.warpAffine(padded, M, (padded.shape[1], padded.shape[0]), flags=cv2.INTER_LINEAR)
    s = int(round(side))
    x0, y0 = int(round(centre[0] - side / 2)), int(round(centre[1] - side / 2))
    crop = rotated[y0:y0 + s, x0:x0 + s]
    return Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))


# %% Cell E2: I compare the stored crops with YuNet re-crops, two layers each, and I cache the features on disk.
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm
import matplotlib.pyplot as plt

LAYERS = {"last": None, "blk9": 9}   # None means the final normed output; an int k means the output of block k passed through model.norm.


def encode_patch2x2(images, layers=LAYERS):
    """I return one patch_2x2 vector (4 x hidden) per image for each requested layer, L2-normalised."""
    batch = processor(images=images, return_tensors="pt").to(device)
    result = {}
    with torch.inference_mode():
        output = model(**batch, output_hidden_states=True)
        n_layers = model.config.num_hidden_layers
        if len(output.hidden_states) != n_layers + 1:
            raise ValueError(f"Expected {n_layers + 1} hidden states, got {len(output.hidden_states)}")
        height, width = batch["pixel_values"].shape[-2:]
        step = model.config.patch_size
        gh, gw = height // step, width // step
        start = 1 + model.config.num_register_tokens
        for name, k in layers.items():
            hs = output.last_hidden_state if k is None else model.norm(output.hidden_states[k])
            patch = hs[:, start:]
            if patch.shape[1] != gh * gw:
                raise ValueError("Unexpected patch grid.")
            grid = patch.reshape(len(images), gh, gw, -1)
            quarters = [part.mean(dim=(1, 2)) for band in grid.tensor_split(2, dim=1)
                        for part in band.tensor_split(2, dim=2)]
            result[name] = F.normalize(torch.cat(quarters, dim=1), dim=-1).float().cpu().numpy()
    return result


def extract_from_images(images, desc):
    parts = {}
    for s in tqdm(range(0, len(images), BATCH_SIZE), desc=desc):
        for k, v in encode_patch2x2(images[s:s + BATCH_SIZE]).items():
            parts.setdefault(k, []).append(v)
    return {k: np.concatenate(v) for k, v in parts.items()}


def load_crops(ids, desc):
    """I return (stored crops, YuNet re-crops, ids where YuNet failed and I reused the stored crop)."""
    stored, recropped, fallback = [], [], []
    for idx in tqdm(ids, desc=desc):
        path = faces.at[int(idx), "resolved_path"]
        with Image.open(path) as im:
            stored.append(im.convert("RGB"))
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        det = None if bgr is None else detect_single(yunet, bgr)
        if det is None:
            fallback.append(int(idx))
            recropped.append(stored[-1])
        else:
            recropped.append(align_crop(bgr, det))
    return stored, recropped, fallback


CROPS = ("stored", "yunet")
feat_train, feat_val = {}, {}
for split_name, ids, store in (("train", train, feat_train), ("val", val, feat_val)):
    stored_imgs, yunet_imgs, fb = load_crops(ids, f"crop {split_name}")
    print(f"{split_name}: YuNet failed on {len(fb)}/{len(ids)} images (stored crop reused there)")
    for crop_name, imgs in (("stored", stored_imgs), ("yunet", yunet_imgs)):
        for layer, arr in extract_from_images(imgs, f"{split_name} {crop_name}").items():
            store[(crop_name, layer)] = arr
    if split_name == "val":
        val_stored, val_yunet, val_fallback = stored_imgs, yunet_imgs, fb

np.savez_compressed(out / "exp2_features.npz",
                    **{f"train_{c}_{l}": v for (c, l), v in feat_train.items()},
                    **{f"val_{c}_{l}": v for (c, l), v in feat_val.items()},
                    y_train=y[train], y_val=y[val], margin=MARGIN, align=ALIGN_EYES)
print({k: v.shape for k, v in feat_train.items()})

# I look at the crops: stored (top) versus YuNet re-crop (bottom), and I choose MARGIN by eye.
show = [i for i in range(len(val)) if int(val[i]) not in val_fallback][:6]
fig, axes = plt.subplots(2, len(show), figsize=(2.2 * len(show), 4.6))
for col, i in enumerate(show):
    axes[0, col].imshow(val_stored[i])
    axes[1, col].imshow(val_yunet[i])
    axes[0, col].set_title(faces.at[int(val[i]), "emotion_label"], fontsize=9)
    for ax in axes[:, col]:
        ax.set_xticks([]); ax.set_yticks([])
axes[0, 0].set_ylabel("stored"); axes[1, 0].set_ylabel(f"yunet m={MARGIN}")
plt.tight_layout(); plt.show()


# %% Cell E3: I train a head on every (crop, layer) feature set and I compare them on the validation split.
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, f1_score

HEAD_KINDS = ("svm", "logreg")


def make_head(kind):
    if kind == "svm":
        clf = LinearSVC(C=1.0, class_weight="balanced", max_iter=10000, random_state=SEED)
    else:
        clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000)
    return make_pipeline(StandardScaler(), clf)


heads2, rows = {}, []
for (crop_name, layer), Xtr in feat_train.items():
    for kind in HEAD_KINDS:
        head = make_head(kind).fit(Xtr, y[train])
        heads2[(crop_name, layer, kind)] = head
        pred = head.predict(feat_val[(crop_name, layer)])
        rows.append({"crop": crop_name, "layer": layer, "head": kind, "n": len(val),
                     "val_acc": accuracy_score(y[val], pred),
                     "val_macro_f1": f1_score(y[val], pred, labels=LABELS, average="macro", zero_division=0)})
val_table = pd.DataFrame(rows).sort_values("val_macro_f1", ascending=False, kind="stable")
val_table.to_csv(out / "exp2_validation.csv", index=False)
display(val_table.round(4))
# (stored, last, svm) is my run 1 again: same crops, same layer, same head, so it should give about 0.75 / 0.64.


# %% Cell E4: I extract per-frame features for P02 / P03 with the SAME crop function and I cache them once.
VIDEO_DIR = Path("/kaggle/working/arthur_exp2_video"); VIDEO_DIR.mkdir(exist_ok=True)
SKIP_S = 1.0   # I ignore the first second of every trial, as before.


def clip_8fps(person):
    dst = VIDEO_DIR / f"{person}_8fps.mp4"
    if not dst.is_file():
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(recordings[person]["video"]),
                        "-an", "-vf", "fps=8:start_time=0", "-c:v", "libx264", "-preset", "ultrafast",
                        "-pix_fmt", "yuv420p", str(dst)], check=True)
    return dst


def frames_for(person):
    """I make one metadata row for every frame inside a scored trial window, and features only for frames with exactly one face."""
    segs = [s for s in recordings[person]["segments"] if s["prompt"] != "speaking"]
    cap = cv2.VideoCapture(str(clip_8fps(person)))
    fps = cap.get(cv2.CAP_PROP_FPS)
    meta, crops, idx = [], [], -1
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            idx += 1
            t = idx / fps
            seg = next((s for s in segs if s["start_s"] + SKIP_S <= t < s["end_s"]), None)
            if seg is None:
                continue
            det = detect_single(yunet, bgr)
            meta.append({"trial": seg["trial"], "prompt": seg["prompt"], "frame": idx,
                         "t": round(t, 3), "face": det is not None})
            if det is not None:
                crops.append(align_crop(bgr, det))
    finally:
        cap.release()
    df = pd.DataFrame(meta)
    feats = extract_from_images(crops, f"{person} frames")
    return df, feats


video = {}
for person in ("P02", "P03"):
    df, feats = frames_for(person)
    video[person] = (df, feats)
    np.savez_compressed(VIDEO_DIR / f"{person}_features.npz", **feats)
    df.to_csv(VIDEO_DIR / f"{person}_frames.csv", index=False)
    print(person, "| trial-window frames:", len(df), "| one face:", int(df.face.sum()),
          "| trials:", df.trial.nunique())


# %% Cell E5: I score the clips: raw frame accuracy plus a trial decision, with and without neutral calibration.
NAME_TO_ID = {n: i for i, n in enumerate(CLASS_NAMES)}
UNKNOWN_MARGIN = 0.0   # I call a trial "unknown" when the mean top1 minus top2 score is below this. 0 means I always decide.


def decision_scores(head, X):
    """I return n x 7 scores in CLASS_NAMES order, for either head type."""
    clf = head.steps[-1][1]
    if list(clf.classes_) != LABELS:
        raise ValueError("Unexpected class order.")
    return head.decision_function(X)


def score_person(person, crop_name, layer, kind, calib_trial=None):
    df, feats = video[person]
    X = feats[layer].copy()                                # The video frames are always YuNet crops.
    face = df.loc[df.face].reset_index(drop=True)          # These rows line up with X.
    if calib_trial is not None:
        mask = face.trial.eq(calib_trial).to_numpy()
        if mask.sum() < 5:
            raise ValueError(f"{person}: too few one-face frames in calibration trial {calib_trial}")
        mu_person = X[mask].mean(0)
        Xtr = feat_train[(crop_name, layer)]
        mu_train_neutral = Xtr[y[train] == NAME_TO_ID["neutral"]].mean(0)
        X = X - mu_person + mu_train_neutral
        X /= np.linalg.norm(X, axis=1, keepdims=True)
    S = decision_scores(heads2[(crop_name, layer, kind)], X)
    face = face.assign(pred=S.argmax(1))
    rows = []
    for trial, part in face.groupby("trial", sort=True):
        if trial == calib_trial:
            continue
        mean = S[part.index.to_numpy()].mean(0)
        order = np.argsort(mean)[::-1]
        margin = mean[order[0]] - mean[order[1]]
        decision = CLASS_NAMES[order[0]] if margin >= UNKNOWN_MARGIN else "unknown"
        prompt = part.prompt.iloc[0]
        rows.append({"person": person, "trial": trial, "prompt": prompt, "decision": decision,
                     "correct": decision == prompt, "frames": len(part),
                     "frame_acc": float((part.pred.to_numpy() == NAME_TO_ID[prompt]).mean()),
                     "margin": round(float(margin), 3)})
    return pd.DataFrame(rows)


def first_neutral_trial(person):
    return next(s["trial"] for s in recordings[person]["segments"] if s["prompt"] == "neutral")


summary, details = [], {}
for (crop_name, layer, kind) in heads2:
    for calib in (False, True):
        parts = []
        for person in video:
            ct = first_neutral_trial(person)
            # Without calibration I still drop the calibration trial, so both rows score the same 14 trials.
            d = score_person(person, crop_name, layer, kind, calib_trial=ct if calib else None)
            parts.append(d if calib else d.loc[d.trial != ct])
        d = pd.concat(parts, ignore_index=True)
        key = (crop_name, layer, kind, "neutral-calibrated" if calib else "as-is")
        details[key] = d
        per_class = d.groupby("prompt").correct.sum().reindex(sorted(d.prompt.unique()), fill_value=0)
        summary.append({"crop": crop_name, "layer": layer, "head": kind, "calibration": key[3],
                        "trials_correct": int(d.correct.sum()), "trials": len(d),
                        "frame_acc": round(float(d.frame_acc.mean()), 3),
                        **{f"{c}_ok": int(v) for c, v in per_class.items()}})
summary = pd.DataFrame(summary).sort_values(["trials_correct", "frame_acc"], ascending=False, kind="stable")
summary.to_csv(VIDEO_DIR / "exp2_video_summary.csv", index=False)
display(summary)
# The row (stored, last, svm, as-is) is my run-1 condition: dataset crops for training, YuNet crops for the video.

best_key = tuple(summary.iloc[0][["crop", "layer", "head", "calibration"]])
print("Best configuration:", best_key)
display(details[best_key].sort_values(["person", "trial"]))
