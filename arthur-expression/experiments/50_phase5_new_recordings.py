# =====================================================================================
# Arthur, phase 5. I run the DEPLOYED model (HSEmotion zero-shot, 5 classes, 2 s mean, tau = 1.0) on new recordings.
# Self-contained: I paste this into ONE cell in a fresh Kaggle session. I need nothing from earlier cells.
# Inputs: the new recordings attached as Kaggle input, in the usual format (arthur_meeting_<PID>.json with
#   "segments" next to its video). A video WITHOUT a JSON is also fine: then I cannot score trials, so I run the
#   live tracker over the whole video and print a timeline instead.
# Install once:  !pip -q install hsemotion-onnx onnxruntime
# Outputs go to /kaggle/working/arthur_phase5, zipped, and I print the download path at the end.
# =====================================================================================
import io
import json
import math
import zipfile
import tempfile
import subprocess
import urllib.request            # hsemotion_onnx needs urllib.request imported first.
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
from PIL import Image
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
from huggingface_hub import hf_hub_download
from hsemotion_onnx.facial_emotions import HSEmotionRecognizer

# ---------------- Config ----------------
NEW_PERSONS = None                 # None = I take every PID I find under /kaggle/input that is not in SKIP; or a list like ["P04", "P05"].
SKIP = ("P01", "P02", "P03")  # already evaluated: I never process these again
TAU = 1.0                          # the deployed "unclear" threshold on the mean top1 - top2 logit
SKIP_S = 1.0                       # I ignore the first second of every prompted trial, as in every earlier evaluation
WINDOW_S, STRIDE_S, MIN_FRAMES = 2.0, 0.5, 4   # the live sliding window, for videos without a JSON
MAKE_RATING_SHEETS = True          # blind rating sheets + an empty rating key, so I can validate the labels later
MARGIN, ALIGN_EYES = 0.10, True    # the same crop as everywhere else
DEMO_CLASSES = ("neutral", "happy", "sad", "surprise", "angry")
CLASS_NAMES = ["neutral", "happy", "sad", "surprise", "fear", "disgust", "angry"]
NAME_TO_ID = {n: i for i, n in enumerate(CLASS_NAMES)}
VIDEO_EXT = (".webm", ".mp4", ".mov", ".mkv", ".avi")
INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working/arthur_phase5"); OUT.mkdir(parents=True, exist_ok=True)
VIDEO_DIR = OUT / "clips"; VIDEO_DIR.mkdir(exist_ok=True)

# ---------------- Models: YuNet + HSEmotion, both frozen ----------------
yunet = cv2.FaceDetectorYN.create(hf_hub_download("opencv/face_detection_yunet", "face_detection_yunet_2023mar.onnx"),
                                  "", (320, 320), 0.90)
hse = HSEmotionRecognizer(model_name="enet_b0_8_best_afew")
_order = [hse.idx_to_class[i] for i in range(len(hse.idx_to_class))]
_map = {"Anger": "angry", "Disgust": "disgust", "Fear": "fear", "Happiness": "happy",
        "Neutral": "neutral", "Sadness": "sad", "Surprise": "surprise"}
_keep = [i for i, n in enumerate(_order) if n in _map]
_ours = [NAME_TO_ID[_map[_order[i]]] for i in _keep]
_bdim = hse.ort_session.get_inputs()[0].shape[0]
HSE_BATCH = 1 if isinstance(_bdim, int) and _bdim == 1 else 32


def detect_single(detector, bgr):
    """I return one YuNet row (x, y, w, h, 5 landmarks, score), or None when there are 0 or more than 1 faces."""
    h, w = bgr.shape[:2]
    detector.setInputSize((w, h))
    _, dets = detector.detect(bgr)
    if dets is None or len(dets) != 1:
        return None
    return dets[0]


def align_crop(bgr, det, margin=MARGIN, align=ALIGN_EYES):
    """I cut a square crop centred on the YuNet box, with the eyes levelled, using the same geometry as everywhere else."""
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
    return Image.fromarray(cv2.cvtColor(rotated[y0:y0 + s, x0:x0 + s], cv2.COLOR_BGR2RGB))


def hse_logits(imgs, desc=None):
    """I return n x 7 logits in CLASS_NAMES order (contempt dropped)."""
    out = np.zeros((len(imgs), 7), dtype=np.float32)
    rng_ = range(0, len(imgs), HSE_BATCH)
    for s in (tqdm(rng_, desc=desc) if desc else rng_):
        arrs = [np.asarray(im.convert("RGB")) for im in imgs[s:s + HSE_BATCH]]
        _, scores = hse.predict_multi_emotions(arrs, logits=True)
        out[s:s + len(arrs), _ours] = scores[:, _keep]
    return out


def decide(S, restrict=DEMO_CLASSES, tau=TAU):
    """I apply the deployed rule to a block of frame logits: mean, argmax among the kept classes, margin against tau."""
    mean = S.mean(0).copy()
    mask = np.ones(7, bool); mask[[NAME_TO_ID[c] for c in restrict]] = False
    mean[mask] = -np.inf
    order = np.argsort(mean)[::-1]
    margin = float(mean[order[0]] - mean[order[1]])
    raw = CLASS_NAMES[order[0]]
    return (raw if margin >= tau else "unclear"), raw, margin


# ---------------- Finding the recordings ----------------
def find_recordings():
    """I return {pid: {"video": path, "segments": [...] or None}} for every recording under /kaggle/input."""
    found = {}
    for j in sorted(INPUT.rglob("*.json")):
        if "__MACOSX" in j.parts:
            continue
        try:
            meta = json.loads(j.read_text(encoding="utf-8-sig"))
        except Exception:
            continue
        if not isinstance(meta, dict) or "segments" not in meta:
            continue
        pid = j.stem.replace("arthur_meeting_", "").upper()
        vid = j.parent / str(meta.get("video", ""))
        if not vid.is_file():
            vids = [p for p in j.parent.iterdir() if p.suffix.lower() in VIDEO_EXT]
            if len(vids) == 1:
                vid = vids[0]
            else:
                vids = [p for p in vids if pid.lower() in p.stem.lower()]
                vid = vids[0] if len(vids) == 1 else None
        if vid is None:
            print(f"{pid}: JSON found but no matching video next to it, skipped")
            continue
        found[pid] = {"video": vid, "segments": meta["segments"], "json": j}
    claimed = {r["video"].resolve() for r in found.values()}
    for v in sorted(INPUT.rglob("*")):
        if v.suffix.lower() in VIDEO_EXT and v.resolve() not in claimed and "__MACOSX" not in v.parts:
            found[v.stem.upper()] = {"video": v, "segments": None, "json": None}
    return found


recordings = find_recordings()
pids = [p for p in recordings if (NEW_PERSONS is None and p not in SKIP) or (NEW_PERSONS is not None and p in NEW_PERSONS)]
if NEW_PERSONS:
    missing = [p for p in NEW_PERSONS if p not in recordings]
    if missing:
        raise FileNotFoundError(f"not found under /kaggle/input: {missing}; found {sorted(recordings)}")
if not pids:
    raise FileNotFoundError(f"no new recordings found; all I see is {sorted(recordings)}")
print("new recordings:", {p: ("trials" if recordings[p]["segments"] else "video only") for p in pids})


def clip_8fps(pid):
    dst = VIDEO_DIR / f"{pid}_8fps.mp4"
    if not dst.is_file():
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(recordings[pid]["video"]),
                        "-an", "-vf", "fps=8:start_time=0", "-c:v", "libx264", "-preset", "ultrafast",
                        "-pix_fmt", "yuv420p", str(dst)], check=True)
    return dst


def read_frames(pid, want):
    """I walk the 8 fps clip once and keep (meta row, crop) for every frame where want(t) returns a segment or True."""
    cap = cv2.VideoCapture(str(clip_8fps(pid)))
    fps = cap.get(cv2.CAP_PROP_FPS) or 8.0
    meta, imgs, idx = [], [], -1
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            idx += 1
            t = idx / fps
            seg = want(t)
            if not seg:
                continue
            det = detect_single(yunet, bgr)
            row = {"frame": idx, "t": round(t, 3), "face": det is not None}
            if isinstance(seg, dict):
                row.update(trial=seg["trial"], prompt=seg["prompt"])
            meta.append(row)
            if det is not None:
                imgs.append(align_crop(bgr, det))
    finally:
        cap.release()
    return pd.DataFrame(meta), imgs


# ---------------- Per person ----------------
per_trial, summary, timelines, crops = [], [], {}, {}
for pid in pids:
    rec = recordings[pid]
    if rec["segments"]:
        segs = [s for s in rec["segments"] if s["prompt"] != "speaking"]
        meta, imgs = read_frames(pid, lambda t: next((s for s in segs if s["start_s"] + SKIP_S <= t < s["end_s"]), None))
    else:
        meta, imgs = read_frames(pid, lambda t: True)
    crops[pid] = (meta, imgs)
    cache = OUT / f"hse_logits_{pid}.npz"
    if cache.is_file() and len(np.load(cache)["S"]) == len(imgs):
        S = np.load(cache)["S"]
    else:
        S = hse_logits(imgs, desc=f"HSEmotion {pid}")
        np.savez_compressed(cache, S=S)
    face = meta.loc[meta.face].reset_index(drop=True)
    no_face = 1 - meta.face.mean() if len(meta) else float("nan")

    if rec["segments"]:
        rows = []
        for t, part in face.groupby("trial", sort=True):
            label, raw, margin = decide(S[part.index.to_numpy()])
            label7, raw7, margin7 = decide(S[part.index.to_numpy()], restrict=CLASS_NAMES, tau=0.0)
            prompt = part.prompt.iloc[0]
            rows.append({"person": pid, "trial": int(t), "prompt": prompt, "n_frames": len(part),
                         "decision": label, "raw": raw, "margin": round(margin, 3),
                         "correct_vs_prompt": raw == prompt, "decided": label != "unclear",
                         "correct_if_decided": (label == prompt) if label != "unclear" else None,
                         "raw_7cls": raw7, "correct_7cls_vs_prompt": raw7 == prompt})
        df = pd.DataFrame(rows)
        per_trial.append(df)
        dec = df[df.decided]
        summary.append({"person": pid, "mode": "trials", "trials": len(df),
                        "acc_5cls_vs_prompt": round(df.correct_vs_prompt.mean(), 3),
                        "acc_7cls_vs_prompt": round(df.correct_7cls_vs_prompt.mean(), 3),
                        "decided_at_tau": f"{len(dec)}/{len(df)}", "coverage": round(len(dec) / len(df), 3),
                        "acc_among_decided": round(dec.correct_if_decided.mean(), 3) if len(dec) else float("nan"),
                        "no_face_frames": round(no_face, 3)})
        print(f"\n==== {pid}: {len(df)} prompted trials (labels = prompts, NOT yet human-validated) ====")
        print(df[["trial", "prompt", "decision", "raw", "margin", "correct_vs_prompt"]].to_string(index=False))
    else:
        # No JSON: I simulate the live tracker, one decision per 0.5 s on a 2 s window.
        ts = face.t.to_numpy(); rows = []
        if len(ts):
            for w0 in np.arange(ts.min(), ts.max() - WINDOW_S + 1e-9, STRIDE_S):
                m = (ts >= w0) & (ts < w0 + WINDOW_S)
                if m.sum() < MIN_FRAMES:
                    rows.append({"person": pid, "t": round(w0 + WINDOW_S, 2), "label": "no_face", "raw": "", "margin": np.nan})
                    continue
                label, raw, margin = decide(S[np.where(m)[0]])
                rows.append({"person": pid, "t": round(w0 + WINDOW_S, 2), "label": label, "raw": raw, "margin": round(margin, 3)})
        tl = pd.DataFrame(rows); timelines[pid] = tl
        shares = tl.label.value_counts(normalize=True).round(3).to_dict() if len(tl) else {}
        summary.append({"person": pid, "mode": "video only", "trials": 0, "acc_5cls_vs_prompt": np.nan,
                        "acc_7cls_vs_prompt": np.nan, "decided_at_tau": "", "coverage": round(float((tl.label.isin(DEMO_CLASSES)).mean()), 3) if len(tl) else np.nan,
                        "acc_among_decided": np.nan, "no_face_frames": round(no_face, 3)})
        print(f"\n==== {pid}: video only, {len(tl)} live windows; label shares {shares} ====")
        # I print the timeline compressed: one entry per run of identical labels.
        runs, last = [], None
        for _, r in tl.iterrows():
            if r.label != last:
                runs.append(f"{r.t:6.1f}s {r.label}"); last = r.label
        print("  " + " | ".join(runs[:60]) + (" ..." if len(runs) > 60 else ""))

summary = pd.DataFrame(summary)
print("\n==== Summary (deployed rule: 5 classes, mean over trial, tau = 1.0) ====")
print(summary.to_string(index=False))
if per_trial:
    allt = pd.concat(per_trial, ignore_index=True)
    dec = allt[allt.decided]
    print(f"\nAll new trial persons together: {allt.correct_vs_prompt.sum()}/{len(allt)} correct vs prompt (5 classes), "
          f"decided {len(dec)}/{len(allt)}, {dec.correct_if_decided.mean():.3f} correct among decided")
    print("\nPer prompted class (vs prompt): recall = correct / prompted, precision = correct / predicted")
    rows = []
    for c in DEMO_CLASSES:
        prompted, predicted = allt[allt.prompt == c], allt[allt.raw == c]
        rows.append({"class": c, "prompted": len(prompted), "recall": round(prompted.correct_vs_prompt.mean(), 3) if len(prompted) else np.nan,
                     "predicted": len(predicted), "precision": round(predicted.correct_vs_prompt.mean(), 3) if len(predicted) else np.nan})
    print(pd.DataFrame(rows).to_string(index=False))
    allt.to_csv(OUT / "per_trial_new_persons.csv", index=False)
summary.to_csv(OUT / "summary_new_persons.csv", index=False)
for pid, tl in timelines.items():
    tl.to_csv(OUT / f"timeline_{pid}.csv", index=False)

# ---------------- Blind rating sheets for the new trial persons, so I can validate the labels later ----------------
trial_pids = [p for p in pids if recordings[p]["segments"]]
if MAKE_RATING_SHEETS and trial_pids:
    RATING_SEED = 11
    items = []
    for pid in trial_pids:
        meta, imgs = crops[pid]
        face = meta.loc[meta.face].reset_index(drop=True)
        for t, part in face.groupby("trial", sort=True):
            pos = part.index.to_numpy()
            picks = pos[np.round(np.array([0.25, 0.5, 0.75]) * (len(pos) - 1)).astype(int)]
            items.append({"person": pid, "trial": int(t), "prompt": part.prompt.iloc[0], "frames": picks.tolist()})
    perm = np.random.default_rng(RATING_SEED).permutation(len(items))
    key = pd.DataFrame([{"item": k + 1, **items[i]} for k, i in enumerate(perm)])
    tag = "_".join(trial_pids)
    key.drop(columns="frames").assign(manual1="").to_csv(OUT / f"rating_key_{tag}.csv", index=False)
    PER_SHEET = 6
    for s in range(0, len(key), PER_SHEET):
        chunk = key.iloc[s:s + PER_SHEET]
        fig, axes = plt.subplots(len(chunk), 3, figsize=(7.5, 2.5 * len(chunk)))
        axes = np.atleast_2d(axes)
        for r, (_, row) in enumerate(chunk.iterrows()):
            imgs = crops[row["person"]][1]
            for c, fi in enumerate(row["frames"]):
                axes[r, c].imshow(imgs[fi]); axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
            axes[r, 0].set_ylabel(f"item {row['item']}", fontsize=13, fontweight="bold")
        fig.suptitle(f"Rate: neutral / happy / sad / surprise / angry / unclear  (a/b = torn, x? = unsure)   sheet {s // PER_SHEET + 1}")
        plt.tight_layout(); fig.savefig(OUT / f"rating_sheet_{tag}_{s // PER_SHEET + 1}.png", dpi=110); plt.close(fig)
    print(f"\n{len(key)} rating items -> sheets rating_sheet_{tag}_*.png and the key rating_key_{tag}.csv (fill manual1, as before).")

# ---------------- Bundle ----------------
zip_path = OUT / "arthur_phase5_results.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(OUT.glob("*")):
        if p.suffix in (".csv", ".png", ".md"):
            z.write(p, p.name)
print(f"\nDOWNLOAD -> Kaggle right panel: Output -> {zip_path}")
print("Note: the rating sheets contain faces; keep them private, never in the repo.")
