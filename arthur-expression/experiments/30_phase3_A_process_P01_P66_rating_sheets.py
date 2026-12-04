# =====================================================================================
# Arthur, phase 3. P03 trains, P01 is my development person, P66 is the sealed final test.
# Before these cells, in the same session, I run from the earlier files: E0, E1, E2, E4, E6.
#   I do not need E3 / E5 / E8 / E9 / E10. (E0 rebuilds the split, E2 the DiffusionFER features,
#   E4 the P02/P03 frame features, and E6 defines the fit/score helpers and X_syn / y_syn.)
# PART A: I process P01 + P66 and I make the rating sheets plus rating_key_P01_P66.csv. I fill in manual1, upload it, then I run part B.
# =====================================================================================

# %% Cell F0: I check the prerequisites and I define the helpers (finding a recording, crops, HSEmotion, rating parser).
import json
import zipfile
import tempfile
import urllib.request            # hsemotion_onnx needs urllib.request to be imported first.
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
from PIL import Image
from IPython.display import display

_need = ["INPUT", "recordings", "yunet", "detect_single", "align_crop", "extract_from_images", "frames_for",
         "clip_8fps", "VIDEO_DIR", "SKIP_S", "video", "X_syn", "y_syn", "make_head", "decision_scores",
         "person_arrays", "trial_table", "CLASS_NAMES", "NAME_TO_ID", "LABELS"]
_missing = [n for n in _need if n not in globals()]
if _missing:
    raise RuntimeError(f"Run E0, E1, E2, E4, E6 first. Missing: {_missing}")
PHASE_DIR = Path("/kaggle/working/arthur_phase3"); PHASE_DIR.mkdir(parents=True, exist_ok=True)
VIDEO_EXT = (".webm", ".mp4", ".mov", ".mkv", ".avi")


def locate_recording(pid):
    """I find arthur_meeting_<pid>.json (or any JSON with 'segments' in a folder/file named after pid) and its video."""
    jsons = [p for p in INPUT.rglob("*.json") if "__MACOSX" not in p.parts
             and (pid.lower() in p.stem.lower() or pid.lower() in p.parent.name.lower())]
    if not jsons:
        zips = [p for p in INPUT.rglob("*.zip") if pid.lower() in p.stem.lower()]
        if len(zips) == 1:
            unpack = Path(tempfile.mkdtemp(prefix=f"{pid}_", dir="/kaggle/working"))
            with zipfile.ZipFile(zips[0]) as z:
                z.extractall(unpack)
            jsons = [p for p in unpack.rglob("*.json") if "__MACOSX" not in p.parts]
    jsons.sort(key=lambda p: (p.name.lower() != f"arthur_meeting_{pid}.json".lower(), str(p)))
    for j in jsons:
        try:
            meta = json.loads(j.read_text(encoding="utf-8-sig"))
        except Exception:
            continue
        if not isinstance(meta, dict) or "segments" not in meta:
            continue
        vid = j.parent / str(meta.get("video", ""))
        if not vid.is_file():
            vids = [p for p in j.parent.iterdir() if p.suffix.lower() in VIDEO_EXT]
            if len(vids) != 1:
                raise FileNotFoundError(f"{pid}: JSON {j} found but video ambiguous/missing: {vids}")
            vid = vids[0]
        return {"video": vid, "segments": meta["segments"], "json": j}
    raise FileNotFoundError(f"{pid}: no manifest JSON with 'segments' found under {INPUT} (looked for *{pid}*)")


def trial_crops(person):
    """I return the frames inside the scored windows as (meta DataFrame, PIL crops of the one-face frames), with the same crop as E4."""
    segs = [s for s in recordings[person]["segments"] if s["prompt"] != "speaking"]
    cap = cv2.VideoCapture(str(clip_8fps(person)))
    fps = cap.get(cv2.CAP_PROP_FPS)
    meta, imgs, idx = [], [], -1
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
            meta.append({"trial": seg["trial"], "prompt": seg["prompt"], "frame": idx, "t": round(t, 3),
                         "face": det is not None})
            if det is not None:
                imgs.append(align_crop(bgr, det))
    finally:
        cap.release()
    return pd.DataFrame(meta), imgs


# --- HSEmotion as an optional reference rater. I skip it quietly if the package is not installed. ---
try:
    from hsemotion_onnx.facial_emotions import HSEmotionRecognizer
    hse = HSEmotionRecognizer(model_name="enet_b0_8_best_afew")
    _order = [hse.idx_to_class[i] for i in range(len(hse.idx_to_class))]
    _map = {"Anger": "angry", "Disgust": "disgust", "Fear": "fear", "Happiness": "happy",
            "Neutral": "neutral", "Sadness": "sad", "Surprise": "surprise"}
    _keep = [i for i, n in enumerate(_order) if n in _map]
    _ours = [NAME_TO_ID[_map[_order[i]]] for i in _keep]
    _bdim = hse.ort_session.get_inputs()[0].shape[0]
    HSE_BATCH = 1 if isinstance(_bdim, int) and _bdim == 1 else 32
    HSE_OK = True
except Exception as e:                      # noqa: BLE001
    print("HSEmotion unavailable (pip install hsemotion-onnx onnxruntime; internet on). Reference rows skipped:", e)
    HSE_OK = False


def hse_logits(imgs):
    out = np.full((len(imgs), len(CLASS_NAMES)), -np.inf, dtype=np.float32)
    for s in range(0, len(imgs), HSE_BATCH):
        arrs = [np.asarray(im.convert("RGB")) for im in imgs[s:s + HSE_BATCH]]
        _, scores = hse.predict_multi_emotions(arrs, logits=True)
        out[s:s + len(arrs), _ours] = scores[:, _keep]
    return out


def hse_trials(person):
    """I compute HSEmotion zero-shot per-trial decisions for one person, with the same mean-logit rule as the DINO heads."""
    df_c, imgs = crops[person]
    S = hse_logits(imgs)
    face = df_c.loc[df_c.face].reset_index(drop=True)
    pred = S.argmax(1)
    rows = []
    for t, part in face.groupby("trial", sort=True):
        mean = S[part.index.to_numpy()].mean(0)
        order = np.argsort(mean)[::-1]
        prompt = part.prompt.iloc[0]
        rows.append({"person": person, "trial": int(t), "prompt": prompt, "decision": CLASS_NAMES[order[0]],
                     "correct": CLASS_NAMES[order[0]] == prompt,
                     "frame_acc": float((pred[part.index] == NAME_TO_ID[prompt]).mean()),
                     "margin": round(float(mean[order[0]] - mean[order[1]]), 3)})
    return pd.DataFrame(rows)


def parse_rating(s):
    """I parse one rating: 'angry' -> ('angry', False); 'sad/neutral' -> ('sad', True); 'neutral?' -> ('neutral', True); blank -> (None, True)."""
    s = "" if pd.isna(s) else str(s).strip().lower()
    if not s:
        return None, True
    unsure = ("?" in s) or ("/" in s)
    first = s.replace("?", "").split("/")[0].strip()
    return first, unsure


if "crops" not in globals():
    crops = {}
if "hse_table" not in globals():
    hse_table = pd.DataFrame(columns=["person", "trial", "prompt", "decision", "correct", "frame_acc", "margin"])
print("F0 ok | persons with features:", tuple(video), "| HSEmotion:", HSE_OK)


MAKE_RATING_SHEETS = True
# %% Cell F1: I add P01 and P66 (recording, 8 fps clip, DINO features, crops, HSEmotion) and I make the rating sheets. No model output yet.
import matplotlib.pyplot as plt

NEW_PERSONS = ("P01", "P66")
for pid in NEW_PERSONS:
    if pid not in recordings:
        rec = locate_recording(pid)
        recordings[pid] = {"video": rec["video"], "segments": rec["segments"]}
        print(pid, "manifest:", rec["json"], "| video:", rec["video"].name, "| segments:", len(rec["segments"]))
    if pid not in video:
        df_v, feats = frames_for(pid)
        video[pid] = (df_v, feats)
        np.savez_compressed(VIDEO_DIR / f"{pid}_features.npz", **feats)
        df_v.to_csv(VIDEO_DIR / f"{pid}_frames.csv", index=False)
    if pid not in crops:
        df_c, imgs = trial_crops(pid)
        if not (df_c.frame.to_numpy() == video[pid][0].frame.to_numpy()).all():
            raise ValueError(f"{pid}: crop frame list differs from feature frame list")
        crops[pid] = (df_c, imgs)
    if HSE_OK and pid not in set(hse_table.person):
        hse_table = pd.concat([hse_table, hse_trials(pid)], ignore_index=True)
    d = video[pid][0]
    print(pid, "| trial-window frames:", len(d), "| one face:", int(d.face.sum()), "| trials:", d.trial.nunique())
hse_table.to_csv(PHASE_DIR / "hsemotion_zero_shot.csv", index=False)

if MAKE_RATING_SHEETS:
    # I make the rating sheets for P01 + P66 together (shuffled, numbered, prompt hidden) and a key CSV with an empty manual1 column.
    RATING_SEED = 11
    items = []
    for pid in NEW_PERSONS:
        df_c, imgs = crops[pid]
        face = df_c.loc[df_c.face].reset_index(drop=True)
        for t, part in face.groupby("trial", sort=True):
            pos = part.index.to_numpy()
            picks = pos[np.round(np.array([0.25, 0.5, 0.75]) * (len(pos) - 1)).astype(int)]
            items.append({"person": pid, "trial": int(t), "prompt": part.prompt.iloc[0], "frames": picks.tolist()})
    perm = np.random.default_rng(RATING_SEED).permutation(len(items))
    key_new = pd.DataFrame([{"item": k + 1, **items[i]} for k, i in enumerate(perm)])
    key_new.drop(columns="frames").assign(manual1="").to_csv(PHASE_DIR / "rating_key_P01_P66.csv", index=False)
    PER_SHEET = 6
    for s in range(0, len(key_new), PER_SHEET):
        chunk = key_new.iloc[s:s + PER_SHEET]
        fig, axes = plt.subplots(len(chunk), 3, figsize=(7.5, 2.5 * len(chunk)))
        axes = np.atleast_2d(axes)
        for r, (_, row) in enumerate(chunk.iterrows()):
            imgs = crops[row["person"]][1]
            for c, fi in enumerate(row["frames"]):
                axes[r, c].imshow(imgs[fi]); axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
            axes[r, 0].set_ylabel(f"item {row['item']}", fontsize=13, fontweight="bold")
        fig.suptitle(f"Rate: neutral / happy / sad / surprise / angry / unclear  (a/b = torn, x? = unsure)   sheet {s // PER_SHEET + 1}")
        plt.tight_layout(); fig.savefig(PHASE_DIR / f"rating_sheet_P01_P66_{s // PER_SHEET + 1}.png", dpi=110); plt.show()
    print(f"{len(key_new)} items -> fill the manual1 column of {PHASE_DIR / 'rating_key_P01_P66.csv'} (same style as before), "
          "then paste both CSVs into RATINGS_TEXT in F2.")


    print("\n==== rating_key_P01_P66.csv (copy from here if you prefer) ====")
    print((PHASE_DIR / "rating_key_P01_P66.csv").read_text())
