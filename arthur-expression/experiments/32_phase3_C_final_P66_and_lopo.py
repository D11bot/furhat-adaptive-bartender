# =====================================================================================
# Arthur, phase 3. P03 trains, P01 is my development person, P66 is the sealed final test.
# Before these cells, in the same session, I run from the earlier files: E0, E1, E2, E4, E6.
#   I do not need E3 / E5 / E8 / E9 / E10. (E0 rebuilds the split, E2 the DiffusionFER features,
#   E4 the P02/P03 frame features, and E6 defines the fit/score helpers and X_syn / y_syn.)
# PART C: I set W_STAR (from part B), I run the FINAL test on P66 once, then I run the post-hoc 3-fold LOPO. I run this exactly once.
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


MAKE_RATING_SHEETS = False   # Data only here; I made the sheets in part A.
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

# %% Cell F2: I turn the ratings into a validity flag per trial (strict: any '/' or '?' means invalid; lenient: I take the first label).
# I can paste the CSV text of BOTH rating files (P02/P03 and P01/P66) below; repeated header lines are fine.
# Or I leave it empty and upload the filled CSVs to Kaggle: I read any /kaggle/input/**/rating_key*.csv that has a manual* column.
RATINGS_TEXT = """
"""
VALID_RULE = "strict"            # "strict" or "lenient". I fix this before F3 and I report both in the write-up.
ASSUME_ALL_VALID = ("P03",)      # Persons I have ALREADY checked trial by trial and found 15/15 = prompt (P03: yes).
EXCLUDE_PERSONS = ("P02",)       # Dropped by the validity rule (4/15). I do not use P02 anywhere downstream.
import io

frames = []
for pid in ASSUME_ALL_VALID:     # I synthesise "manual1 = prompt" rows for the persons I declared all-valid.
    segs_ok = [s for s in recordings[pid]["segments"] if s["prompt"] != "speaking"]
    frames.append(pd.DataFrame([{"item": 0, "person": pid, "trial": int(s["trial"]), "prompt": s["prompt"],
                                 "manual1": s["prompt"]} for s in segs_ok]))
txt = "\n".join(l for l in RATINGS_TEXT.splitlines() if l.strip())
if txt:
    header = txt.splitlines()[0]
    body = [l for l in txt.splitlines()[1:] if l.strip() != header.strip()]
    frames.append(pd.read_csv(io.StringIO("\n".join([header] + body))))
for p in sorted(INPUT.rglob("rating_key*.csv")):
    df = pd.read_csv(p)
    if any(str(c).startswith("manual") for c in df.columns) and df[[c for c in df.columns if str(c).startswith("manual")][0]].notna().any():
        frames.append(df); print("read", p)
if not frames:
    raise ValueError("No ratings found. Upload the filled rating_key_P01_P66.csv to Kaggle (Add Input -> Upload) "
                     "or paste its text into RATINGS_TEXT.")
ratings = pd.concat(frames, ignore_index=True)
ratings = ratings[~ratings.person.isin(EXCLUDE_PERSONS)]
rater_cols = [c for c in ratings.columns if str(c).startswith("manual")]
ratings = ratings.drop_duplicates(subset=["person", "trial"], keep="last")
parsed = ratings[rater_cols[0]].map(parse_rating)         # I have a single rater. I would extend this line if a second column existed.
ratings["first"] = parsed.map(lambda t: t[0]); ratings["unsure"] = parsed.map(lambda t: t[1])
ratings["valid_strict"] = ratings["first"].eq(ratings.prompt) & ~ratings.unsure
ratings["valid_lenient"] = ratings["first"].eq(ratings.prompt)
ratings["valid"] = ratings[f"valid_{VALID_RULE}"]
validity = ratings[["person", "trial", "prompt", rater_cols[0], "first", "unsure", "valid_strict", "valid_lenient", "valid"]]
validity.to_csv(PHASE_DIR / "validity.csv", index=False)


def valid_trials(person):
    return set(validity.loc[(validity.person == person) & validity.valid, "trial"].astype(int))


print(f"Rule in force: {VALID_RULE}")
display(validity.groupby("person")[["valid_strict", "valid_lenient"]].sum().assign(
    rated=validity.groupby("person").size()))
unrated = [p for p in video if p not in set(validity.person) and p not in EXCLUDE_PERSONS]
if unrated:
    print("WARNING - persons with features but no ratings yet:", unrated)


# --- Helpers I share with part B (fit_cfg / evaluate). ---
def fit_cfg(train_persons, w):
    """I fit a logistic head on DiffusionFER (weight 1 per image) plus each training person's VALID-trial frames (weight w per trial)."""
    Xs, ys, ws, n_real = [X_syn], [y_syn], [np.ones(len(y_syn))], 0
    if w > 0:
        for p in train_persons:
            X, lab, trials, _ = person_arrays(p)
            keep = np.isin(trials, list(valid_trials(p)))
            if not keep.any():
                continue
            per_trial = pd.Series(trials[keep]).value_counts()
            Xs.append(X[keep]); ys.append(lab[keep]); ws.append(w / per_trial.loc[trials[keep]].to_numpy())
            n_real += int(keep.sum())
    head = make_head("logreg")
    head.fit(np.concatenate(Xs), np.concatenate(ys), logisticregression__sample_weight=np.concatenate(ws))
    return head, n_real


def evaluate(person, head=None, table=None):
    """I turn a per-trial table (from a DINO head or a ready table) into a summary dict with all-trials and valid-only counts."""
    tab = table if table is not None else trial_table(person, head)[0]
    tab = tab.assign(valid=tab.trial.isin(valid_trials(person)))
    per_class = tab.groupby("prompt").correct.sum()
    return tab, {"trials correct (all)": f"{int(tab.correct.sum())}/{len(tab)}",
                 "valid only": f"{int((tab.correct & tab.valid).sum())}/{int(tab.valid.sum())}",
                 "valid acc": round(float((tab.correct & tab.valid).sum() / max(int(tab.valid.sum()), 1)), 3),
                 "frame_acc (valid)": round(float(tab.loc[tab.valid, "frame_acc"].mean()), 3) if tab.valid.any() else np.nan,
                 **{f"{c}_ok": int(v) for c, v in per_class.items()}}



# %% Cell F4: FINAL test on P66, I run it ONCE. Three pre-registered rows plus the HSEmotion reference. I tune nothing here.
W_STAR = 16                      # I set this from F3 before running (an int from W_GRID). I leave it required on purpose.
FINAL_PERSON = "P66"
if W_STAR is None:
    raise RuntimeError("Set W_STAR from the F3 result first.")
if not valid_trials(FINAL_PERSON):
    raise RuntimeError(f"{FINAL_PERSON} has no valid trials in F2 - rate P66 BEFORE running this cell.")
final_cfgs = [("DiffusionFER only", (), 0),
              (f"DiffusionFER + P03 valid, w={W_STAR}", ("P03",), W_STAR),
              (f"DiffusionFER + P03 + P01 valid, w={W_STAR}", ("P03", "P01"), W_STAR)]
final_rows, final_tables = [], {}
for name, persons, w in final_cfgs:
    head, n_real = fit_cfg(persons, w)
    tab, summ = evaluate(FINAL_PERSON, head)
    final_tables[name] = tab
    final_rows.append({"config": name, "real frames": n_real, **summ})
if HSE_OK:
    h = hse_table[hse_table.person == FINAL_PERSON].reset_index(drop=True)
    tab, summ = evaluate(FINAL_PERSON, table=h)
    final_tables["HSEmotion zero-shot"] = tab
    final_rows.append({"config": "HSEmotion zero-shot (reference)", "real frames": "AffectNet", **summ})
final = pd.DataFrame(final_rows)
final.to_csv(PHASE_DIR / f"final_{FINAL_PERSON}.csv", index=False)
display(final)
for name, tab in final_tables.items():
    print("\n", name)
    display(tab.merge(validity.loc[validity.person == FINAL_PERSON, ["trial", "first", "unsure"]], on="trial")
            .sort_values("trial"))


# %% Cell F5: POST HOC, only after F4. 3-fold leave-one-person-out over P03 / P01 / P66 at W_STAR; P02's valid trials as an extra test.
LOPO_PERSONS = ("P03", "P01", "P66")
post_rows = []
for held in LOPO_PERSONS:
    others = tuple(p for p in LOPO_PERSONS if p != held)
    for w in (0, W_STAR):
        head, n_real = fit_cfg(others, w)
        tab, summ = evaluate(held, head)
        post_rows.append({"held-out": held, "train": "synthetic" if w == 0 else f"synthetic + {'+'.join(others)} (w={w})",
                          "real frames": n_real, **summ})
head_all, n_all = fit_cfg(LOPO_PERSONS, W_STAR)
if valid_trials("P02"):
    tab, summ = evaluate("P02", head_all)
    post_rows.append({"held-out": "P02 (weak expresser, valid trials only)", "train": f"synthetic + P03+P01+P66 (w={W_STAR})",
                      "real frames": n_all, **summ})
post = pd.DataFrame(post_rows)
post.to_csv(PHASE_DIR / "posthoc_lopo.csv", index=False)
display(post)
tot = post[post["held-out"].isin(LOPO_PERSONS)]
for train_kind in tot.train.str.startswith("synthetic +").unique():
    sub = tot[tot.train.str.startswith("synthetic +") == train_kind]
    ok = sum(int(s.split("/")[0]) for s in sub["valid only"]); n = sum(int(s.split("/")[1]) for s in sub["valid only"])
    print(f"{'with real frames' if train_kind else 'synthetic only':18s}: {ok}/{n} valid trials over 3 held-out people")
