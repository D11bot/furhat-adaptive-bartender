# %% Cell E9: I crop every scored frame (cached in memory) and I use HSEmotion zero-shot as an external rater.
# I need in memory: E0 (recordings, yunet), E1 (detect_single, align_crop), E4 (clip_8fps, VIDEO_DIR, SKIP_S),
# E6 (video, CLASS_NAMES, NAME_TO_ID, LABELS, PERSONS). I install once:  !pip -q install hsemotion-onnx onnxruntime
import urllib.request          # hsemotion_onnx only does `import urllib`, so I import urllib.request first to make it available.
import cv2
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import confusion_matrix
from hsemotion_onnx.facial_emotions import HSEmotionRecognizer


def trial_crops(person):
    """I return all frames inside the scored trial windows as (meta DataFrame, list of PIL crops for the one-face frames)."""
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
            meta.append({"trial": seg["trial"], "prompt": seg["prompt"], "frame": idx, "t": round(t, 3),
                         "face": det is not None})
            if det is not None:
                crops.append(align_crop(bgr, det))
    finally:
        cap.release()
    return pd.DataFrame(meta), crops


if "crops" not in globals():
    crops = {}
for person in PERSONS:
    if person not in crops:
        df_c, imgs = trial_crops(person)
        ref = video[person][0]
        if not (df_c.frame.to_numpy() == ref.frame.to_numpy()).all():
            raise ValueError(f"{person}: frame list differs from E4 - same clip and SKIP_S?")
        crops[person] = (df_c, imgs)
        print(person, "crops:", len(imgs))

# --- HSEmotion (EfficientNet-B0 trained on AffectNet, 8 classes) ---
hse = HSEmotionRecognizer(model_name="enet_b0_8_best_afew")
HSE_ORDER = [hse.idx_to_class[i] for i in range(len(hse.idx_to_class))]
HSE_TO_OURS = {"Anger": "angry", "Disgust": "disgust", "Fear": "fear", "Happiness": "happy",
               "Neutral": "neutral", "Sadness": "sad", "Surprise": "surprise"}     # I drop contempt.
keep = [i for i, n in enumerate(HSE_ORDER) if n in HSE_TO_OURS]
ours_idx = [NAME_TO_ID[HSE_TO_OURS[HSE_ORDER[i]]] for i in keep]
batch_dim = hse.ort_session.get_inputs()[0].shape[0]
HSE_BATCH = 32 if not isinstance(batch_dim, int) or batch_dim != 1 else 1


def hse_logits(imgs):
    """I return n x 7 logits in CLASS_NAMES order (contempt dropped)."""
    out = np.full((len(imgs), len(CLASS_NAMES)), -np.inf, dtype=np.float32)
    for s in range(0, len(imgs), HSE_BATCH):
        arrs = [np.asarray(im.convert("RGB")) for im in imgs[s:s + HSE_BATCH]]
        _, scores = hse.predict_multi_emotions(arrs, logits=True)
        out[s:s + len(arrs), ours_idx] = scores[:, keep]
    return out


hse_scores, hse_frame = {}, {}


def hse_score_person(person):
    """I run HSEmotion zero-shot on one person's crops and return per-trial rows. I also store the frame logits / labels / preds."""
    df_c, imgs = crops[person]
    S = hse_logits(imgs)
    face = df_c.loc[df_c.face].reset_index(drop=True)
    lab = face.prompt.map(NAME_TO_ID).to_numpy()
    pred = S.argmax(1)
    hse_scores[person], hse_frame[person] = S, (lab, pred)
    rows = []
    for t, part in face.groupby("trial", sort=True):
        mean = S[part.index.to_numpy()].mean(0)
        order = np.argsort(mean)[::-1]
        prompt = part.prompt.iloc[0]
        rows.append({"person": person, "trial": int(t), "prompt": prompt, "hse_decision": CLASS_NAMES[order[0]],
                     "correct": CLASS_NAMES[order[0]] == prompt,
                     "frame_acc": float((pred[part.index] == NAME_TO_ID[prompt]).mean()),
                     "margin": round(float(mean[order[0]] - mean[order[1]]), 3)})
    return pd.DataFrame(rows)


hse_table = pd.concat([hse_score_person(p) for p in PERSONS], ignore_index=True)
hse_table.to_csv(VIDEO_DIR / "hsemotion_zero_shot.csv", index=False)
print(f"HSEmotion zero-shot vs prompt: {int(hse_table.correct.sum())}/{len(hse_table)} trials, "
      f"frame acc {hse_table.frame_acc.mean():.3f}")
display(hse_table.groupby(["person", "prompt"]).correct.sum().unstack(fill_value=0))
hse_cm = sum(confusion_matrix(*hse_frame[p], labels=LABELS) for p in PERSONS)
cm = pd.DataFrame(hse_cm, index=CLASS_NAMES, columns=CLASS_NAMES)
print("\nHSEmotion frame-level confusion (rows: prompted, cols: predicted)")
display(cm.loc[cm.sum(axis=1) > 0])
display(hse_table.sort_values(["person", "trial"]))


# %% Cell E9b: I add P01 (recording, 8 fps clip, DINO features via the E4 path, crops, HSEmotion). I do NOT train on P01.
import json, zipfile, tempfile

NEW_PERSON = "P01"
if NEW_PERSON not in recordings:
    jsons = [p for p in INPUT.rglob(f"arthur_meeting_{NEW_PERSON}.json") if "__MACOSX" not in p.parts]
    if not jsons:
        zips = list(INPUT.rglob(f"arthur_meeting_{NEW_PERSON}.zip"))
        if len(zips) != 1:
            raise FileNotFoundError(f"Attach arthur_meeting_{NEW_PERSON}.json + video, or arthur_meeting_{NEW_PERSON}.zip")
        unpack = Path(tempfile.mkdtemp(prefix=f"{NEW_PERSON}_", dir="/kaggle/working"))
        with zipfile.ZipFile(zips[0]) as z:
            z.extractall(unpack)
        jsons = list(unpack.rglob(f"arthur_meeting_{NEW_PERSON}.json"))
    if len(jsons) != 1:
        raise ValueError(f"{NEW_PERSON}: expected 1 JSON, found {len(jsons)}: {jsons}")
    meta = json.loads(jsons[0].read_text(encoding="utf-8-sig"))
    video_file = jsons[0].parent / meta["video"]
    if not video_file.is_file():
        raise FileNotFoundError(f"Missing video next to the JSON: {video_file}")
    recordings[NEW_PERSON] = {"video": video_file, "segments": meta["segments"]}
if NEW_PERSON not in video:
    df_v, feats = frames_for(NEW_PERSON)
    video[NEW_PERSON] = (df_v, feats)
    np.savez_compressed(VIDEO_DIR / f"{NEW_PERSON}_features.npz", **feats)
    df_v.to_csv(VIDEO_DIR / f"{NEW_PERSON}_frames.csv", index=False)
if NEW_PERSON not in crops:
    df_c, imgs = trial_crops(NEW_PERSON)
    if not (df_c.frame.to_numpy() == video[NEW_PERSON][0].frame.to_numpy()).all():
        raise ValueError(f"{NEW_PERSON}: crop frame list differs from feature frame list")
    crops[NEW_PERSON] = (df_c, imgs)
if NEW_PERSON not in set(hse_table.person):
    hse_table = pd.concat([hse_table, hse_score_person(NEW_PERSON)], ignore_index=True)
    hse_table.to_csv(VIDEO_DIR / "hsemotion_zero_shot.csv", index=False)
d = video[NEW_PERSON][0]
print(NEW_PERSON, "| trial-window frames:", len(d), "| one face:", int(d.face.sum()), "| trials:", d.trial.nunique(),
      "| HSEmotion vs prompt:", int(hse_table.loc[hse_table.person == NEW_PERSON, "correct"].sum()), "/ 15")
print("Persons with crops (rated together in E10):", tuple(crops))


# %% Cell E10: I make a blind rating sheet: 3 frames per trial, all trials shuffled and numbered, prompt hidden.
import matplotlib.pyplot as plt

RATING_SEED = 7
RATE_PERSONS = tuple(crops)          # (P02, P03, P01) once E9b has run
items = []
for person in RATE_PERSONS:
    df_c, imgs = crops[person]
    face = df_c.loc[df_c.face].reset_index(drop=True)
    for t, part in face.groupby("trial", sort=True):
        pos = part.index.to_numpy()
        picks = pos[np.round(np.array([0.25, 0.5, 0.75]) * (len(pos) - 1)).astype(int)]
        items.append({"person": person, "trial": int(t), "prompt": part.prompt.iloc[0], "frames": picks.tolist()})
order = np.random.default_rng(RATING_SEED).permutation(len(items))
key = pd.DataFrame([{"item": k + 1, **items[i]} for k, i in enumerate(order)])
key.drop(columns="frames").to_csv(VIDEO_DIR / "rating_key.csv", index=False)      # This is the answer key. I do not look at it while rating.

PER_SHEET = 6
for s in range(0, len(key), PER_SHEET):
    chunk = key.iloc[s:s + PER_SHEET]
    fig, axes = plt.subplots(len(chunk), 3, figsize=(7.5, 2.5 * len(chunk)))
    axes = np.atleast_2d(axes)
    for r, (_, row) in enumerate(chunk.iterrows()):
        imgs = crops[row["person"]][1]
        for c, fi in enumerate(row["frames"]):
            axes[r, c].imshow(imgs[fi]); axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
        axes[r, 0].set_ylabel(f"item {row['item']}", fontsize=13, fontweight="bold")   # I show the number only, never the prompt.
    fig.suptitle(f"Rate each item: neutral / happy / sad / surprise / angry / unclear   (sheet {s // PER_SHEET + 1})")
    plt.tight_layout()
    fig.savefig(VIDEO_DIR / f"rating_sheet_{s // PER_SHEET + 1}.png", dpi=110)
    plt.show()

# Fill-in template: I copy the line below into RATINGS in E10b and I replace every "?" with what I saw.
template = ", ".join(f"{i}: \"?\"" for i in key["item"])
print(f"{len(key)} items from {RATE_PERSONS} - sheets saved to", VIDEO_DIR, "- rate WITHOUT opening rating_key.csv.\n")
print("Copy this into E10b and replace each ? with neutral / happy / sad / surprise / angry / unclear:\n")
print(f'    "me": {{{template}}},')


# %% Cell E10b: I compute the human ceiling and the model accuracy on the human-validated trials.
# The ratings come from arthur_ratings.xlsx (columns item, rating_me, rating_friend) uploaded to Kaggle
# (Add Input -> Upload), or from the RATINGS dict below if I find no file.
RATINGS_FILE = None       # An optional explicit path. None means I search /kaggle/input and VIDEO_DIR for arthur_ratings*.xlsx/.csv.
RATINGS = {"me": {}, "friend": {}}


def load_ratings_file():
    if RATINGS_FILE:
        found = [Path(RATINGS_FILE)]
    else:
        found = [p for root in (INPUT, VIDEO_DIR) for p in root.rglob("arthur_ratings*")
                 if p.suffix.lower() in (".xlsx", ".csv")]
    if not found:
        return {}
    path = max(found, key=lambda p: p.stat().st_mtime)
    df = pd.read_excel(path, sheet_name="ratings") if path.suffix.lower() == ".xlsx" else pd.read_csv(path)
    if "item" not in df.columns:
        raise ValueError(f"{path}: no 'item' column")
    out = {}
    for col in [c for c in df.columns if str(c).startswith("rating_")]:
        vals = {int(i): str(v).strip().lower() for i, v in zip(df["item"], df[col])
                if pd.notna(v) and str(v).strip()}
        if vals:
            out[str(col)[len("rating_"):]] = vals
    print(f"Ratings loaded from {path}: raters {list(out)}")
    return out


VALID_LABELS = set(CLASS_NAMES) | {"unclear"}
raters = load_ratings_file() or {r: v for r, v in RATINGS.items() if v}
if not raters:
    raise ValueError("No ratings found: upload the filled arthur_ratings.xlsx (Add Input -> Upload) or fill RATINGS.")
for r, v in raters.items():
    bad = {k: l for k, l in v.items() if l not in VALID_LABELS}
    if bad:
        raise ValueError(f"rater {r}: labels not in {sorted(VALID_LABELS)}: {bad}")
    missing = sorted(set(key["item"]) - set(v))
    if missing:
        print(f"note: rater {r} left {len(missing)} items empty: {missing}")

human = key.drop(columns="frames").copy()
rater_cols = list(raters)
for r, v in raters.items():
    human[r] = human["item"].map(v)                                     # NaN where that rater left it empty
n_rated = human[rater_cols].notna().sum(axis=1)
human["n_agree_prompt"] = human[rater_cols].eq(human["prompt"], axis=0).sum(axis=1)
human["valid"] = (human.n_agree_prompt * 2 > n_rated) & (n_rated > 0)   # valid = the majority of those who rated saw the prompted expression
human["human_majority"] = human[rater_cols].mode(axis=1, dropna=True)[0]  # I take the first mode on ties.

print("Human-vs-prompt agreement per rater (over the items they rated):",
      {r: f"{int(human[r].eq(human['prompt']).sum())}/{int(human[r].notna().sum())}" for r in rater_cols})
print("Valid trials (majority of raters agree with prompt):", int(human.valid.sum()), "/", len(human))
display(human.groupby(["person", "prompt"]).valid.sum().unstack(fill_value=0))

# I compute the model decisions fresh for every rated person (P01 included; nothing is trained on P01).
head_syn = fit_mixed([], 0, synthetic=True)
dino_syn = pd.concat([trial_table(p, head_syn)[0] for p in human.person.unique()], ignore_index=True)
model_cols = {"dino_synthetic": dino_syn[["person", "trial", "decision"]],
              "hsemotion": hse_table[["person", "trial", "hse_decision"]].rename(columns={"hse_decision": "decision"})}
for name, d in model_cols.items():
    human = human.merge(d.rename(columns={"decision": name}), on=["person", "trial"], how="left")
rows = []
for name in model_cols:
    rows.append({"model": name,
                 "vs prompt, all": f"{int(human[name].eq(human.prompt).sum())}/{len(human)}",
                 "vs prompt, valid only": f"{int((human[name].eq(human.prompt) & human.valid).sum())}/{int(human.valid.sum())}",
                 "vs human majority": int(human[name].eq(human.human_majority).sum())})
display(pd.DataFrame(rows))
display(human.sort_values(["person", "trial"]))


# %% Cell E11: a PRE-REGISTERED one-shot test on P01. I train on DiffusionFER (+ P03's human-validated trials). I run it once.
# I need E10b in memory (`human` with the `valid` column) and the E6/E9b objects. I do not edit the configs after seeing results.
from sklearn.metrics import confusion_matrix

TRAIN_PERSON, TEST_PERSON = "P03", "P01"
TRIAL_WEIGHTS_FINAL = (4, 16)                      # I fixed these in advance, on the same scale as E6.


def valid_trials(person):
    return set(human.loc[(human.person == person) & human.valid, "trial"].astype(int))


def fit_with_valid_frames(train_person, trial_weight):
    """I train on DiffusionFER (weight 1) plus the training person's frames from human-validated trials only (trial_weight per trial)."""
    X, lab, trials, _ = person_arrays(train_person)
    keep = np.isin(trials, list(valid_trials(train_person)))
    if trial_weight == 0 or not keep.any():
        return make_head("logreg").fit(X_syn, y_syn), int(keep.sum())
    per_trial = pd.Series(trials[keep]).value_counts()
    w_real = trial_weight / per_trial.loc[trials[keep]].to_numpy()
    Xa = np.concatenate([X_syn, X[keep]]); ya = np.concatenate([y_syn, lab[keep]])
    wa = np.concatenate([np.ones(len(y_syn)), w_real])
    head = make_head("logreg"); head.fit(Xa, ya, logisticregression__sample_weight=wa)
    return head, int(keep.sum())


print(f"{TRAIN_PERSON}: {len(valid_trials(TRAIN_PERSON))}/15 trials human-validated -> used for training")
print(f"{TEST_PERSON}: {len(valid_trials(TEST_PERSON))}/15 trials human-validated -> scored 'valid only'")

final_rows, final_tables = [], {}
configs = [("DiffusionFER only", 0)] + [(f"DiffusionFER + {TRAIN_PERSON} valid trials, w={w}", w) for w in TRIAL_WEIGHTS_FINAL]
for name, w in configs:
    head, n_frames = fit_with_valid_frames(TRAIN_PERSON, w)
    tab, lab, pred = trial_table(TEST_PERSON, head)
    final_tables[name] = tab
    tab = tab.assign(valid=tab.trial.isin(valid_trials(TEST_PERSON)))
    final_rows.append({"model": name, "real frames in training": n_frames,
                       "P01 trials correct (all 15)": int(tab.correct.sum()),
                       "P01 valid only": f"{int((tab.correct & tab.valid).sum())}/{int(tab.valid.sum())}",
                       "frame_acc": round(float(tab.frame_acc.mean()), 3),
                       **{f"{c}_ok": int(v) for c, v in tab.groupby("prompt").correct.sum().items()}})
h = hse_table.loc[hse_table.person == TEST_PERSON].assign(valid=lambda d: d.trial.isin(valid_trials(TEST_PERSON)))
final_rows.append({"model": "HSEmotion zero-shot (reference)", "real frames in training": "AffectNet",
                   "P01 trials correct (all 15)": int(h.correct.sum()),
                   "P01 valid only": f"{int((h.correct & h.valid).sum())}/{int(h.valid.sum())}",
                   "frame_acc": round(float(h.frame_acc.mean()), 3),
                   **{f"{c}_ok": int(v) for c, v in h.groupby("prompt").correct.sum().items()}})
final = pd.DataFrame(final_rows)
final.to_csv(VIDEO_DIR / f"exp2_final_{TEST_PERSON}.csv", index=False)
display(final)
for name in final_tables:
    print("\n", name)
    display(final_tables[name].merge(human.loc[human.person == TEST_PERSON, ["trial", "human_majority", "valid"]], on="trial")
            .sort_values("trial"))
