# =====================================================================================
# Arthur, phase 4 (part D2). I take HSEmotion frame logits, I add a small recalibration head, and I evaluate leave-one-person-out.
# In the same session I only need E0 and E1 (faces/train/val/y, INPUT, recordings, yunet, detect_single,
# align_crop). I do not need any DINO features here. I install once:  !pip -q install hsemotion-onnx onnxruntime
# I also need the filled rating_key_P01_P66.csv uploaded as before (or RATINGS_TEXT).
# I paste the whole file into ONE cell and run it.
# =====================================================================================
import io
import json
import zipfile
import tempfile
import subprocess
import urllib.request            # hsemotion_onnx needs urllib.request imported first.
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
from PIL import Image
from IPython.display import display
from tqdm.auto import tqdm
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from hsemotion_onnx.facial_emotions import HSEmotionRecognizer

_need = ["INPUT", "recordings", "yunet", "detect_single", "align_crop", "faces", "train", "val", "y"]
_missing = [n for n in _need if n not in globals()]
if _missing:
    raise RuntimeError(f"Run E0 and E1 first. Missing: {_missing}")

CLASS_NAMES = ["neutral", "happy", "sad", "surprise", "fear", "disgust", "angry"]
LABELS = list(range(7)); NAME_TO_ID = {n: i for i, n in enumerate(CLASS_NAMES)}
SEED = globals().get("SEED", 42)
SKIP_S = 1.0
VIDEO_DIR = Path("/kaggle/working/arthur_exp2_video"); VIDEO_DIR.mkdir(parents=True, exist_ok=True)
PHASE_DIR = Path("/kaggle/working/arthur_phase4"); PHASE_DIR.mkdir(parents=True, exist_ok=True)
VIDEO_EXT = (".webm", ".mp4", ".mov", ".mkv", ".avi")
PERSONS_ALL = ("P02", "P03", "P01", "P66")
LOPO_PERSONS = ("P03", "P01", "P66")
EXCLUDE_PERSONS = ("P02",)        # I score P02 only as a spot check for a weak expresser (valid trials).
ASSUME_ALL_VALID = ("P03",)       # I rated P03 15/15 = prompt earlier.
TRIAL_WEIGHT = 16                 # This is one real trial's total weight in synthetic-image units (same scale as before).


# ---------------- Recordings, clips, crops ----------------
def locate_recording(pid):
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
        return {"video": vid, "segments": meta["segments"]}
    raise FileNotFoundError(f"{pid}: no manifest JSON with 'segments' found under {INPUT}")


def clip_8fps(person):
    dst = VIDEO_DIR / f"{person}_8fps.mp4"
    if not dst.is_file():
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(recordings[person]["video"]),
                        "-an", "-vf", "fps=8:start_time=0", "-c:v", "libx264", "-preset", "ultrafast",
                        "-pix_fmt", "yuv420p", str(dst)], check=True)
    return dst


def trial_crops(person):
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


for pid in PERSONS_ALL:
    if pid not in recordings:
        recordings[pid] = locate_recording(pid)
if "crops" not in globals():
    crops = {}
for pid in PERSONS_ALL:
    if pid not in crops:
        crops[pid] = trial_crops(pid)
        print(pid, "crops:", len(crops[pid][1]), "| trials:", crops[pid][0].trial.nunique())

# ---------------- HSEmotion logits (I keep 7 of its 8 classes and drop contempt) ----------------
hse = HSEmotionRecognizer(model_name="enet_b0_8_best_afew")
_order = [hse.idx_to_class[i] for i in range(len(hse.idx_to_class))]
_map = {"Anger": "angry", "Disgust": "disgust", "Fear": "fear", "Happiness": "happy",
        "Neutral": "neutral", "Sadness": "sad", "Surprise": "surprise"}
_keep = [i for i, n in enumerate(_order) if n in _map]
_ours = [NAME_TO_ID[_map[_order[i]]] for i in _keep]
_bdim = hse.ort_session.get_inputs()[0].shape[0]
HSE_BATCH = 1 if isinstance(_bdim, int) and _bdim == 1 else 32


def hse_logits(imgs, desc=None):
    out = np.zeros((len(imgs), 7), dtype=np.float32)
    rng_ = range(0, len(imgs), HSE_BATCH)
    for s in (tqdm(rng_, desc=desc) if desc else rng_):
        arrs = [np.asarray(im.convert("RGB")) for im in imgs[s:s + HSE_BATCH]]
        _, scores = hse.predict_multi_emotions(arrs, logits=True)
        out[s:s + len(arrs), _ours] = scores[:, _keep]
    return out


# I cache the per-person frame logits.
hse_person = {}
for pid in PERSONS_ALL:
    cache = PHASE_DIR / f"hse_logits_{pid}.npz"
    if cache.is_file():
        hse_person[pid] = np.load(cache)["S"]
    else:
        hse_person[pid] = hse_logits(crops[pid][1], desc=f"HSEmotion {pid}")
        np.savez_compressed(cache, S=hse_person[pid])
    if len(hse_person[pid]) != int(crops[pid][0].face.sum()):
        raise ValueError(f"{pid}: cached logits do not match crops; delete {cache} and re-run")

# I cache the DiffusionFER train / val logits on the stored crops. They are my synthetic source for recalibration.
cache = PHASE_DIR / "hse_logits_diffusionfer.npz"
if cache.is_file():
    z = np.load(cache); S_syn_train, y_syn_train, S_syn_val, y_syn_val = z["S_train"], z["y_train"], z["S_val"], z["y_val"]
else:
    def _load(ids):
        out = []
        for i in ids:
            with Image.open(faces.at[int(i), "resolved_path"]) as im:
                out.append(im.convert("RGB"))
        return out
    S_syn_train = hse_logits(_load(train), desc="HSEmotion DiffusionFER train"); y_syn_train = y[train]
    S_syn_val = hse_logits(_load(val), desc="HSEmotion DiffusionFER val"); y_syn_val = y[val]
    np.savez_compressed(cache, S_train=S_syn_train, y_train=y_syn_train, S_val=S_syn_val, y_val=y_syn_val)
zs_val = float((S_syn_train.argmax(1) == y_syn_train).mean())
print(f"HSEmotion zero-shot on DiffusionFER train images: {zs_val:.3f} accuracy (sanity: synthetic faces are readable to it)")

# ---------------- Ratings to validity (same rule as phase 3) ----------------
RATINGS_TEXT = """
"""
VALID_RULE = "strict"


def parse_rating(s):
    s = "" if pd.isna(s) else str(s).strip().lower()
    if not s:
        return None, True
    return s.replace("?", "").split("/")[0].strip(), ("?" in s) or ("/" in s)


frames = []
for pid in ASSUME_ALL_VALID:
    frames.append(pd.DataFrame([{"item": 0, "person": pid, "trial": int(s["trial"]), "prompt": s["prompt"], "manual1": s["prompt"]}
                                for s in recordings[pid]["segments"] if s["prompt"] != "speaking"]))
txt = "\n".join(l for l in RATINGS_TEXT.splitlines() if l.strip())
if txt:
    header = txt.splitlines()[0]
    frames.append(pd.read_csv(io.StringIO("\n".join([header] + [l for l in txt.splitlines()[1:] if l.strip() != header.strip()]))))
for p in sorted(INPUT.rglob("rating_key*.csv")):
    df = pd.read_csv(p)
    mcols = [c for c in df.columns if str(c).startswith("manual")]
    if mcols and df[mcols[0]].notna().any():
        frames.append(df); print("read", p)
ratings = pd.concat(frames, ignore_index=True)
ratings = ratings[~ratings.person.isin(EXCLUDE_PERSONS)].drop_duplicates(subset=["person", "trial"], keep="last")
mcol = [c for c in ratings.columns if str(c).startswith("manual")][0]
parsed = ratings[mcol].map(parse_rating)
ratings["first"] = parsed.map(lambda t: t[0]); ratings["unsure"] = parsed.map(lambda t: t[1])
ratings["valid_strict"] = ratings["first"].eq(ratings.prompt) & ~ratings.unsure
ratings["valid_lenient"] = ratings["first"].eq(ratings.prompt)
ratings["valid"] = ratings[f"valid_{VALID_RULE}"]
validity = ratings[["person", "trial", "prompt", "first", "unsure", "valid_strict", "valid_lenient", "valid"]]
# For P02 I use the earlier strict rating (4 valid: happy 3, 7, 11 and surprise 8) if no file supplies it.
if "P02" not in set(validity.person):
    validity = pd.concat([validity, pd.DataFrame([{"person": "P02", "trial": t, "prompt": p, "first": p, "unsure": False,
                                                   "valid_strict": True, "valid_lenient": True, "valid": True}
                                                  for t, p in [(3, "happy"), (7, "happy"), (11, "happy"), (8, "surprise")]])],
                         ignore_index=True)


def valid_trials(person):
    return set(validity.loc[(validity.person == person) & validity.valid, "trial"].astype(int))


print("Valid trials:", {p: len(valid_trials(p)) for p in PERSONS_ALL})
for p in LOPO_PERSONS:
    if not valid_trials(p):
        raise RuntimeError(f"{p}: no valid trials - ratings missing?")


# ---------------- Scoring helpers ----------------
def person_frames(person):
    """I return (logits n x 7, label ids, trial ids, prompts) for the one-face frames of one person."""
    df_c = crops[person][0]
    face = df_c.loc[df_c.face].reset_index(drop=True)
    return hse_person[person], face.prompt.map(NAME_TO_ID).to_numpy(), face.trial.to_numpy(), face.prompt.to_numpy()


frame_preds = {}      # (model label, person) -> (true ids, predicted ids, valid mask), which I use for the frame-level metrics.


DEMO_CLASSES = ("neutral", "happy", "sad", "surprise", "angry")   # This is the target set of our Furhat scenario.


def trials_from_scores(person, S, store=None, restrict=None, skip=()):
    """I average the scores per trial and take the argmax as the decision. `restrict` limits the argmax to those classes; `skip` drops trials (used for calibration)."""
    _, lab, trials, prompts = person_frames(person)
    S = S.copy()
    if restrict:
        mask = np.ones(7, bool); mask[[NAME_TO_ID[c] for c in restrict]] = False
        S[:, mask] = -np.inf
    pred = S.argmax(1)
    if store is not None:
        keep = np.isin(trials, list(valid_trials(person))) & ~np.isin(trials, list(skip))
        frame_preds[(store, person)] = (lab, pred, keep)
    rows = []
    for t in np.unique(trials):
        if t in skip:
            continue
        m = trials == t
        mean = S[m].mean(0)
        order = np.argsort(mean)[::-1]
        rows.append({"person": person, "trial": int(t), "prompt": prompts[m][0], "decision": CLASS_NAMES[order[0]],
                     "correct": CLASS_NAMES[order[0]] == prompts[m][0],
                     "frame_acc": float((pred[m] == lab[m]).mean()),
                     "margin": float(mean[order[0]] - mean[order[1]]), "valid": int(t) in valid_trials(person)})
    return pd.DataFrame(rows)


def head_scores(head, S):
    """I return 7-column decision scores from a head whose classes_ may be only a subset."""
    present = list(head.steps[-1][1].classes_)
    out = np.full((len(S), 7), -np.inf)
    out[:, present] = head.decision_function(S)
    return out


def fit_recal(train_persons, synthetic=True, w=TRIAL_WEIGHT):
    """I fit a logistic recalibration head on the HSEmotion logits: DiffusionFER (weight 1 per image) plus real valid-trial frames (weight w per trial)."""
    Xs, ys, ws = [], [], []
    if synthetic:
        Xs.append(S_syn_train); ys.append(y_syn_train); ws.append(np.ones(len(y_syn_train)))
    for p in train_persons:
        S, lab, trials, _ = person_frames(p)
        keep = np.isin(trials, list(valid_trials(p)))
        if keep.any():
            per_trial = pd.Series(trials[keep]).value_counts()
            Xs.append(S[keep]); ys.append(lab[keep]); ws.append(w / per_trial.loc[trials[keep]].to_numpy())
    head = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000))
    head.fit(np.concatenate(Xs), np.concatenate(ys), logisticregression__sample_weight=np.concatenate(ws))
    return head


def summarise(tab):
    v = tab[tab.valid]
    return {"all": f"{int(tab.correct.sum())}/{len(tab)}", "valid": f"{int(v.correct.sum())}/{len(v)}",
            "valid_acc": round(float(v.correct.mean()), 3) if len(v) else np.nan,
            "frame_acc(valid)": round(float(v.frame_acc.mean()), 3) if len(v) else np.nan,
            **{f"{c}_ok": int(n) for c, n in v.groupby("prompt").correct.sum().items()}}


# ---------------- Results: zero-shot versus recalibrated, leave-one-person-out ----------------
rows, tables = [], {}          # tables[(model label, person)] holds the per-trial table.
M_ZS, M_SYN, M_MIX, M_REAL = "HSEmotion zero-shot", "recal: DiffusionFER only", "recal: synthetic + others", "recal: others only"
# (a) Zero-shot: no training, so it is unbiased for every person.
for p in PERSONS_ALL:
    tab = trials_from_scores(p, hse_person[p], store=M_ZS); tables[(M_ZS, p)] = tab
    rows.append({"model": M_ZS, "held-out": p, "train": "-", **summarise(tab)})
M_ZS5, M_CAL, M_CAL5 = "zero-shot, 5 classes", "zero-shot + neutral calibration", "zero-shot + neutral cal., 5 classes"
# (a2) Zero-shot restricted to the 5 demo classes.
for p in PERSONS_ALL:
    tab = trials_from_scores(p, hse_person[p], store=M_ZS5, restrict=DEMO_CLASSES); tables[(M_ZS5, p)] = tab
    rows.append({"model": M_ZS5, "held-out": p, "train": "-", **summarise(tab)})


def first_neutral_trial(person):
    return next(int(s["trial"]) for s in recordings[person]["segments"] if s["prompt"] == "neutral")


def neutral_logits(person, trial):
    S, _, trials, _ = person_frames(person)
    return S[trials == trial].mean(0)


# (a3) Per-person neutral calibration in logit space: S' = S - (the mean of this person's first neutral trial)
#      + prior, where prior = the mean neutral-trial logits of the OTHER two people (I never use the held-out person).
#      I score the remaining 14 trials, and I rescore the plain zero-shot rows below on the same 14 so the pair is fair.
M_ZS14, M_ZS514 = "zero-shot (same 14 trials)", "zero-shot, 5 classes (same 14)"
for p in LOPO_PERSONS:
    cal_t = first_neutral_trial(p)
    others = [q for q in LOPO_PERSONS if q != p]
    prior = np.mean([neutral_logits(q, first_neutral_trial(q)) for q in others], axis=0)
    S_cal = hse_person[p] - neutral_logits(p, cal_t) + prior
    for label, S_, restrict in ((M_ZS14, hse_person[p], None), (M_ZS514, hse_person[p], DEMO_CLASSES),
                                (M_CAL, S_cal, None), (M_CAL5, S_cal, DEMO_CLASSES)):
        tab = trials_from_scores(p, S_, store=label, restrict=restrict, skip=(cal_t,)); tables[(label, p)] = tab
        rows.append({"model": label, "held-out": p, "train": f"cal. trial {cal_t} excluded", **summarise(tab)})

# (b) Recalibrated on DiffusionFER only (synthetic to real).
head_syn = fit_recal((), synthetic=True)
for p in PERSONS_ALL:
    tab = trials_from_scores(p, head_scores(head_syn, hse_person[p]), store=M_SYN); tables[(M_SYN, p)] = tab
    rows.append({"model": M_SYN, "held-out": p, "train": "synthetic", **summarise(tab)})
# (c) Recalibrated leave-one-person-out: synthetic + the other two people's valid frames. I also try a real-only variant.
for p in LOPO_PERSONS:
    others = tuple(q for q in LOPO_PERSONS if q != p)
    for synthetic, label in ((True, M_MIX), (False, M_REAL)):
        head = fit_recal(others, synthetic=synthetic)
        tab = trials_from_scores(p, head_scores(head, hse_person[p]), store=label); tables[(label, p)] = tab
        rows.append({"model": label, "held-out": p,
                     "train": f"{'synthetic + ' if synthetic else ''}{'+'.join(others)} (w={TRIAL_WEIGHT})", **summarise(tab)})
head_all = fit_recal(LOPO_PERSONS, synthetic=True)
tab = trials_from_scores("P02", head_scores(head_all, hse_person["P02"]), store=M_MIX); tables[(M_MIX, "P02")] = tab
rows.append({"model": M_MIX, "held-out": "P02", "train": "synthetic + P03+P01+P66", **summarise(tab)})

res = pd.DataFrame(rows)
res.to_csv(PHASE_DIR / "phase4_results.csv", index=False)
display(res)
print("\nTotals over the three held-out people (valid trials):")
for model_name in res.model.unique():
    sub = res[(res.model == model_name) & res["held-out"].isin(LOPO_PERSONS)]
    ok = sum(int(s.split("/")[0]) for s in sub.valid); n = sum(int(s.split("/")[1]) for s in sub.valid)
    print(f"  {model_name:28s} {ok}/{n} = {ok / max(n, 1):.3f}")


# ---------------- Per-class precision / recall / F1. The angry attractor shows up as LOW PRECISION. ----------------
from sklearn.metrics import precision_recall_fscore_support
PROMPTED = ["neutral", "happy", "sad", "surprise", "angry"]


def prf_report(model_label, persons=LOPO_PERSONS):
    tabs = pd.concat([tables[(model_label, p)] for p in persons if (model_label, p) in tables], ignore_index=True)
    tabs = tabs[tabs.valid]
    tp, tr, tf, ts = precision_recall_fscore_support(tabs.prompt, tabs.decision, labels=PROMPTED, zero_division=0)
    fl = [frame_preds[(model_label, p)] for p in persons if (model_label, p) in frame_preds]
    y_true = np.concatenate([lab[v] for lab, _, v in fl]); y_pred = np.concatenate([pr[v] for _, pr, v in fl])
    fp, fr, ff, fs = precision_recall_fscore_support(y_true, y_pred, labels=[NAME_TO_ID[c] for c in PROMPTED], zero_division=0)
    out = pd.DataFrame({"class": PROMPTED, "trials": ts, "trial_P": tp, "trial_R": tr, "trial_F1": tf,
                        "frames": fs, "frame_P": fp, "frame_R": fr, "frame_F1": ff}).set_index("class")
    out.loc["macro"] = [ts.sum(), tp.mean(), tr.mean(), tf.mean(), fs.sum(), fp.mean(), fr.mean(), ff.mean()]
    return out.round(3)


print("\nPer-class precision / recall / F1 over the three held-out people (valid trials; frames of valid trials):")
for label in (M_ZS, M_ZS5, M_ZS14, M_ZS514, M_CAL, M_CAL5, M_SYN, M_MIX, M_REAL):
    print("\n", label)
    display(prf_report(label))

# ---------------- 'Unclear' threshold for the demo: zero-shot margins, correct versus wrong, all valid trials ----------------
BEST_FOR_TAU = M_ZS5                      # This is my deployment candidate. I would change it to M_CAL5 if calibration won.
zs = pd.concat([tables[(BEST_FOR_TAU, p)] for p in LOPO_PERSONS], ignore_index=True)
zs = zs[zs.valid]
print(f"\n[{BEST_FOR_TAU}] margin (mean top1 - top2 logit) on valid trials:")
print(zs.groupby("correct").margin.describe()[["count", "min", "25%", "50%", "75%", "max"]].round(3).to_string())
print("\nIf trials with margin < tau are reported as 'unclear':")
for tau in (0.0, 0.1, 0.25, 0.5, 1.0):
    decided = zs[zs.margin >= tau]
    print(f"  tau={tau:<4} decided {len(decided):2d}/{len(zs)}  accuracy among decided "
          f"{(decided.correct.mean() if len(decided) else float('nan')):.3f}")
print(f"\nPer-trial - {BEST_FOR_TAU}:")
display(pd.concat([tables[(BEST_FOR_TAU, p)] for p in PERSONS_ALL if (BEST_FOR_TAU, p) in tables], ignore_index=True).round(3))
print("\nPer-trial - neutral calibration, 5 classes (14 trials per person):")
display(pd.concat([tables[(M_CAL5, p)] for p in LOPO_PERSONS], ignore_index=True).round(3))
