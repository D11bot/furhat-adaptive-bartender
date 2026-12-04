# %% Cell E6: leave-one-person-out. I add the other person's real frames to the training set and I test on this person.
# This cell is self-contained: I use the E2/E4 objects if they are in memory, otherwise I reload their caches from disk.
# If the caches are gone too (new container), I re-run E0, E1, E2 and E4 first (E3 and E5 are not needed), then this cell.
from pathlib import Path
import numpy as np
import pandas as pd
from IPython.display import display
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import confusion_matrix

CLASS_NAMES = ["neutral", "happy", "sad", "surprise", "fear", "disgust", "angry"]
LABELS = list(range(len(CLASS_NAMES)))
NAME_TO_ID = {n: i for i, n in enumerate(CLASS_NAMES)}
SEED = globals().get("SEED", 42)
VIDEO_DIR = Path("/kaggle/working/arthur_exp2_video")
CROP, LAYER = "stored", "last"   # I keep the winners from E5.
TRIAL_WEIGHTS = [0, 4, 16, 64]   # I set how much one real trial (about 32 near-duplicate frames) counts, in units of synthetic images.

# --- Inputs: I look in memory first, then in the on-disk caches that E2 and E4 wrote. ---
if "feat_train" in globals() and "video" in globals():
    X_syn, y_syn = feat_train[(CROP, LAYER)], y[train]
    print("Using E2/E4 objects from memory")
else:
    caches = sorted(Path("/kaggle/working/furhat_emotion").glob("exp2-*/exp2_features.npz"),
                    key=lambda p: p.stat().st_mtime)
    if not caches or not all((VIDEO_DIR / f"{p}_{s}").is_file()
                             for p in ("P02", "P03") for s in ("features.npz", "frames.csv")):
        raise FileNotFoundError("Kernel restarted and the E2/E4 caches are not in /kaggle/working. "
                                "Re-run E0, E1, E2, E4 (E3/E5 not needed), then this cell.")
    z = np.load(caches[-1])
    X_syn, y_syn = z[f"train_{CROP}_{LAYER}"], z["y_train"]
    video = {}
    for person in ("P02", "P03"):
        df = pd.read_csv(VIDEO_DIR / f"{person}_frames.csv")
        video[person] = (df, dict(np.load(VIDEO_DIR / f"{person}_features.npz")))
    print("Loaded caches:", caches[-1], "+", VIDEO_DIR)
PERSONS = tuple(video)


def make_head(kind="logreg"):
    clf = (LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000) if kind == "logreg"
           else __import__("sklearn.svm", fromlist=["LinearSVC"]).LinearSVC(
               C=1.0, class_weight="balanced", max_iter=10000, random_state=SEED))
    return make_pipeline(StandardScaler(), clf)


def decision_scores(head, X):
    """I return n x 7 scores in CLASS_NAMES order. A class that was absent from training (for example real-only has no fear/disgust) gets -inf."""
    present = list(head.steps[-1][1].classes_)
    s = head.decision_function(X)
    S = np.full((len(X), len(LABELS)), -np.inf)
    S[:, present] = s
    return S


def person_arrays(person):
    """I return the features, label ids, trial ids and prompt names of one person's frames that have exactly one face."""
    df, feats = video[person]
    face = df.loc[df.face].reset_index(drop=True)
    if len(face) != len(feats[LAYER]):
        raise ValueError(f"{person}: {len(face)} one-face rows vs {len(feats[LAYER])} feature rows")
    return feats[LAYER], face.prompt.map(NAME_TO_ID).to_numpy(), face.trial.to_numpy(), face.prompt.to_numpy()


def fit_mixed(train_persons, trial_weight, synthetic=True):
    """I fit a logistic head on the synthetic images (weight 1 each) plus the real frames (I spread trial_weight over each trial's frames)."""
    Xs, ys, ws = [], [], []
    if synthetic:
        Xs.append(X_syn); ys.append(y_syn); ws.append(np.ones(len(y_syn)))
    for p in train_persons:
        X, lab, trials, _ = person_arrays(p)
        if trial_weight > 0:
            per_trial = pd.Series(trials).value_counts()
            Xs.append(X); ys.append(lab); ws.append(trial_weight / per_trial.loc[trials].to_numpy())
    X, lab, w = np.concatenate(Xs), np.concatenate(ys), np.concatenate(ws)
    head = make_head("logreg")
    head.fit(X, lab, logisticregression__sample_weight=w)
    return head


def trial_table(person, head):
    X, lab, trials, prompts = person_arrays(person)
    S = decision_scores(head, X)
    pred = S.argmax(1)
    rows = []
    for t in np.unique(trials):
        m = trials == t
        mean = S[m].mean(0)
        order = np.argsort(mean)[::-1]
        rows.append({"person": person, "trial": int(t), "prompt": prompts[m][0],
                     "decision": CLASS_NAMES[order[0]], "correct": CLASS_NAMES[order[0]] == prompts[m][0],
                     "frame_acc": float((pred[m] == lab[m]).mean()),
                     "margin": round(float(mean[order[0]] - mean[order[1]]), 3)})
    return pd.DataFrame(rows), lab, pred


configs = [("synthetic only", True, 0)] + [(f"synthetic + real, w={w}", True, w) for w in TRIAL_WEIGHTS if w > 0] \
          + [("real only, w=16", False, 16)]
lopo_rows, lopo_details, lopo_cm = [], {}, {}
for name, synthetic, w in configs:
    parts = []
    for test_person in PERSONS:
        others = [p for p in PERSONS if p != test_person]
        head = fit_mixed(others, w, synthetic=synthetic)
        tab, lab, pred = trial_table(test_person, head)
        parts.append(tab)
        lopo_cm[(name, test_person)] = confusion_matrix(lab, pred, labels=LABELS)
    d = pd.concat(parts, ignore_index=True)
    lopo_details[name] = d
    per_class = d.groupby("prompt").correct.sum()
    per_person = d.groupby("person").correct.sum()
    lopo_rows.append({"training": name, "trials_correct": int(d.correct.sum()), "trials": len(d),
                      "frame_acc": round(float(d.frame_acc.mean()), 3),
                      **{f"{p}_ok": int(v) for p, v in per_person.items()},
                      **{f"{c}_ok": int(v) for c, v in per_class.items()}})
lopo = pd.DataFrame(lopo_rows)
VIDEO_DIR.mkdir(parents=True, exist_ok=True)
lopo.to_csv(VIDEO_DIR / "exp2_lopo_summary.csv", index=False)
display(lopo)

# I print the frame-level confusion matrix (rows = prompted class, columns = predicted) for synthetic-only and for the best mixed setting.
best_name = lopo.sort_values(["trials_correct", "frame_acc"], ascending=False).iloc[0]["training"]
for name in ("synthetic only", best_name):
    cm = sum(lopo_cm[(name, p)] for p in PERSONS)
    cm = pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES)
    cm = cm.loc[cm.sum(axis=1) > 0]          # Only the prompted classes have true rows, so I keep just those.
    print(f"\nFrame-level confusion - {name} (rows: prompted, cols: predicted)")
    display(cm)
print("\nPer-trial detail -", best_name)
display(lopo_details[best_name].sort_values(["person", "trial"]))
