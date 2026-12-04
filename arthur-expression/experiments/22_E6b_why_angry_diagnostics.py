# %% Cell E6b: WHY angry? (1) I check where the true class ranks, (2) I split the logits by quadrant, (3) I look at the faces.
# I need E6 in memory (X_syn, y_syn, video, person_arrays, make_head, decision_scores, PERSONS) and, for (3),
# E0/E1/E4 (faces, train, recordings, yunet, detect_single, align_crop, clip_8fps).
import matplotlib.pyplot as plt
from PIL import Image

head = make_head("logreg")
head.fit(X_syn, y_syn)                                   # This is the synthetic-only head, my E6 baseline.
scaler, clf = head.steps[0][1], head.steps[-1][1]
PROMPTED = ["neutral", "happy", "sad", "surprise", "angry"]
QUADS = ["top-left", "top-right", "bottom-left", "bottom-right"]   # This is the patch_2x2 concat order from encode_patch2x2.
D = X_syn.shape[1] // 4

# (1) Where does the true class rank among the 7 scores? 0 means top. If sad is usually 2nd, the boundary is
#     close; if it is 5th or 6th, the synthetic sad prototype is simply a different face.
rank_rows = []
for person in PERSONS:
    X, lab, trials, prompts = person_arrays(person)
    S = decision_scores(head, X)
    true_score = S[np.arange(len(S)), lab]
    rank = (S > true_score[:, None]).sum(1)
    rank_rows.append(pd.DataFrame({"person": person, "prompted": prompts, "rank_of_true": rank}))
ranks = pd.concat(rank_rows, ignore_index=True)
print("Rank of the prompted class among 7 scores (0 = predicted), frame counts:")
display(pd.crosstab([ranks.person, ranks.prompted], ranks.rank_of_true))

# (2) For a linear head, logit(class) = sum over quadrants of z_q . w_q + b. For each prompted class I ask which quadrant
#     pushes the ANGRY logit up, and which pushes the TRUE class's logit down. I take the mean over that class's frames.
contrib_rows = []
for person in PERSONS:
    X, lab, trials, prompts = person_arrays(person)
    Z = (X - scaler.mean_) / scaler.scale_
    for cls in PROMPTED:
        m = lab == NAME_TO_ID[cls]
        if not m.any():
            continue
        for target in dict.fromkeys(["angry", "surprise", cls]):
            w = clf.coef_[NAME_TO_ID[target]]
            per_q = (Z[m] * w).reshape(m.sum(), 4, D).sum(2).mean(0)
            contrib_rows.append({"person": person, "prompted": cls, "logit of": target,
                                 **dict(zip(QUADS, per_q.round(2))),
                                 "intercept": round(float(clf.intercept_[NAME_TO_ID[target]]), 2),
                                 "total": round(float(per_q.sum() + clf.intercept_[NAME_TO_ID[target]]), 2)})
contrib = pd.DataFrame(contrib_rows)
print("\nPer-quadrant contribution to the logit (mean over frames of the prompted class). "
      "Upper quadrants = brows/eyes, lower = mouth.")
display(contrib)

# (3) I look with my eyes: 6 synthetic sad, 6 synthetic angry, and 6 real sad frames from each person.
def synthetic_examples(label, n=6):
    ids = [i for i in train if faces.at[int(i), "emotion_label"] == label][:n]
    out = []
    for i in ids:
        with Image.open(faces.at[int(i), "resolved_path"]) as im:
            out.append(im.convert("RGB"))
    return out


def real_examples(person, label, n=6):
    df = video[person][0]
    pick = df.loc[df.face & df.prompt.eq(label)]
    pick = pick.iloc[np.linspace(0, len(pick) - 1, n).astype(int)]
    cap = cv2.VideoCapture(str(clip_8fps(person)))
    out = []
    try:
        for frame_idx in pick.frame:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
            ok, bgr = cap.read()
            det = detect_single(yunet, bgr) if ok else None
            out.append(align_crop(bgr, det) if det is not None else Image.new("RGB", (64, 64)))
    finally:
        cap.release()
    return out


rows_img = [("synthetic sad", synthetic_examples("sad")), ("synthetic angry", synthetic_examples("angry"))]
rows_img += [(f"{p} sad (real)", real_examples(p, "sad")) for p in PERSONS]
fig, axes = plt.subplots(len(rows_img), 6, figsize=(13, 2.3 * len(rows_img)))
for r, (title, imgs) in enumerate(rows_img):
    for c in range(6):
        ax = axes[r, c]
        if c < len(imgs):
            ax.imshow(imgs[c])
        ax.set_xticks([]); ax.set_yticks([])
    axes[r, 0].set_ylabel(title, fontsize=9)
plt.tight_layout(); plt.show()
