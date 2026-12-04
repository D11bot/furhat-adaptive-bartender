# =====================================================================================
# Arthur, phase 4 (part D4). I compute the numbers that our revised project plan promises and that were still missing:
#   (i)   Metric 1(a): the held-out DiffusionEmotion TEST split (194 images, never used before), DINO heads + HSEmotion zero-shot
#   (ii)  Metric 1(b): DINO versus HSEmotion on the SAME 43 human-validated trials, same P/R/F1 (leave-one-person-out)
#   (iii) Metric 1(c): I re-tune tau for the LIVE sliding window by simulating the window on the recordings
#   (iv)  I bundle everything into results_bundle plus a zip and I print the download path.
# I run this in ONE cell after: E0, E1, E2 (model + feat_train), E4 or part A/B (DINO frame features), D2 (HSEmotion objects).
# =====================================================================================
import shutil
import zipfile
from datetime import datetime
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score

_need = ["faces", "train", "val", "test", "y", "feat_train", "extract_from_images", "model",
         "hse_person", "hse_logits", "crops", "valid_trials", "tables", "frame_preds", "prf_report", "trials_from_scores",
         "person_frames", "summarise", "PHASE_DIR", "LOPO_PERSONS", "DEMO_CLASSES", "NAME_TO_ID", "CLASS_NAMES", "LABELS",
         "M_ZS5", "make_pipeline", "StandardScaler", "LogisticRegression"]
_missing = [n for n in _need if n not in globals()]
if _missing:
    raise RuntimeError(f"Run E0, E1, E2, E4/part A-B and D2 first. Missing: {_missing}")
if not hasattr(model, "config"):
    raise RuntimeError("`model` is not the DINOv3 model any more (an older D2/D3 cell overwrote it with a string). "
                       "Fix: run a cell with `del model` then re-run E0 (it reloads DINOv3), then run D4 again.")
OUT = PHASE_DIR / "results_bundle"; OUT.mkdir(parents=True, exist_ok=True)
SEED = globals().get("SEED", 42)
TRIAL_WEIGHT_DINO = 16


def dino_head(kind="logreg"):
    clf = (LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000) if kind == "logreg"
           else LinearSVC(C=1.0, class_weight="balanced", max_iter=10000, random_state=SEED))
    return make_pipeline(StandardScaler(), clf)


# ---------- DINO frame features per person: from memory (video) or from the E4 / part-A caches ----------
def dino_frames(person):
    if "video" in globals() and person in video:
        return video[person][1]["last"]
    z = np.load(VIDEO_DIR / f"{person}_features.npz")
    return z["last"]


for p in ("P02",) + tuple(LOPO_PERSONS):
    n_dino, n_hse = len(dino_frames(p)), len(hse_person[p])
    if n_dino != n_hse:
        raise ValueError(f"{p}: DINO frame features ({n_dino}) and HSEmotion logits ({n_hse}) differ - same clips/SKIP_S?")

# ================= (i) Held-out DiffusionEmotion test split =================
X_tr, y_tr = feat_train[("stored", "last")], y[train]
test_imgs = []
for i in test:
    with Image.open(faces.at[int(i), "resolved_path"]) as im:
        test_imgs.append(im.convert("RGB"))
y_te = y[test]
X_te = extract_from_images(test_imgs, "DINO test split")["last"]
S_te_hse = hse_logits(test_imgs, desc="HSEmotion test split")
demo_ids = [NAME_TO_ID[c] for c in DEMO_CLASSES]
in5 = np.isin(y_te, demo_ids)
mask5 = np.ones(7, bool); mask5[demo_ids] = False


def test_row(name, pred, pred5):
    return {"model": name, "n_test": len(y_te),
            "acc_7cls": round(accuracy_score(y_te, pred), 3),
            "macroF1_7cls": round(f1_score(y_te, pred, labels=LABELS, average="macro", zero_division=0), 3),
            "n_test_5cls": int(in5.sum()),
            "acc_5cls": round(accuracy_score(y_te[in5], pred5[in5]), 3),
            "macroF1_5cls": round(f1_score(y_te[in5], pred5[in5], labels=demo_ids, average="macro", zero_division=0), 3)}


test_rows = []
for kind in ("svm", "logreg"):
    h = dino_head(kind).fit(X_tr, y_tr)
    S = h.decision_function(X_te); S5 = S.copy(); S5[:, mask5] = -np.inf
    test_rows.append(test_row(f"DINOv3 patch_2x2 + {kind} (trained on DiffusionEmotion train)", S.argmax(1), S5.argmax(1)))
S5h = S_te_hse.copy(); S5h[:, mask5] = -np.inf
test_rows.append(test_row("HSEmotion zero-shot (no DiffusionEmotion training)", S_te_hse.argmax(1), S5h.argmax(1)))
heldout = pd.DataFrame(test_rows)
heldout.to_csv(OUT / "04_heldout_diffusionemotion_test.csv", index=False)
print("(i) Held-out DiffusionEmotion test split (used once):")
display(heldout)

# ================= (ii) DINO on the same 43 valid trials, leave-one-person-out, same metrics =================
M_DINO_SYN, M_DINO_MIX = "DINO: DiffusionEmotion only", "DINO: DiffusionEmotion + others (w=16)"


def dino_scores_for(person, train_persons, w):
    Xs, ys, ws = [X_tr], [y_tr], [np.ones(len(y_tr))]
    for q in train_persons:
        Xq = dino_frames(q); _, lab, trials, _ = person_frames(q)
        keep = np.isin(trials, list(valid_trials(q)))
        if w > 0 and keep.any():
            per_trial = pd.Series(trials[keep]).value_counts()
            Xs.append(Xq[keep]); ys.append(lab[keep]); ws.append(w / per_trial.loc[trials[keep]].to_numpy())
    head = dino_head("logreg")
    head.fit(np.concatenate(Xs), np.concatenate(ys), logisticregression__sample_weight=np.concatenate(ws))
    present = list(head.steps[-1][1].classes_)
    S = np.full((len(dino_frames(person)), 7), -np.inf); S[:, present] = head.decision_function(dino_frames(person))
    return S


cmp_rows = []
for p in LOPO_PERSONS:
    others = tuple(q for q in LOPO_PERSONS if q != p)
    for label, tp, w in ((M_DINO_SYN, (), 0), (M_DINO_MIX, others, TRIAL_WEIGHT_DINO)):
        S = dino_scores_for(p, tp, w)
        tab = trials_from_scores(p, S, store=label, restrict=DEMO_CLASSES); tables[(label, p)] = tab
        cmp_rows.append({"model": label + " [5 classes]", "held-out": p, **summarise(tab)})
for p in LOPO_PERSONS:
    cmp_rows.append({"model": M_ZS5 + " [HSEmotion]", "held-out": p, **summarise(tables[(M_ZS5, p)])})
cmp = pd.DataFrame(cmp_rows)
cmp.to_csv(OUT / "05_dino_vs_hsemotion_same_trials.csv", index=False)
print("\n(ii) DINO vs HSEmotion, same 43 valid trials, 5 classes, leave-one-person-out:")
display(cmp)
prf_cmp = []
for label in (M_DINO_SYN, M_DINO_MIX, M_ZS5):
    t = prf_report(label); t.insert(0, "model", label); prf_cmp.append(t.reset_index())
    tot = cmp[cmp.model.str.startswith(label)]
    ok = sum(int(s.split("/")[0]) for s in tot.valid); n = sum(int(s.split("/")[1]) for s in tot.valid)
    print(f"  {label:45s} {ok}/{n} = {ok / n:.3f} | trial macro-F1 {t.loc['macro', 'trial_F1']:.3f} | frame macro-F1 {t.loc['macro', 'frame_F1']:.3f}")
pd.concat(prf_cmp, ignore_index=True).to_csv(OUT / "05b_dino_vs_hsemotion_prf.csv", index=False)

# ================= (iii) tau for the LIVE sliding window: I simulate it on the recordings =================
WINDOWS_S = (1.5, 2.0, 3.0); STRIDE_S = 0.5; MIN_FRAMES = 4   # A scored trial spans about 3.9 s, so I only use windows of 3 s or less.
TAUS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
win_rows, win_detail = [], []
for p in LOPO_PERSONS:
    df_c = crops[p][0]; face = df_c.loc[df_c.face].reset_index(drop=True)
    S = hse_person[p].copy(); S[:, mask5] = -np.inf
    for t_id in sorted(valid_trials(p)):
        idx = face.index[face.trial == t_id].to_numpy()
        if len(idx) == 0:
            continue
        times = face.t.to_numpy()[idx]; prompt = face.prompt.iloc[idx[0]]
        for W in WINDOWS_S:
            start = times[0]
            while start + W <= times[-1] + 1e-6:
                m = idx[(times >= start) & (times < start + W)]
                if len(m) >= MIN_FRAMES:
                    mean = S[m].mean(0); order = np.argsort(mean)[::-1]
                    win_detail.append({"person": p, "trial": t_id, "window_s": W, "start": round(start, 2),
                                       "decision": CLASS_NAMES[order[0]], "correct": CLASS_NAMES[order[0]] == prompt,
                                       "margin": float(mean[order[0]] - mean[order[1]])})
                start += STRIDE_S
wd = pd.DataFrame(win_detail)
for W in WINDOWS_S:
    sub = wd[wd.window_s == W]
    if len(sub) == 0:
        continue
    for tau in TAUS:
        dec = sub[sub.margin >= tau]
        win_rows.append({"window_s": W, "tau": tau, "windows": len(sub), "decided": len(dec),
                         "coverage": round(len(dec) / len(sub), 3),
                         "accuracy_among_decided": round(float(dec.correct.mean()), 3) if len(dec) else np.nan})
wt = pd.DataFrame(win_rows)
wt.to_csv(OUT / "06_live_window_tau_sweep.csv", index=False)
wd.to_csv(OUT / "06b_live_window_decisions.csv", index=False)
print("\n(iii) Live-window simulation on the recordings (5 classes, HSEmotion zero-shot):")
display(wt.pivot(index="tau", columns="window_s", values=["coverage", "accuracy_among_decided"]).round(3))
ok = wt[(wt.accuracy_among_decided >= 0.95) & (wt.coverage >= 0.70)].sort_values(["window_s", "tau"])
if len(ok):
    rec = ok.sort_values(["coverage"], ascending=False).iloc[0]
    print(f"Smallest tau meeting >=95% accuracy at >=70% coverage: window {rec.window_s} s, tau = {rec.tau} "
          f"(coverage {rec.coverage}, accuracy {rec.accuracy_among_decided}) -> use these in arthur_live.py")
else:
    print("No (window, tau) pair meets >=95% @ >=70% - report the best trade-off and relax the metric or widen the window.")

# ================= (iv) Bundle =================
summary_add = f"""

## Added by D4 ({datetime.now():%Y-%m-%d %H:%M})
### (i) Held-out DiffusionEmotion test split (194 images, used once)
{heldout.to_string(index=False)}

### (ii) DINO vs HSEmotion on the same 43 human-validated trials (5 classes, leave-one-person-out)
{cmp.to_string(index=False)}

### (iii) tau for the live sliding window (coverage / accuracy among decided)
{wt.pivot(index="tau", columns="window_s", values=["coverage", "accuracy_among_decided"]).round(3).to_string()}
"""
with open(OUT / "00_summary.md", "a", encoding="utf-8") as f:
    f.write(summary_add)
zip_path = PHASE_DIR / "arthur_phase4_results.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(OUT.iterdir()):
        z.write(p, p.name)
print("=" * 78)
print(f"DOWNLOAD -> Kaggle right panel: Output -> {zip_path.relative_to('/kaggle/working')}   (full path: {zip_path})")
print("=" * 78)
