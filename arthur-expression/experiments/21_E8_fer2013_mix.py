# %% Cell E8: real faces of many identities. I mix FER2013 with DiffusionFER and I test on P02 + P03 (all 30 trials).
# I attach the Kaggle dataset "msambare/fer2013" as input (train/<class>/*.jpg, 48x48 grey).
# I need in memory: E0, E2 (extract_from_images, tqdm), E4 (VIDEO_DIR), E6 (video, X_syn, y_syn, make_head,
# decision_scores, trial_table, NAME_TO_ID, LABELS, CLASS_NAMES, SEED). I do not touch P01 here.
from PIL import Image
from sklearn.metrics import confusion_matrix

N_PER_CLASS = 600            # I sample this many FER2013 images per class (disgust only has 436, so I take all of them).
FER_WEIGHTS = [0.25, 1.0]    # I set the weight of one FER2013 image relative to one DiffusionFER image.
TEST_PERSONS = ("P02", "P03")

# --- 1. I find the train/<class> folders. ---
fer_roots = [p for p in INPUT.rglob("train")
             if p.is_dir() and all((p / c).is_dir() for c in CLASS_NAMES)]
if not fer_roots:
    raise FileNotFoundError("Attach the Kaggle dataset 'msambare/fer2013' (train/<class>/*.jpg) as input.")
fer_root = fer_roots[0]
rng = np.random.default_rng(SEED)
fer_paths, fer_labels = [], []
for c in CLASS_NAMES:
    files = sorted(p for p in (fer_root / c).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    pick = rng.choice(len(files), size=min(N_PER_CLASS, len(files)), replace=False)
    fer_paths += [files[i] for i in sorted(pick)]
    fer_labels += [NAME_TO_ID[c]] * len(pick)
y_fer = np.array(fer_labels)
print(fer_root, "| sampled", len(fer_paths), "| per class", dict(zip(CLASS_NAMES, np.bincount(y_fer, minlength=7))))

# --- 2. I extract DINOv3 features for the sample with the same extractor as everything else, and I cache them. ---
fer_cache = VIDEO_DIR / f"fer2013_n{N_PER_CLASS}_seed{SEED}_features.npz"
if fer_cache.is_file():
    z = np.load(fer_cache)
    X_fer, y_fer = z["last"], z["y"]
    print("Loaded", fer_cache)
else:
    fer_imgs = []
    for p in tqdm(fer_paths, desc="load FER2013"):
        with Image.open(p) as im:
            fer_imgs.append(im.convert("RGB"))
    X_fer = extract_from_images(fer_imgs, "FER2013 features")["last"]
    np.savez_compressed(fer_cache, last=X_fer, y=y_fer)
    del fer_imgs


# --- 3. I train a head on each training mix and I score P02 + P03. ---
def fit_blocks(blocks):
    """I take blocks as a list of (X, y, per-sample weight) and I fit one head on all of them."""
    X = np.concatenate([b[0] for b in blocks])
    lab = np.concatenate([b[1] for b in blocks])
    w = np.concatenate([np.full(len(b[1]), float(b[2])) for b in blocks])
    head = make_head("logreg")
    head.fit(X, lab, logisticregression__sample_weight=w)
    return head


mix_configs = {"DiffusionFER only (baseline)": [(X_syn, y_syn, 1.0)],
               "FER2013 only": [(X_fer, y_fer, 1.0)]}
for fw in FER_WEIGHTS:
    mix_configs[f"DiffusionFER + FER2013 (w={fw})"] = [(X_syn, y_syn, 1.0), (X_fer, y_fer, fw)]

mix_rows, mix_tables, mix_cm = [], {}, {}
for name, blocks in mix_configs.items():
    head = fit_blocks(blocks)
    parts, cm = [], np.zeros((len(LABELS), len(LABELS)), int)
    for person in TEST_PERSONS:
        tab, lab, pred = trial_table(person, head)
        parts.append(tab)
        cm += confusion_matrix(lab, pred, labels=LABELS)
    d = pd.concat(parts, ignore_index=True)
    mix_tables[name], mix_cm[name] = d, cm
    per_class = d.groupby("prompt").correct.sum()
    per_person = d.groupby("person").correct.sum()
    mix_rows.append({"training": name, "trials_correct": int(d.correct.sum()), "trials": len(d),
                     "frame_acc": round(float(d.frame_acc.mean()), 3),
                     **{f"{p}_ok": int(v) for p, v in per_person.items()},
                     **{f"{c}_ok": int(v) for c, v in per_class.items()}})
mix = pd.DataFrame(mix_rows)
mix.to_csv(VIDEO_DIR / "exp2_fer2013_mix.csv", index=False)
display(mix)

best_mix = mix.sort_values(["trials_correct", "frame_acc"], ascending=False).iloc[0]["training"]
cm = pd.DataFrame(mix_cm[best_mix], index=CLASS_NAMES, columns=CLASS_NAMES)
print(f"\nFrame-level confusion - {best_mix} (rows: prompted, cols: predicted)")
display(cm.loc[cm.sum(axis=1) > 0])
print("\nPer-trial detail -", best_mix)
display(mix_tables[best_mix].sort_values(["person", "trial"]))
