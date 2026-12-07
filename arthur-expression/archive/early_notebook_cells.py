# These are my early notebook cells (October to November). I keep them for the record; the files in experiments/ (10_... onward) replaced them.
# Each block below was one Kaggle cell, and I reproduce the markdown cells as comments. I do not run this as one file.

# %% [markdown cell 0]
# # Arthur: facial expression recognition on Kaggle
# 
# **First run:** I use the cropped DiffusionEmotion_S faces from Assignment 1. A frozen DINOv3 ViT-S/16 extracts one vector per face, and a linear SVM learns the seven expression labels from the CSV. I report validation accuracy, macro-F1 and the confusion matrix on this dataset.
# 
# **Setup for the first run:** I attach the Assignment 1 `dataset_sheet.csv` together with the cropped face images as a Kaggle Input (the unzipped folder, keeping the class sub-folders). I turn on GPU and Internet, I allow this notebook to use the `HF_TOKEN` secret from my tracking project, and I Run All. The Hugging Face account needs access to the model. I do not need to change the config unless several CSVs with the same name are mounted or I use a local model folder.
# 
# I adapted the CSV labels, the image-path checks, the stratified split and the evaluation from my Assignment 1 Task 2. The DINOv3 loading and the normalised CLS representation follow my sports-tracking project. The optional patch experiment uses four spatial regions. This is the offline perception experiment for Arthur; the live face detection and the Furhat dialogue are separate parts of the project.
# 
# [My sports-tracking feature extractor](https://github.com/D11bot/dinov3-sports-tracking/blob/main/src/features.py) - [DINOv3 checkpoint and access](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m) - [Kaggle notebook settings](https://www.kaggle.com/docs/notebooks)

# %% [markdown cell 1]
# ## 1. I configure the run
# 
# A single GPU is enough. The GPU runs the frozen backbone and the SVM runs on the CPU. By default I train on the training set and report validation results. I leave the test set untouched while I decide what to use.

# %% [code cell 2]
from pathlib import Path

INPUT = Path("/kaggle/input")
OUTPUT_ROOT = Path("/kaggle/working/furhat_emotion")
CSV_PATH = None       # I can give the exact path of the Assignment 1 dataset_sheet.csv here (optional).
IMAGE_ROOT = None     # I can give the image directory here, for example Path("/kaggle/input/.../cropped") (optional).
MODEL_DIR = None      # I can give a complete Hugging Face checkpoint folder, including its processor (optional).
MODEL_ID = "facebook/dinov3-vits16-pretrain-lvd1689m"

SEED = 42
BATCH_SIZE = 16
COMPARE_PATCHES = True     # I compare CLS with spatial patch pooling.
RUN_FINAL_TEST = False     # I enable this only once I have fixed my experiment choices.

# %% [markdown cell 3]
# ## 2. I audit the images and I make one shared split
# 
# The CSV column `expression` gives the label; I use the folder name only as a cross-check. The audit keeps every row, including missing files. A relative path in the split manifest identifies each face on either teammate's machine. With the same available images in CSV order and seed 42, I reproduce the full-data Assignment 1 split.

# %% [code cell 4]
import tempfile
import numpy as np
import pandas as pd
from IPython.display import display
from sklearn.model_selection import train_test_split

CLASS_NAMES = ["neutral", "happy", "sad", "surprise", "fear", "disgust", "angry"]
LABELS = list(range(len(CLASS_NAMES)))

def find_sheet():
    if CSV_PATH is not None:
        sheet = Path(CSV_PATH)
        if not sheet.is_file():
            raise FileNotFoundError(f"Check CSV_PATH: {sheet}")
        return sheet
    matches = sorted(p for p in INPUT.rglob("dataset_sheet.csv") if "__MACOSX" not in p.parts)
    if len(matches) != 1:
        raise ValueError(f"Found {len(matches)} dataset_sheet.csv files: {matches}. "
                         "Attach the extracted Assignment 1 data or set CSV_PATH in cell 1.")
    return matches[0]

def find_face(root, csv_key):
    key = Path(csv_key.replace("\\", "/"))
    if key.is_absolute() or ".." in key.parts or not key.name:
        raise ValueError(f"Expected a relative image path in the CSV: {csv_key}")
    prefixes = {"diffusionemotion_s_cropped", "difussionemotion_s_cropped", "cropped"}
    tail = Path(*key.parts[1:]) if key.parts[0].lower() in prefixes else key
    candidates = (root / key, root / "cropped" / tail, root / "DiffusionEmotion_S_cropped" / tail,
                  root / "DifussionEmotion_S_cropped" / tail, root / tail, root / "cropped" / key, root / "cropped" / tail.parent / tail, root / tail.parent / tail)
    return next((path.resolve() for path in candidates if path.is_file()), None)

sheet = find_sheet()
root = Path(IMAGE_ROOT) if IMAGE_ROOT is not None else sheet.parent
rows = pd.read_csv(sheet, encoding="utf-8-sig")
required = {"subDirectory_filePath", "expression"}
if not required.issubset(rows.columns):
    raise ValueError(f"Expected {sorted(required)}. Found {rows.columns.tolist()}.")
labels = pd.to_numeric(rows["expression"], errors="raise")
if not labels.isin(LABELS).all():
    raise ValueError("Unexpected expression IDs. This mapping is for DiffusionEmotion_S.")
rows = rows.assign(csv_path=rows["subDirectory_filePath"].str.strip().str.replace("\\", "/", regex=False),
                   expression=labels.astype(int))
rows["emotion_label"] = rows["expression"].map(dict(enumerate(CLASS_NAMES)))
rows["resolved_path"] = [find_face(root, key) for key in rows["csv_path"]]
rows["folder_matches_label"] = [Path(k).parent.name.lower() == lbl
                                 for k, lbl in zip(rows["csv_path"], rows["emotion_label"])]
rows["available"] = rows["resolved_path"].notna()
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
out = Path(tempfile.mkdtemp(prefix="run-", dir=OUTPUT_ROOT))
rows.to_csv(out / "dataset_audit.csv", index=False)
faces = rows.loc[rows["available"]].reset_index(drop=True).copy()
print(f"CSV: {sheet}\nUsable: {len(faces)} / {len(rows)}   "
      f"Missing: {(~rows['available']).sum()}   Folder/label disagreements: {(~rows['folder_matches_label']).sum()}")
print("Run directory:", out)
if len(faces) != len(rows):
    display(rows.loc[~rows["available"], ["csv_path", "emotion_label"]].head(10))
if faces["resolved_path"].duplicated().any():
    raise ValueError("More than one CSV row resolves to the same image. Check dataset_audit.csv.")
if faces["expression"].value_counts().reindex(LABELS, fill_value=0).min() < 10:
    raise ValueError("Too few images in one or more classes. Inspect dataset_audit.csv and set IMAGE_ROOT "
                     "to the directory containing the seven class folders if needed.")

indices = np.arange(len(faces))
y = faces["expression"].to_numpy()
trainval, test = train_test_split(indices, test_size=0.15, stratify=y, random_state=SEED)
train, val = train_test_split(trainval, test_size=0.15 / 0.85,
                              stratify=y[trainval], random_state=SEED)
split_ids = {"train": train, "val": val, "test": test}
faces["split"] = ""
for split, ids in split_ids.items():
    faces.loc[ids, "split"] = split
faces[["csv_path", "expression", "emotion_label", "split"]].to_csv(out / "split_manifest.csv", index=False)
display(pd.crosstab(faces["emotion_label"], faces["split"]).reindex(index=CLASS_NAMES, columns=split_ids))

# %% [markdown cell 5]
# ## 3. I load the frozen backbone
# 
# I use the image processor that comes with this checkpoint. For the online route I enable Internet and attach the Kaggle secret `HF_TOKEN` from the account that has model access. For the local route I set `MODEL_DIR` to the complete Transformers-format ViT-S/16 folder. In both cases the model code needs a compatible Transformers version.

# %% [code cell 6]
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from packaging.version import Version

# I check the metadata before importing Transformers, so that an upgrade is picked up in this kernel.
try:
    needs_install = Version(version("transformers")) < Version("4.56.0")
except PackageNotFoundError:
    needs_install = True
if needs_install:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "transformers==4.57.6"])
    if "transformers" in sys.modules:
        raise RuntimeError("Transformers was already loaded. Restart the kernel and Run All again.")

# %% [code cell 7]
import os
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU")

if MODEL_DIR is not None:
    model_source = str(Path(MODEL_DIR))
    load_args = {"local_files_only": True}
else:
    model_source = MODEL_ID
    token = os.environ.get("HF_TOKEN")
    if not token:
        try:
            from kaggle_secrets import UserSecretsClient
            token = UserSecretsClient().get_secret("HF_TOKEN")
        except Exception:
            raise RuntimeError("Enable HF_TOKEN for this notebook in Kaggle Secrets, or set MODEL_DIR.") from None
    load_args = {"token": token}

processor = AutoImageProcessor.from_pretrained(model_source, **load_args)
model = AutoModel.from_pretrained(model_source, **load_args).to(device).eval()
model.requires_grad_(False)
if model.config.model_type != "dinov3_vit" or model.config.hidden_size != 384 or model.config.patch_size != 16:
    raise ValueError("Expected the DINOv3 ViT-S/16 checkpoint (384-dimensional embeddings).")
print("Backbone:", MODEL_ID, "| hidden size:", model.config.hidden_size)

# %% [markdown cell 8]
# ## 4. I extract one feature vector per cropped face
# 
# **CLS** is the whole-face representation from my tracking project. With `COMPARE_PATCHES=True`, the same forward pass also gives me **patch_2x2**: I divide the patch grid into four quadrants, I average the patch vectors inside each one, and I concatenate them in reading order. So the classifier can give different weights to the upper and lower face. For the first comparison I keep the data, the classifier and the settings fixed.

# %% [code cell 9]
import torch.nn.functional as F
from tqdm.auto import tqdm

def encode_images(images, use_patches):
    batch = processor(images=images, return_tensors="pt").to(device)
    with torch.inference_mode():
        output = model(**batch)
        vectors = {"cls": F.normalize(output.pooler_output, dim=-1)}
        if use_patches:
            # The hidden states start with CLS and the learned register tokens. Only the trailing grid is spatial.
            height, width = batch["pixel_values"].shape[-2:]
            step = model.config.patch_size
            grid_h, grid_w = height // step, width // step
            start = 1 + model.config.num_register_tokens
            patch = output.last_hidden_state[:, start:]
            if patch.shape[1] != grid_h * grid_w or min(grid_h, grid_w) < 2:
                raise ValueError("Unexpected patch grid. Check the checkpoint and image processor.")
            grid = patch.reshape(len(images), grid_h, grid_w, -1)
            quarters = [part.mean(dim=(1, 2)) for band in grid.tensor_split(2, dim=1)
                        for part in band.tensor_split(2, dim=2)]
            vectors["patch_2x2"] = F.normalize(torch.cat(quarters, dim=1), dim=-1)
    return {name: vector.cpu().float().numpy() for name, vector in vectors.items()}

def extract(ids, use_patches, description):
    batches = {}
    for start in tqdm(range(0, len(ids), BATCH_SIZE), desc=description):
        images = []
        for idx in ids[start:start + BATCH_SIZE]:
            path = faces.at[int(idx), "resolved_path"]
            try:
                with Image.open(path) as image:
                    images.append(image.convert("RGB"))
            except OSError as exc:
                raise RuntimeError(f"Cannot decode {path}. Fix the input before comparing models.") from exc
        for name, array in encode_images(images, use_patches).items():
            batches.setdefault(name, []).append(array)
    return {name: np.concatenate(parts) for name, parts in batches.items()}

train_x = extract(train, COMPARE_PATCHES, "Train faces")
val_x = extract(val, COMPARE_PATCHES, "Validation faces")
print("Training feature shapes:", {name: values.shape for name, values in train_x.items()})

# %% [markdown cell 10]
# ## 5. I train the classifier and I look at the validation performance
# 
# I fit the scaler and the SVM on the training data only. Each row of the confusion matrix is a true expression and the diagonal counts the correct predictions. Macro-F1 gives each of the seven classes the same weight. I save the split manifest so I can share this exact split with the teammate working on the LLM side.

# %% [code cell 11]
import json
import joblib
import matplotlib.pyplot as plt
from importlib.metadata import version
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

def evaluate(name, split, ids, pred):
    truth = y[ids]
    score = {"features": name, "split": split, "n": len(ids),
             "accuracy": accuracy_score(truth, pred),
             "macro_f1": f1_score(truth, pred, labels=LABELS, average="macro", zero_division=0)}
    prefix = out / f"{name}_{split}"
    per_class = classification_report(truth, pred, labels=LABELS, target_names=CLASS_NAMES,
                                      output_dict=True, zero_division=0)
    prefix.with_suffix(".json").write_text(json.dumps({**score, "report": per_class}, indent=2))
    cm = confusion_matrix(truth, pred, labels=LABELS)
    fig, ax = plt.subplots(figsize=(8, 6))
    ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(ax=ax, cmap="Blues",
                                                                xticks_rotation=45, colorbar=False)
    ax.set_title(f"{name} - {split}")
    fig.tight_layout()
    fig.savefig(out / f"{name}_{split}_confusion.png", dpi=140)
    plt.show()
    plt.close(fig)
    pd.DataFrame({"csv_path": faces.iloc[ids]["csv_path"].to_numpy(), "true_id": truth,
                  "predicted_id": pred}).to_csv(out / f"{name}_{split}_predictions.csv", index=False)
    return score

heads = {}
scores = []
for name, values in train_x.items():
    head = make_pipeline(StandardScaler(), LinearSVC(C=1.0, class_weight="balanced",
                                                      max_iter=10000, random_state=SEED))
    head.fit(values, y[train])
    heads[name] = head
    joblib.dump(head, out / f"{name}_svm.joblib")
    scores.append(evaluate(name, "val", val, head.predict(val_x[name])))

validation = pd.DataFrame(scores).sort_values("macro_f1", ascending=False, kind="stable")
validation.to_csv(out / "validation_summary.csv", index=False)
display(validation.round(4))
selected = validation.iloc[0]["features"]
config = {"checkpoint": MODEL_ID, "checkpoint_revision": getattr(model.config, "_commit_hash", None),
          "classes_in_id_order": CLASS_NAMES, "seed": SEED, "batch_size": BATCH_SIZE,
          "split_sizes": {key: len(ids) for key, ids in split_ids.items()},
          "normalization": "L2 per feature vector, then train-fitted StandardScaler",
          "selected_features": selected, "patch_comparison": COMPARE_PATCHES,
          "versions": {p: version(p) for p in ("torch", "transformers", "scikit-learn", "Pillow")}}
(out / "run_config.json").write_text(json.dumps(config, indent=2))
processor.save_pretrained(out / "image_processor")
print("Selected by validation macro-F1:", selected, "| Files:", out)

# %% [markdown cell 12]
# ## 6. I predict the expression of one face
# 
# I try the saved classifier on one validation face. Later I can pass a webcam face crop through the same processor, feature extractor and classifier. The labels describe the visible expressions in the dataset.

# %% [code cell 13]
example = faces.iloc[int(val[0])]
with Image.open(example["resolved_path"]) as img:
    face = img.convert("RGB")
features = encode_images([face], use_patches=(selected == "patch_2x2"))
pred_id = int(heads[selected].predict(features[selected])[0])
display(face.resize((160, 160)))
print(f"CSV label: {example['emotion_label']} | Predicted: {CLASS_NAMES[pred_id]}")

# %% [markdown cell 14]
# ## 7. Final test and saved outputs
# 
# I enable `RUN_FINAL_TEST` only once I have chosen the model settings on validation. This cell evaluates only the selected classifier. I use Kaggle **Save Version** with outputs to keep the run, and I download `split_manifest.csv`, `validation_summary.csv`, the confusion matrices, `run_config.json` and the selected `.joblib` head. To use it with a webcam I keep the processor, the same frozen backbone and the same feature mode.

# %% [code cell 15]
if RUN_FINAL_TEST:
    features = extract(test, selected == "patch_2x2", "Held-out test faces")[selected]
    final_score = evaluate(selected, "test", test, heads[selected].predict(features))
    display(pd.DataFrame([final_score]).round(4))
else:
    print("Validation run complete. Held-out test images have not been evaluated.")
print("Output directory:", out)

# %% [code cell 16]
# I export the trained patch classifier for the Windows webcam demo.
import base64
from zipfile import ZIP_DEFLATED, ZipFile
from IPython.display import HTML, display

feature_name = "patch_2x2"
pipeline = heads[feature_name]
scale, svm = pipeline.steps[0][1], pipeline.steps[1][1]
calculated = ((val_x[feature_name].astype(np.float64) - scale.mean_) / scale.scale_) @ svm.coef_.T + svm.intercept_
portable_pred = svm.classes_[calculated.argmax(axis=1)]
np.testing.assert_array_equal(portable_pred, pipeline.predict(val_x[feature_name]))
assert len(portable_pred) == 194

export_dir = out / "webcam_export"
export_dir.mkdir(exist_ok=True)
np.savez_compressed(export_dir / "head.npz", mean=scale.mean_, scale=scale.scale_,
                    coef=svm.coef_, intercept=svm.intercept_, classes=svm.classes_)
bundle = out / "furhat_webcam_model.zip"
with ZipFile(bundle, "w", compression=ZIP_DEFLATED) as archive:
    archive.write(export_dir / "head.npz", "model/head.npz")
    archive.write(out / "run_config.json", "model/run_config.json")
    for file in (out / "image_processor").glob("*.json"):
        archive.write(file, "model/image_processor/" + file.name)
print(f"Portable classifier matches Kaggle on {len(portable_pred)} / {len(portable_pred)} validation feature vectors.")
print("Saved:", bundle)
data_uri = base64.b64encode(bundle.read_bytes()).decode("ascii")
display(HTML(f'<a download="furhat_webcam_model.zip" href="data:application/zip;base64,{data_uri}">Download trained webcam model</a>'))

# %% [code cell 17]
# I check the webcam program on the same validation faces before I use a real camera.
from pathlib import Path
from tempfile import TemporaryDirectory
from huggingface_hub import hf_hub_download
import importlib.util
from zipfile import ZipFile
import json

with TemporaryDirectory() as temp:
    check_dir = Path(temp)
    with ZipFile(bundle) as archive:
        archive.extractall(check_dir)
    snapshot = Path(hf_hub_download(MODEL_ID, "config.json", local_files_only=True)).parent
    print("DINOv3 snapshot:", snapshot.name)
    script_file = check_dir / "webcam.py"
    script_file.write_text("\"\"\"Predict visible facial expressions with the frozen Kaggle DINOv3 model.\"\"\"\nimport argparse\nfrom collections import Counter, deque\nimport json\nfrom pathlib import Path\nimport time\n\nimport cv2\nimport numpy as np\nfrom PIL import Image\nimport torch\nimport torch.nn.functional as F\nfrom transformers import AutoImageProcessor, AutoModel\n\nROOT = Path(__file__).resolve().parent\n\n\nclass ExpressionModel:\n    def __init__(self, directory, checkpoint=None, device=None):\n        config = json.loads((directory / \"run_config.json\").read_text(encoding=\"utf-8\"))\n        if config[\"selected_features\"] != \"patch_2x2\":\n            raise ValueError(\"This webcam demo requires the patch_2x2 classifier.\")\n        self.names = config[\"classes_in_id_order\"]\n        self.device = torch.device(device or (\"cuda\" if torch.cuda.is_available() else \"cpu\"))\n        source = checkpoint or config[\"checkpoint\"]\n        options = {\"local_files_only\": True} if checkpoint else {\"revision\": config[\"checkpoint_revision\"]}\n        self.processor = AutoImageProcessor.from_pretrained(directory / \"image_processor\", local_files_only=True)\n        self.backbone = AutoModel.from_pretrained(source, **options).to(self.device).eval()\n        with np.load(directory / \"head.npz\", allow_pickle=False) as head:\n            self.mean = head[\"mean\"]\n            self.scale = head[\"scale\"]\n            self.coef = head[\"coef\"]\n            self.intercept = head[\"intercept\"]\n            self.classes = head[\"classes\"]\n        size = 4 * self.backbone.config.hidden_size\n        if self.coef.shape != (len(self.names), size) or self.mean.shape != (size,):\n            raise ValueError(\"Classifier and backbone feature dimensions do not match.\")\n\n    @torch.inference_mode()\n    def predict(self, face):\n        batch = self.processor(images=face.convert(\"RGB\"), return_tensors=\"pt\").to(self.device)\n        features = self.backbone(**batch).last_hidden_state\n        step = self.backbone.config.patch_size\n        gh, gw = [n // step for n in batch[\"pixel_values\"].shape[-2:]]\n        patch = features[:, 1 + self.backbone.config.num_register_tokens:]\n        grid = patch.reshape(1, gh, gw, -1)\n        quarters = [part.mean(dim=(1, 2)) for band in grid.tensor_split(2, dim=1)\n                    for part in band.tensor_split(2, dim=2)]\n        embedding = F.normalize(torch.cat(quarters, dim=1), dim=-1).cpu().float().numpy()[0]\n        standardized = (embedding.astype(np.float64) - self.mean) / self.scale\n        scores = self.coef @ standardized + self.intercept\n        return self.names[int(self.classes[int(scores.argmax())])]\n\n\ndef overlap(a, b):\n    x, y, w, h = a\n    u, v, s, t = b\n    intersect = max(0, min(x + w, u + s) - max(x, u)) * max(0, min(y + h, v + t) - max(y, v))\n    return intersect / (w * h + s * t - intersect)\n\n\nclass FaceHistory:\n    \"\"\"Report a label after a full five-frame window with a current majority.\"\"\"\n    def __init__(self):\n        self.votes = deque(maxlen=5)\n        self.box = None\n\n    def clear(self):\n        self.votes.clear()\n        self.box = None\n\n    def update(self, label, box):\n        if self.box is not None and overlap(self.box, box) < 0.3:\n            self.clear()\n        self.box = box\n        self.votes.append(label)\n        if len(self.votes) == self.votes.maxlen:\n            winner, count = Counter(self.votes).most_common(1)[0]\n            if count >= 3 and winner == label:\n                return winner\n        return \"unknown\"\n\n\ndef run_camera(model, camera_id):\n    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + \"haarcascade_frontalface_default.xml\")\n    if cascade.empty():\n        raise RuntimeError(\"OpenCV could not load its frontal-face detector.\")\n    cap = cv2.VideoCapture(camera_id)\n    history = FaceHistory()\n    last_status = None\n    try:\n        if not cap.isOpened():\n            raise RuntimeError(f\"Cannot open camera {camera_id}. Check Windows camera access or try --camera 1.\")\n        while True:\n            ok, frame = cap.read()\n            if not ok:\n                raise RuntimeError(\"The camera stopped returning frames.\")\n            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)\n            detected = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))\n            raw, stable = \"-\", \"unknown\"\n            if len(detected) == 1:\n                box = tuple(int(v) for v in detected[0])\n                x, y, w, h = box\n                rgb = cv2.cvtColor(frame[y:y+h, x:x+w], cv2.COLOR_BGR2RGB)\n                start = time.perf_counter()\n                raw = model.predict(Image.fromarray(rgb))\n                duration = (time.perf_counter() - start) * 1000\n                stable = history.update(raw, box)\n                detail = f\"Crop inference {duration:.0f} ms\"\n                cv2.rectangle(frame, (x, y), (x+w, y+h), (50, 220, 70), 2)\n            else:\n                history.clear()\n                detail = \"No face\" if len(detected) == 0 else \"Multiple faces\"\n            if stable != last_status:\n                print(json.dumps({\"expression\": stable}), flush=True)\n                last_status = stable\n            for line, msg in enumerate((f\"Raw: {raw}   Stable: {stable}\", detail, \"Q or Esc to quit\")):\n                origin = (10, 27 + 28 * line)\n                cv2.putText(frame, msg, origin, cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 0, 0), 3)\n                cv2.putText(frame, msg, origin, cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 1)\n            cv2.imshow(\"Arthur | webcam perception\", frame)\n            if cv2.waitKey(1) & 0xFF in (27, ord(\"q\"), ord(\"Q\")):\n                break\n    finally:\n        cap.release()\n        cv2.destroyAllWindows()\n\n\ndef main():\n    parser = argparse.ArgumentParser(description=__doc__)\n    parser.add_argument(\"--camera\", type=int, default=0, help=\"Local camera index\")\n    parser.add_argument(\"--image\", type=Path, help=\"Classify one already-cropped face and exit\")\n    parser.add_argument(\"--checkpoint\", type=Path, help=\"Optional local Hugging Face DINOv3 checkpoint directory\")\n    parser.add_argument(\"--device\", choices=(\"cpu\", \"cuda\"), help=\"Default selects CUDA when available\")\n    args = parser.parse_args()\n    model = ExpressionModel(ROOT / \"model\", args.checkpoint, args.device)\n    if args.image:\n        with Image.open(args.image) as face:\n            print(model.predict(face))\n    else:\n        run_camera(model, args.camera)\n\n\nif __name__ == \"__main__\":\n    main()", encoding="utf-8")
    spec = importlib.util.spec_from_file_location("arthur_webcam_check", script_file)
    demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo)
    app = demo.ExpressionModel(check_dir / "model", checkpoint=snapshot, device=str(device))
    expected = pipeline.predict(val_x["patch_2x2"])
    observed = []
    for idx in val:
        with Image.open(faces.at[int(idx), "resolved_path"]) as face_img:
            observed.append(app.predict(face_img))
    reference = [CLASS_NAMES[int(label)] for label in expected]
    equal = sum(a == b for a, b in zip(observed, reference))
    print(f"Webcam inference on cropped images: {equal} / {len(reference)} predictions match the Kaggle notebook.")
    assert equal == len(reference)
    detector = demo.cv2.CascadeClassifier(demo.cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    assert not detector.empty()
    history = demo.FaceHistory()
    box = (10,10,80,80)
    assert [history.update("happy", box) for _ in range(5)] == ["unknown"]*4 + ["happy"]
    assert history.update("happy",(300,100,80,80)) == "unknown"
    history.clear()
    assert history.update("sad",box) == "unknown"
    print("Detector loaded; temporal voting, face-change reset and missing-face reset passed.")

# %% [code cell 18]
# Arthur: I test a recorded webcam clip on Kaggle.
# I use a private input named arthur_webcam.mp4, or I enter an exact mounted path below.
VIDEO_PATH = None
RUN_FOLDER = None  # Optional: the directory of my own saved run that contains patch_2x2_svm.joblib.

from pathlib import Path
from collections import Counter, deque
from tempfile import TemporaryDirectory, mkdtemp
import csv
import json
import os
import subprocess

import cv2
import numpy as np
import torch
from PIL import Image
from IPython.display import Video, display


def get_video_predictor():
    # I reuse the notebook model that is already loaded and the head trained on all 901 training faces.
    if "heads" in globals() and "patch_2x2" in heads and callable(globals().get("encode_images")):
        def predict_live_session(face):
            vector = encode_images([face], use_patches=True)["patch_2x2"]
            return CLASS_NAMES[int(heads["patch_2x2"].predict(vector)[0])]
        return predict_live_session

    # A fresh Kaggle session can read the saved Version 1 output of my original notebook.
    if RUN_FOLDER is None:
        root = Path("/kaggle/working/furhat_emotion/run-jomtqp9f")
        if not (root / "patch_2x2_svm.joblib").is_file():
            matches = list(Path("/kaggle/input").rglob("run-jomtqp9f/patch_2x2_svm.joblib"))
            if len(matches) != 1:
                raise FileNotFoundError("Attach your saved Version 1 notebook output using Add Input, "
                                        "or set RUN_FOLDER to your own saved patch classifier directory.")
            root = matches[0].parent
    else:
        root = Path(RUN_FOLDER)
    import joblib
    from kaggle_secrets import UserSecretsClient
    from transformers import AutoImageProcessor, AutoModel
    from torch.nn.functional import normalize

    cfg = json.loads((root / "run_config.json").read_text())
    classifier = joblib.load(root / "patch_2x2_svm.joblib")  # My own saved Version 1 output.
    prep = AutoImageProcessor.from_pretrained(root / "image_processor", local_files_only=True)
    token = os.environ.get("HF_TOKEN") or UserSecretsClient().get_secret("HF_TOKEN")
    target = "cuda" if torch.cuda.is_available() else "cpu"
    backbone = AutoModel.from_pretrained(cfg["checkpoint"], token=token,
        revision="114c1379950215c8b35dfcd4e90a5c251dde0d32").to(target).eval()

    @torch.inference_mode()
    def predict_saved(face):
        batch = prep(images=face, return_tensors="pt").to(target)
        features = backbone(**batch).last_hidden_state[:, 1 + backbone.config.num_register_tokens:]
        gh, gw = [n // backbone.config.patch_size for n in batch["pixel_values"].shape[-2:]]
        grid = features.reshape(1, gh, gw, -1)
        quarters = [piece.mean(dim=(1, 2)) for row in grid.tensor_split(2, dim=1)
                    for piece in row.tensor_split(2, dim=2)]
        vector = normalize(torch.cat(quarters, dim=1), dim=-1).float().cpu().numpy()
        return cfg["classes_in_id_order"][int(classifier.predict(vector)[0])]
    return predict_saved


def box_iou(a, b):
    x, y, w, h = a
    u, v, s, t = b
    iw = max(0, min(x+w, u+s) - max(x,u))
    ih = max(0, min(y+h, v+t) - max(y,v))
    intersection = iw * ih
    return intersection / (w*h + s*t - intersection)


def annotate_clip(source, destination, predict):
    destination.mkdir(parents=True, exist_ok=True)
    detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    if detector.empty():
        raise RuntimeError("Could not load OpenCV's frontal face detector.")
    cap = cv2.VideoCapture(str(source))
    history, previous = deque(maxlen=5), None
    writer = None
    counters = Counter()
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {source}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("Video frame rate is missing. Export a standard MP4 and retry.")
        step = max(1, round(fps / 8))  # I aim for about 8 predictions per second of video.
        with TemporaryDirectory() as temp, (destination / "predictions.csv").open("w", newline="") as f:
            log = csv.writer(f)
            log.writerow(["frame", "video_seconds", "faces", "raw", "stable", "x", "y", "w", "h"])
            index = -1
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                index += 1
                if index % step:
                    continue
                h, w = frame.shape[:2]
                frame = frame[:h//2*2, :w//2*2]
                if writer is None:
                    tmp_file = Path(temp) / "review.mp4"
                    writer = cv2.VideoWriter(str(tmp_file), cv2.VideoWriter_fourcc(*"mp4v"),
                                             fps / step, (frame.shape[1], frame.shape[0]))
                    if not writer.isOpened():
                        raise RuntimeError("OpenCV could not create the preview file.")
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                boxes = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60,60))
                raw, stable, box = "unknown", "unknown", None
                if len(boxes) == 1:
                    box = tuple(map(int, boxes[0]))
                    if previous is not None and box_iou(previous, box) < 0.3:
                        history.clear()
                    x, y, w, h = box
                    face = Image.fromarray(cv2.cvtColor(frame[y:y+h,x:x+w], cv2.COLOR_BGR2RGB))
                    raw = predict(face)
                    history.append(raw)
                    label, votes = Counter(history).most_common(1)[0]
                    if len(history) == 5 and votes >= 3 and label == raw:
                        stable = label
                    cv2.rectangle(frame, (x,y), (x+w,y+h), (70,225,70), 2)
                else:
                    history.clear()
                previous = box
                log.writerow([index, round(index/fps,3), len(boxes), raw, stable, *(box or ("",)*4)])
                text = f"{index/fps:.1f}s  Faces: {len(boxes)}  Raw: {raw}  Stable: {stable}"
                cv2.putText(frame, text, (8,28), cv2.FONT_HERSHEY_SIMPLEX, .58, (0,0,0), 3)
                cv2.putText(frame, text, (8,28), cv2.FONT_HERSHEY_SIMPLEX, .58, (255,255,255), 1)
                writer.write(frame)
                counters[stable] += 1
            if writer is None:
                raise ValueError("The file contained no decodable frames.")
            writer.release()
            writer = None
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp_file), "-an",
                            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                            str(destination / "review.mp4")], check=True)
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    return counters


def run_recorded_webcam(video_path=None):
    if video_path is None:
        candidates = sorted(Path("/kaggle/input").rglob("arthur_webcam.mp4"))
        if not candidates:
            print("Ready. Attach arthur_webcam.mp4 as a private Kaggle Input, then rerun this cell.")
            return
        if len(candidates) != 1:
            raise ValueError("Several files match. Set VIDEO_PATH to the exact video you want.")
        video_path = candidates[0]
    source = Path(video_path)
    if not source.is_file():
        raise FileNotFoundError(f"Check VIDEO_PATH: {source}")
    predict = get_video_predictor()
    result = Path(mkdtemp(prefix="arthur_video_", dir="/kaggle/working"))
    counts = annotate_clip(source, result, predict)
    print("Predictions by stable label (sampled frames):", dict(counts))
    print("Files:", result / "review.mp4", result / "predictions.csv", sep="\n")
    display(Video(str(result / "review.mp4"), embed=True, width=640))


run_recorded_webcam(VIDEO_PATH)

# %% [code cell 19]
# I diagnose the recorded clip without labelling frames.
from pathlib import Path
from collections import Counter, deque
import pandas as pd

def diagnose_clip(csv_file):
    data = pd.read_csv(csv_file)
    status = []
    previous, recent = None, deque(maxlen=5)
    for row in data.itertuples():
        if row.faces != 1:
            status.append("no face" if row.faces == 0 else "multiple faces")
            previous = None
            recent.clear()
            continue
        box = tuple(int(getattr(row,k)) for k in ("x","y","w","h"))
        if previous is not None and box_iou(previous, box) < .3:
            recent.clear()
        previous = box
        recent.append(row.raw)
        if row.stable != "unknown":
            status.append("stable label")
        elif len(recent) < 5:
            status.append("waiting for 5 predictions")
        elif Counter(recent).most_common(1)[0][1] < 3:
            status.append("no majority")
        else:
            status.append("latest disagrees with majority")
    data["reason"] = status
    single = data.faces.eq(1)
    print("CLIP:", csv_file)
    print("Sampled frames:", len(data), "| one face:", int(single.sum()),
          "| stable label:", int(data.stable.ne("unknown").sum()))
    print("REASONS:", data.reason.value_counts().to_dict())
    print("RAW, one-face frames:", data.loc[single,"raw"].value_counts().to_dict())
    print("STABLE, all frames:", data.stable.value_counts().to_dict())
    blocks = (data["video_seconds"] // 5).astype(int) * 5
    print("Stable predictions by five-second bin (start time in seconds):")
    display(pd.crosstab(blocks.rename("start_s"), data.stable))
    data.to_csv(csv_file.with_name("diagnostic_frames.csv"), index=False)
    return data

logs = list(Path("/kaggle/working").glob("arthur_video_*/predictions.csv"))
if not logs:
    raise FileNotFoundError("Run the recorded-video cell first.")
clip_diagnostics = diagnose_clip(max(logs, key=lambda p:p.stat().st_mtime))

# %% [code cell 20]
# I compare detected face crops on labelled validation images, then I look at their effect on this recording.
import cv2
import numpy as np
import pandas as pd
from PIL import Image
from pathlib import Path
from sklearn.metrics import accuracy_score, f1_score
from IPython.display import display

def face_region(image, box, padding):
    x,y,w,h = map(int, box)
    dx, dy = round(w*padding), round(h*padding)
    return image.crop((max(0,x-dx),max(0,y-dy),min(image.width,x+w+dx),min(image.height,y+h+dy)))

def classify_crop_pairs(samples):
    records = []
    modes = list(samples[0][1]) if samples else []
    for start in range(0,len(samples),12):
        part = samples[start:start+12]
        table = pd.DataFrame([sample[0] for sample in part])
        for mode in modes:
            images = [sample[1][mode] for sample in part]
            vectors = encode_images(images, use_patches=True)["patch_2x2"]
            table[mode] = [CLASS_NAMES[int(i)] for i in heads["patch_2x2"].predict(vectors)]
        records.append(table)
    return pd.concat(records,ignore_index=True) if records else pd.DataFrame()

crop_detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
val_samples = []
for idx in val:
    item = faces.iloc[int(idx)]
    with Image.open(item["resolved_path"]) as source_im:
        full = source_im.convert("RGB")
    gray = cv2.cvtColor(np.asarray(full),cv2.COLOR_RGB2GRAY)
    boxes = crop_detector.detectMultiScale(gray,scaleFactor=1.1,minNeighbors=5,minSize=(60,60))
    if len(boxes)==1:
        val_samples.append(({"id":int(idx),"truth":item["emotion_label"]},
                            {"as_trained":full, "tight":face_region(full,boxes[0],0), "pad20":face_region(full,boxes[0],.2)}))
if not val_samples:
    raise ValueError("No single-face validation crops found.")
val_crop_ab = classify_crop_pairs(val_samples)
del val_samples
print("CROP VALIDATION: single face",len(val_crop_ab),"/",len(val))
for mode in ("as_trained","tight","pad20"):
    correct = (val_crop_ab.truth==val_crop_ab[mode]).sum()
    print(mode, "correct", int(correct), "accuracy",round(accuracy_score(val_crop_ab.truth,val_crop_ab[mode]),4),
          "macro_f1",round(f1_score(val_crop_ab.truth,val_crop_ab[mode],labels=CLASS_NAMES,average="macro",zero_division=0),4))
    print("angry_to_surprise:",int(((val_crop_ab.truth=="angry") & (val_crop_ab[mode]=="surprise")).sum()),
          "/", int((val_crop_ab.truth=="angry").sum()))
srcs = [Path(VIDEO_PATH)] if VIDEO_PATH is not None else list(Path("/kaggle/input").rglob("arthur_webcam.mp4"))
if len(srcs)!=1:
    raise ValueError("Set VIDEO_PATH to this recording, then run again.")
record = clip_diagnostics.loc[clip_diagnostics.faces.eq(1)].set_index("frame")
cap = cv2.VideoCapture(str(srcs[0]))
clip_parts, pending = [], []
try:
    k = -1
    while True:
        ok, bgr = cap.read()
        if not ok: break
        k += 1
        if k not in record.index: continue
        row = record.loc[k]
        rgb = Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
        padded = face_region(rgb, [row.x,row.y,row.w,row.h], .2)
        pending.append(({"frame":k,"video_seconds":row.video_seconds,"tight":row.raw},{"pad20":padded}))
        if len(pending)==12:
            clip_parts.append(classify_crop_pairs(pending))
            pending=[]
finally:
    cap.release()
if pending:
    clip_parts.append(classify_crop_pairs(pending))
clip_ab = pd.concat(clip_parts,ignore_index=True)
assert len(clip_ab)==len(record)
clip_path = max(logs,key=lambda p:p.stat().st_mtime).parent
val_crop_ab.to_csv(clip_path/"validation_crop_comparison.csv",index=False)
clip_ab.to_csv(clip_path/"webcam_crop_comparison.csv",index=False)
print("VIDEO CROP CHECK:",len(clip_ab),"one-face frames | changed",int((clip_ab.tight!=clip_ab.pad20).sum()))
print("TIGHT:",clip_ab.tight.value_counts().to_dict())
print("PAD20:",clip_ab.pad20.value_counts().to_dict())

# %% [code cell 21]
# I score the prompted clips automatically. I upload the single download arthur_prompts.zip as a private Input.
PROMPT_INPUT = None  # Optional path to one arthur_prompts.zip or arthur_prompt_manifest.json.
import json
import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from zipfile import ZipFile
import pandas as pd
from IPython.display import display

def prompt_source(root, override):
    if override is not None:
        return Path(override)
    manifests = list(root.rglob("arthur_prompt_manifest.json"))
    zips = list(root.rglob("arthur_prompts.zip"))
    if len(manifests) == 1 and not zips:
        return manifests[0]
    if len(zips) == 1 and not manifests:
        return zips[0]
    if not manifests and not zips:
        return None
    raise ValueError("Several sessions match. Set PROMPT_INPUT to the one you want to score.")

def read_prompt_session(source, temp):
    mf = "arthur_prompt_manifest.json"
    if source.is_dir():
        source = source / mf
    if source.suffix.lower() == ".zip":
        with ZipFile(source) as z:
            meta = json.loads(z.read(mf))
            for t in meta["trials"]:
                name = t["file"]
                if not re.fullmatch(r"trial_[0-9]{2}\.(mp4|webm)", name):
                    raise ValueError("Invalid trial filename in recorder manifest.")
                with z.open(name) as src, (temp / name).open("wb") as dst:
                    shutil.copyfileobj(src, dst)
        root = temp
    else:
        root = source.parent
        meta = json.loads(source.read_text(encoding="utf-8"))
    trials = meta["trials"]
    allowed = {"neutral","angry","surprise","speaking"}
    if meta["format"] != 1 or not trials or len({t["file"] for t in trials}) != len(trials):
        raise ValueError("Unexpected recorder manifest or duplicate trial IDs.")
    for t in trials:
        if t["prompt"] not in allowed or not re.fullmatch(r"trial_[0-9]{2}\.(mp4|webm)", t["file"]):
            raise ValueError("Invalid trial in manifest.")
        if not (root/t["file"]).is_file():
            raise FileNotFoundError(t["file"])
    return root, trials

def trial_vote(values):
    counts = values.value_counts()
    if not len(counts) or 2*counts.iloc[0] <= len(values):
        return "unknown"
    return counts.index[0]

def score_prompts(source=None):
    src = prompt_source(Path("/kaggle/input"),source)
    if src is None:
        print("Ready for arthur_prompts.zip. Run this cell again after attaching the private Input.")
        return
    if not callable(globals().get("get_video_predictor")) or not callable(globals().get("annotate_clip")):
        raise RuntimeError("Run the earlier cell titled 'Arthur | test a recorded webcam clip on Kaggle' first.")
    predict = get_video_predictor()
    results = Path(mkdtemp(prefix="arthur_prompted_",dir="/kaggle/working"))
    rows = []
    with TemporaryDirectory() as temp:
        root, trials = read_prompt_session(src,Path(temp))
        for trial in trials:
            path = root / trial["file"]
            dest = results / path.stem
            # Browser recordings can have a variable frame rate or a missing duration in WebM.
            fixed = Path(temp) / "fixed_rate.mp4"
            subprocess.run(["ffmpeg","-y","-loglevel","error","-i",str(path),"-an",
                            "-vf","fps=8,pad=ceil(iw/2)*2:ceil(ih/2)*2","-c:v","libx264",
                            "-preset","ultrafast","-crf","16","-pix_fmt","yuv420p",str(fixed)],check=True)
            annotate_clip(fixed,dest,predict)
            frames = pd.read_csv(dest/"predictions.csv")
            # One result per clip. I allow one second for the five-frame voting window to fill.
            review = frames.loc[frames.video_seconds >= 1.0]
            raw = trial_vote(review.raw)
            stable = trial_vote(review.stable)
            rows.append({"clip":path.name,"prompt":trial["prompt"],"sampled_frames_after_1s":len(review),
                         "single_face_frames":int(review.faces.eq(1).sum()),"raw_vote":raw,"stable_vote":stable,
                         "stable_surprise_frames":int(review.stable.eq("surprise").sum())})
    table = pd.DataFrame(rows)
    scored = table.loc[table.prompt.ne("speaking")]
    display(table)
    if len(scored):
        for name in ("raw_vote","stable_vote"):
            right = int(scored[name].eq(scored.prompt).sum())
            print(f"Prompt agreement ({name}): {right}/{len(scored)} clips; unknowns count in the denominator.")
        display(pd.crosstab(scored.prompt,scored.stable_vote))
    print("Speaking is an unscored probe. See its frame counts and annotated review video.")
    table.to_csv(results/"prompt_summary.csv",index=False)
    print("Files:",results)
    return table

prompt_results = score_prompts(PROMPT_INPUT)

# %% [code cell 22]
from pathlib import Path
from collections import Counter
import json

root = Path("/kaggle/input")
recordings = {}

for person in ["P02", "P03"]:
    matches = list(root.rglob(f"arthur_meeting_{person}.json"))
    if len(matches) != 1:
        raise ValueError(f"{person}: expected 1 JSON file, found {len(matches)}")

    manifest = matches[0]
    meta = json.loads(manifest.read_text(encoding="utf-8-sig"))
    video = manifest.parent / meta["video"]
    if not video.is_file():
        raise FileNotFoundError(f"Missing video: {video}")

    recordings[person] = {"video": video, "segments": meta["segments"]}
    counts = Counter(s["prompt"] for s in meta["segments"])
    print(person, "|", video.name, "|", dict(counts))

# %% [code cell 23]
from pathlib import Path
import runpy

script = next(Path("/kaggle/input").rglob("restore_arthur_model.py"))
RUN_FOLDER = runpy.run_path(str(script))["restore_model"]()

# %% [code cell 24]
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
import subprocess
import pandas as pd

# I reuse the video prediction function and the trained classifier from my original notebook.
predict = get_video_predictor()
p02_dir = Path(mkdtemp(prefix="arthur_P02_", dir="/kaggle/working"))

# I convert everything to 8 fps, so I can line up the predictions with the JSON by seconds.
with TemporaryDirectory() as tmp:
    video_8fps = Path(tmp) / "P02_8fps.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(recordings["P02"]["video"]),
        "-an", "-vf", "fps=8:start_time=0", "-c:v", "libx264",
        "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(video_8fps)
    ], check=True)
    annotate_clip(video_8fps, p02_dir, predict)

# I first look at the first angry segment, and I skip the first 1 s as in the earlier evaluation rule.
frames = pd.read_csv(p02_dir / "predictions.csv")
trial = next(s for s in recordings["P02"]["segments"] if s["prompt"] == "angry")
part = frames.loc[
    (frames["video_seconds"] >= trial["start_s"] + 1) &
    (frames["video_seconds"] < trial["end_s"])
]

print("Prompt:", trial["prompt"], "| Trial:", trial["trial"])
print("Frames with one face:", int(part["faces"].eq(1).sum()), "/", len(part))
print("Raw predictions:", part["raw"].value_counts().to_dict())
print("Stable predictions:", part["stable"].value_counts().to_dict())
print("Saved to:", p02_dir)

# %% [code cell 25]
import pandas as pd

frames = pd.read_csv(p02_dir / "predictions.csv")
rows = []

for segment in recordings["P02"]["segments"]:
    prompt = segment["prompt"]
    if prompt == "speaking":
        continue  # I analyse the ordering segment separately; it is not one of the 15 expressions.

    # Same as before: I skip the first 1 s of every segment.
    part = frames.loc[
        (frames["video_seconds"] >= segment["start_s"] + 1) &
        (frames["video_seconds"] < segment["end_s"])
    ]
    if part.empty:
        raise ValueError(f"No frames found for trial {segment['trial']}")

    # I take a label as the result of the segment only if more than half of the frames support it.
    votes = part["stable"].value_counts()
    prediction = votes.index[0] if votes.iloc[0] > len(part) / 2 else "unknown"

    rows.append({
        "trial": segment["trial"],
        "round": segment["round"],
        "prompt": prompt,
        "prediction": prediction,
        "correct": prediction == prompt,
        "frames": len(part),
        "one_face_frames": int(part["faces"].eq(1).sum()),
    })

p02_summary = pd.DataFrame(rows)
p02_summary.to_csv(p02_dir / "trial_summary.csv", index=False)
display(p02_summary)

print(f"Correct: {p02_summary['correct'].sum()} / {len(p02_summary)}")
print("Predictions for the 3 angry segments:",
      p02_summary.loc[p02_summary["prompt"] == "angry", "prediction"].tolist())

# %% [markdown cell 26]
# I look at the remaining 286 frames: how many have no face, and how many have more than one face? This tells me whether I should look at missed detections next, or at things in the picture that were wrongly boxed as faces.

# %% [code cell 27]
parts = []
for s in recordings["P02"]["segments"]:
    if s["prompt"] == "speaking":
        continue
    part = frames.loc[
        (frames["video_seconds"] >= s["start_s"] + 1) &
        (frames["video_seconds"] < s["end_s"])
    ]
    parts.append(part)

scored = pd.concat(parts)
print("Frames with no face:", (scored["faces"] == 0).sum())
print("Frames with exactly one face:", (scored["faces"] == 1).sum())
print("Frames with more than one face:", (scored["faces"] > 1).sum())

# %% [code cell 28]
import cv2
import matplotlib.pyplot as plt

cap = cv2.VideoCapture(str(p02_dir / "review.mp4"))
neutral_trials = [s for s in recordings["P02"]["segments"] if s["prompt"] == "neutral"]
fig, axes = plt.subplots(len(neutral_trials), 2, figsize=(10, 3 * len(neutral_trials)),
                         squeeze=False)

for row, s in enumerate(neutral_trials):
    part = frames.loc[
        (frames["video_seconds"] >= s["start_s"] + 1) &
        (frames["video_seconds"] < s["end_s"])
    ]
    detected = part[part["faces"] == 1]
    missed = part[part["faces"] == 0]

    for ax in axes[row]:
        ax.axis("off")
    if detected.empty or missed.empty:
        axes[row, 0].set_title(f"Trial {s['trial']}: no pair available")
        continue

    left = detected.iloc[len(detected) // 2]
    right = missed.loc[(missed["video_seconds"] - left["video_seconds"]).abs().idxmin()]

    for ax, item, label in zip(axes[row], [left, right], ["1 face", "0 faces"]):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(item["frame"]))
        ok, image = cap.read()
        if ok:
            ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        ax.set_title(f"Trial {s['trial']} | {label} | {item['video_seconds']:.2f}s")

cap.release()
plt.tight_layout()
plt.show()

# %% [markdown cell 29]
# This is about annotate_clip() in the notebook. The Haar detector looks for the face from scratch in every frame and does not track the box from the previous frame. Even if the person hardly moves, one frame can pass the detection and the next one can be missed. As soon as a detection is missed, the code outputs unknown and clears the last 5 frames of expression history. So one missed frame also affects the stability of the next few frames. This explains why there was always a person in the picture and yet all 15 segments ended up as unknown.

# %% [code cell 30]
import subprocess
import cv2
import pandas as pd
from huggingface_hub import hf_hub_download

weights = hf_hub_download(
    repo_id="opencv/face_detection_yunet",
    filename="face_detection_yunet_2023mar.onnx",
)
yunet = cv2.FaceDetectorYN.create(weights, "", (320, 320), 0.90)

# As last time, I generate an 8 fps video from the original recording, so the frame numbers line up.
video_8fps = p02_dir / "P02_clean_8fps.mp4"
subprocess.run([
    "ffmpeg", "-y", "-loglevel", "error",
    "-i", str(recordings["P02"]["video"]),
    "-an", "-vf", "fps=8:start_time=0",
    "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
    str(video_8fps),
], check=True)

comparison = scored[["frame", "video_seconds", "faces"]].copy()
comparison = comparison.rename(columns={"faces": "haar_faces"})
wanted = set(comparison["frame"])
counts = {}

cap = cv2.VideoCapture(str(video_8fps))
try:
    for frame_id in range(max(wanted) + 1):
        if not cap.grab():
            raise RuntimeError(f"The video ended early, at frame {frame_id}")
        if frame_id not in wanted:
            continue

        ok, image = cap.retrieve()
        if not ok:
            raise RuntimeError(f"I could not read frame {frame_id}")
        height, width = image.shape[:2]
        yunet.setInputSize((width, height))
        _, boxes = yunet.detect(image)
        counts[frame_id] = 0 if boxes is None else len(boxes)
finally:
    cap.release()

comparison["yunet_faces"] = comparison["frame"].map(counts)
for col in ["haar_faces", "yunet_faces"]:
    n = comparison[col]
    print(f"{col}:  no face {(n == 0).sum()} | "
          f"one face {(n == 1).sum()} | several faces {(n > 1).sum()}")

recovered = (comparison["haar_faces"] == 0) & (comparison["yunet_faces"] == 1)
print(f"Of the 281 frames the Haar detector missed, YuNet finds exactly one face in {recovered.sum()}")

# %% [code cell 31]
from collections import Counter, deque
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
import csv
import math
import subprocess

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from IPython.display import display


def yunet_boxes(detector, frame):
    height, width = frame.shape[:2]
    detector.setInputSize((width, height))
    _, detections = detector.detect(frame)
    boxes = []
    if detections is None:
        return boxes
    for detection in detections:
        x, y, w, h = map(float, detection[:4])
        left = max(0, math.floor(x))
        top = max(0, math.floor(y))
        right = min(width, math.ceil(x + w))
        bottom = min(height, math.ceil(y + h))
        if left < right and top < bottom:
            boxes.append((left, top, right - left, bottom - top))
    return boxes


def annotate_clip(source, destination, predict, *, detector_weights=None):
    destination.mkdir(parents=True, exist_ok=True)
    if detector_weights is None:
        from huggingface_hub import hf_hub_download
        detector_weights = hf_hub_download("opencv/face_detection_yunet", "face_detection_yunet_2023mar.onnx")
    detector = cv2.FaceDetectorYN.create(str(detector_weights), "", (320, 320), 0.90)
    cap = cv2.VideoCapture(str(source))
    history, previous = deque(maxlen=5), None
    writer = None
    counters = Counter()
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {source}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("Video frame rate is missing. Export a standard MP4 and retry.")
        step = max(1, round(fps / 8))  # I aim for about 8 predictions per second of video.
        with TemporaryDirectory() as temp, (destination / "predictions.csv").open("w", newline="") as f:
            log = csv.writer(f)
            log.writerow(["frame", "video_seconds", "faces", "raw", "stable", "x", "y", "w", "h"])
            index = -1
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                index += 1
                if index % step:
                    continue
                h, w = frame.shape[:2]
                frame = frame[:h//2*2, :w//2*2]
                if writer is None:
                    tmp_file = Path(temp) / "review.mp4"
                    writer = cv2.VideoWriter(str(tmp_file), cv2.VideoWriter_fourcc(*"mp4v"),
                                             fps / step, (frame.shape[1], frame.shape[0]))
                    if not writer.isOpened():
                        raise RuntimeError("OpenCV could not create the preview file.")
                boxes = yunet_boxes(detector, frame)
                raw, stable, box = "unknown", "unknown", None
                if len(boxes) == 1:
                    box = boxes[0]
                    if previous is not None and box_iou(previous, box) < 0.3:
                        history.clear()
                    x, y, w, h = box
                    face = Image.fromarray(cv2.cvtColor(frame[y:y+h,x:x+w], cv2.COLOR_BGR2RGB))
                    raw = predict(face)
                    history.append(raw)
                    label, votes = Counter(history).most_common(1)[0]
                    if len(history) == 5 and votes >= 3 and label == raw:
                        stable = label
                    cv2.rectangle(frame, (x,y), (x+w,y+h), (70,225,70), 2)
                else:
                    history.clear()
                previous = box
                log.writerow([index, round(index/fps,3), len(boxes), raw, stable, *(box or ("",)*4)])
                text = f"{index/fps:.1f}s  Faces: {len(boxes)}  Raw: {raw}  Stable: {stable}"
                cv2.putText(frame, text, (8,28), cv2.FONT_HERSHEY_SIMPLEX, .58, (0,0,0), 3)
                cv2.putText(frame, text, (8,28), cv2.FONT_HERSHEY_SIMPLEX, .58, (255,255,255), 1)
                writer.write(frame)
                counters[stable] += 1
            if writer is None:
                raise ValueError("The file contained no decodable frames.")
            writer.release()
            writer = None
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp_file), "-an",
                            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                            str(destination / "review.mp4")], check=True)
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    return counters


# I use a fresh output directory so the Haar baseline stays available.
p02_yunet_dir = Path(mkdtemp(prefix="arthur_P02_yunet_", dir=p02_dir.parent))
annotate_clip(video_8fps, p02_yunet_dir, predict, detector_weights=weights)
yunet_frames = pd.read_csv(p02_yunet_dir / "predictions.csv")

# I use the same scoring rule as the Haar run, including the unknown frames in the vote.
trial_rows = []
for segment in recordings["P02"]["segments"]:
    if segment["prompt"] == "speaking":
        continue
    part = yunet_frames.loc[
        (yunet_frames["video_seconds"] >= segment["start_s"] + 1)
        & (yunet_frames["video_seconds"] < segment["end_s"])
    ]
    if part.empty:
        raise ValueError(f"No sampled frames for trial {segment['trial']}. Check the input video and timestamps.")
    votes = part["stable"].value_counts()
    prediction = votes.index[0] if votes.iloc[0] * 2 > len(part) else "unknown"
    trial_rows.append({
        "trial": segment["trial"], "round": segment["round"], "prompt": segment["prompt"],
        "prediction": prediction, "correct": prediction == segment["prompt"],
        "frames": len(part), "one_face_frames": int(part["faces"].eq(1).sum()),
    })

p02_yunet_summary = pd.DataFrame(trial_rows)
p02_yunet_summary.to_csv(p02_yunet_dir / "trial_summary.csv", index=False)
display(p02_yunet_summary)
print("One face (scored frames):", p02_yunet_summary["one_face_frames"].sum(), "/", p02_yunet_summary["frames"].sum())
print("Correct trials:", p02_yunet_summary["correct"].sum(), "/", len(p02_yunet_summary))
print("Unknown trials:", p02_yunet_summary["prediction"].eq("unknown").sum(), "/", len(p02_yunet_summary))
print("Saved to:", p02_yunet_dir)

# %% [code cell 32]
for s in recordings["P02"]["segments"]:
    if s["prompt"] != "sad":
        continue

    part = yunet_frames.loc[
        (yunet_frames["video_seconds"] >= s["start_s"] + 1)
        & (yunet_frames["video_seconds"] < s["end_s"])
    ]

    print(f"\nTrial {s['trial']} | prompt sad | {len(part)} frames")
    print("Single-frame prediction raw:   ", part["raw"].value_counts().to_dict())
    print("After smoothing stable:", part["stable"].value_counts().to_dict())

# %% [markdown cell 33]
# Here I ran into a problem: the expression features learned from the DiffusionFER still images transfer only partly to P02's real webcam recording, especially for sad. This difference between the training data and the real use case is usually called the domain gap.
# 
# The most convincing case is the three sad segments: 94 frames had exactly one face, and not a single frame was classified as sad by the model. So the problem appears before the voting. On the other hand, all three of P02's neutral segments were right, and two of the three surprise segments too. So some expressions already transfer, and some work very badly on this participant.
# 
# One more key point: when the model processes video, it still only sees single still faces. So it is worth checking how much the faces labelled sad in DiffusionFER differ from a real person doing sad on request, in expression intensity, personal habits and crop framing.

# %% [code cell 34]
from tempfile import TemporaryDirectory

p03_faces = []

with TemporaryDirectory() as tmp:
    # As for P02, I convert to 8 fps so the video frames line up with the seconds in the JSON.
    clip = Path(tmp) / "P03_8fps.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(recordings["P03"]["video"]),
        "-an", "-vf", "fps=8:start_time=0",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        str(clip),
    ], check=True)

    cap = cv2.VideoCapture(str(clip))
    try:
        for s in recordings["P03"]["segments"]:
            if s["prompt"] == "speaking":
                continue

            times = np.linspace(s["start_s"] + 1.5, s["end_s"] - 0.5, 4)
            for t in times:
                frame_id = round(t * 8)
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError(f"I could not read frame {frame_id} of P03")

                boxes = yunet_boxes(yunet, frame)
                if len(boxes) == 1:
                    x, y, w, h = boxes[0]
                    crop = frame[y:y+h, x:x+w]
                    p03_faces.append({
                        "trial": s["trial"],
                        "label": s["prompt"],
                        "image": Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)),
                    })
    finally:
        cap.release()

print("Faces usable for training:", len(p03_faces), "/ 60")
print("Images per class:", dict(Counter(item["label"] for item in p03_faces)))

# %% [code cell 35]
# P03 baseline before training: I reuse P02's YuNet, expression classifier and voting rule.
p03_baseline_dir = Path(mkdtemp(prefix="arthur_P03_baseline_", dir="/kaggle/working"))

with TemporaryDirectory() as tmp:
    clip = Path(tmp) / "P03_8fps.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(recordings["P03"]["video"]),
        "-an", "-vf", "fps=8:start_time=0",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        str(clip),
    ], check=True)
    annotate_clip(clip, p03_baseline_dir, predict, detector_weights=weights)

p03_frames = pd.read_csv(p03_baseline_dir / "predictions.csv")
rows = []

for s in recordings["P03"]["segments"]:
    if s["prompt"] == "speaking":
        continue

    # Same as for P02: I skip the first 1 s of every segment and I keep unknown in the vote.
    part = p03_frames.loc[
        (p03_frames["video_seconds"] >= s["start_s"] + 1)
        & (p03_frames["video_seconds"] < s["end_s"])
    ]
    if part.empty:
        raise ValueError(f"Trial {s['trial']} got no frames; I should check the timestamps")

    votes = part["stable"].value_counts()
    prediction = votes.index[0] if votes.iloc[0] * 2 > len(part) else "unknown"
    rows.append({
        "trial": s["trial"],
        "prompt": s["prompt"],
        "prediction": prediction,
        "correct": prediction == s["prompt"],
        "frames": len(part),
        "one_face_frames": int(part["faces"].eq(1).sum()),
        "raw_sad_frames": int(part["raw"].eq("sad").sum()),
    })

p03_baseline = pd.DataFrame(rows)
p03_baseline.to_csv(p03_baseline_dir / "trial_summary.csv", index=False)
display(p03_baseline)
print("P03 segments correct:", p03_baseline["correct"].sum(), "/", len(p03_baseline))
print("Results saved in:", p03_baseline_dir)

# %% [markdown cell 36]
# In P02's three sad segments the frame model never once said sad; in P03's three segments 0, 1 and 9 frames were classified as sad. In the last one the model chose sad in 9 of 32 frames, so it does pick up cues that match the training label in some frames, but not for long enough to get the whole segment right.
# 
# So what we can write in the report for now is: in six sad performances by two participants the model never recognised a whole segment correctly, and individual differences in how people perform the expression are one possible reason.

# %% [markdown cell 37]
# OpenCV Zoo's Progressive Teacher. It has official pretrained weights, a Python example, and it supports seven expression classes including sad and angry. It also uses YuNet, which I already have working, and it can align the face with the five landmarks that YuNet gives. So I can compare my own DINOv3 + SVM directly with a purpose-trained expression model on the same video frames.

# %% [code cell 38]
# Kaggle: I paste this below the P02 YuNet baseline, in the same notebook session.
# I use that cell's clean 8 fps video, its frame log and its IoU function.
# Reference: https://huggingface.co/opencv/facial_expression_recognition
from collections import Counter, deque
from pathlib import Path
from tempfile import mkdtemp
import runpy

import cv2
import pandas as pd
from huggingface_hub import hf_hub_download
from IPython.display import display

repo = "opencv/facial_expression_recognition"
revision = "b473270576eabddaacffd08adb4bed27b3fc54e6"
helper = hf_hub_download(repo, "facial_fer_model.py", revision=revision)
onnx = hf_hub_download(repo, "facial_expression_recognition_mobilefacenet_2022july.onnx", revision=revision)
fer_class = runpy.run_path(helper)["FacialExpressionRecog"]
fer = fer_class(onnx)
fer_detector = cv2.FaceDetectorYN.create(str(weights), "", (320, 320), 0.90)
aliases = {"surprised": "surprise", "fearful": "fear"}


def compare_p02(video, baseline, segments):
    logs = baseline.set_index("frame", verify_integrity=True).sort_index()
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open the clean P02 video: {video}")
    trials = []
    try:
        for seg in segments:
            label = seg["prompt"]
            if label == "speaking":
                continue
            scored = logs.loc[(logs.video_seconds >= seg["start_s"] + 1)
                              & (logs.video_seconds < seg["end_s"])]
            if scored.empty:
                raise ValueError(f"No baseline frames for trial {seg['trial']}")
            first, last = int(scored.index[0]), int(scored.index[-1])
            # Four preceding frames reproduce the baseline's five-frame history.
            warmup = max(0, first - 4)
            cap.set(cv2.CAP_PROP_POS_FRAMES, warmup)
            history, previous = deque(maxlen=5), None
            raw_votes, stable_votes = Counter(), Counter()
            for idx in range(warmup, last + 1):
                ok, frame = cap.read()
                if not ok:
                    raise ValueError(f"Cannot read P02 frame {idx}")
                row = logs.loc[idx]
                raw, stable = "unknown", "unknown"
                if row.faces == 1:
                    # I use the same accepted face and I recover its five alignment landmarks.
                    box = (row.x, row.y, row.w, row.h)
                    h, w = frame.shape[:2]
                    fer_detector.setInputSize((w, h))
                    _, faces_now = fer_detector.detect(frame)
                    if faces_now is None:
                        raise ValueError(f"Cannot reproduce the baseline detection at frame {idx}. Check video_8fps.")
                    face = max(faces_now, key=lambda f: box_iou(box, f[:4]))
                    if box_iou(box, face[:4]) < .5:
                        raise ValueError(f"Baseline and video have different face locations at frame {idx}.")
                    name = fer.getDesc(int(fer.infer(frame, face[:-1])[0]))
                    raw = aliases.get(name, name)
                    if previous is not None and box_iou(previous, box) < .3:
                        history.clear()
                    previous = box
                    history.append(raw)
                    if len(history) == 5 and history.count(raw) >= 3:
                        stable = raw
                else:
                    history.clear()
                    previous = None
                if idx >= first:
                    raw_votes[raw] += 1
                    stable_votes[stable] += 1

            def trial_prediction(votes):
                winner, n = votes.most_common(1)[0]
                return winner if 2 * n > len(scored) else "unknown"

            trials.append({
                "trial": seg["trial"], "prompt": label, "frames": len(scored),
                "DINO_raw_correct_frames": int(scored.raw.eq(label).sum()),
                "OpenCV_raw_correct_frames": raw_votes[label],
                "DINO_prediction": trial_prediction(Counter(scored.stable)),
                "OpenCV_prediction": trial_prediction(stable_votes),
            })
    finally:
        cap.release()
    result = pd.DataFrame(trials)
    result["DINO_correct"] = result.DINO_prediction.eq(result.prompt)
    result["OpenCV_correct"] = result.OpenCV_prediction.eq(result.prompt)
    return result


p02_fer_comparison = compare_p02(video_8fps, yunet_frames, recordings["P02"]["segments"])
p02_fer_counts = p02_fer_comparison.groupby("prompt").agg(
    trials=("trial", "count"), DINO_correct=("DINO_correct", "sum"),
    OpenCV_correct=("OpenCV_correct", "sum"))
display(p02_fer_counts, p02_fer_comparison)
out_fer = Path(mkdtemp(prefix="opencv_fer_", dir=p02_yunet_dir.parent))
p02_fer_comparison.to_csv(out_fer / "P02_trial_comparison.csv", index=False)
print("Saved:", out_fer / "P02_trial_comparison.csv")

# %% [code cell 39]
# This is a Kaggle notebook extension. I run it after the P03 crop cell and the P02 YuNet baseline.
# Today: TRAIN_P03. Later, in the same session: run_final_p01(arthur_run).
# In a later session I can select a saved run with MODE = "TEST_P01" and SAVED_RUN.
MODE = "TRAIN_P03"
SAVED_RUN = None  # The model folder (it contains run_config.json) for TEST_P01 after a restart.

from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory, mkdtemp
from collections import Counter, deque
import json
import os
import shutil
import subprocess
import zipfile

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from IPython.display import display
from sklearn.base import clone
from sklearn.model_selection import train_test_split
import cv2

ARTHUR_LABELS = ["neutral", "happy", "sad", "surprise", "fear", "disgust", "angry"]
ARTHUR_REPO = "facebook/dinov3-vits16-pretrain-lvd1689m"
ARTHUR_REVISION = "114c1379950215c8b35dfcd4e90a5c251dde0d32"
ARTHUR_INPUT = Path("/kaggle/input")
ARTHUR_WORK = Path("/kaggle/working")


def source_head_and_processor_dir():
    # The restored model contains the measured baseline classifier, but no training images.
    folder = globals().get("RUN_FOLDER")
    folders = [Path(folder)] if folder else []
    folders += [ARTHUR_WORK / "furhat_emotion/run-jomtqp9f"]
    folders += sorted(ARTHUR_WORK.glob("arthur_restored_*"), reverse=True)
    for folder in folders:
        model_file = folder / "patch_2x2_svm.joblib"
        if model_file.is_file():
            return joblib.load(model_file), folder / "image_processor"
    live = globals().get("heads", {})
    if "patch_2x2" in live:
        return live["patch_2x2"], None
    raise FileNotFoundError("Run your original restore_model() cell and set RUN_FOLDER to its return value.")


def arthur_encoder(processor_dir=None):
    if callable(globals().get("encode_images")) and globals().get("processor") is not None:
        return lambda images: encode_images(images, use_patches=True)["patch_2x2"], processor

    import torch
    from transformers import AutoImageProcessor, AutoModel
    from torch.nn.functional import normalize

    model_source = globals().get("MODEL_DIR") or ARTHUR_REPO
    local_model = Path(model_source).is_dir()
    kwargs = {} if local_model else {"revision": ARTHUR_REVISION}
    try:
        backbone = AutoModel.from_pretrained(model_source, local_files_only=True, **kwargs)
    except OSError:
        if local_model:
            raise
        token = os.environ.get("HF_TOKEN")
        if not token:
            from kaggle_secrets import UserSecretsClient
            token = UserSecretsClient().get_secret("HF_TOKEN")
        kwargs["token"] = token
        backbone = AutoModel.from_pretrained(model_source, **kwargs)
    device_for_features = "cuda" if torch.cuda.is_available() else "cpu"
    backbone.to(device_for_features).eval().requires_grad_(False)
    if processor_dir is not None and Path(processor_dir).is_dir():
        prep = AutoImageProcessor.from_pretrained(processor_dir, local_files_only=True)
    else:
        prep = AutoImageProcessor.from_pretrained(model_source, **kwargs)

    @torch.inference_mode()
    def encode_batch(images):
        batch = prep(images=images, return_tensors="pt").to(device_for_features)
        tokens = backbone(**batch).last_hidden_state[:, 1 + backbone.config.num_register_tokens:]
        gh, gw = [size // backbone.config.patch_size for size in batch["pixel_values"].shape[-2:]]
        grid = tokens.reshape(len(images), gh, gw, -1)
        pooled = [q.mean(dim=(1, 2)) for band in grid.tensor_split(2, dim=1)
                  for q in band.tensor_split(2, dim=2)]
        return normalize(torch.cat(pooled, dim=1), dim=-1).float().cpu().numpy()

    return encode_batch, prep


def source_training_set(encode_batch):
    cache = globals().get("train_x", {})
    if "patch_2x2" in cache and "train" in globals() and "y" in globals():
        return np.asarray(cache["patch_2x2"]), np.asarray(y)[train]

    # I reconstruct the notebook's original split from the CSV order and the three rows
    # marked missing in its saved dataset audit. I only open the images assigned to train.
    configured = globals().get("CSV_PATH")
    sheets = ([Path(configured)] if configured else
              [p for p in ARTHUR_INPUT.rglob("dataset_sheet.csv") if "__MACOSX" not in p.parts])
    if len(sheets) != 1:
        raise FileNotFoundError("Attach the original DiffusionFER Kaggle input, or set CSV_PATH to its dataset_sheet.csv.")
    sheet = sheets[0]
    table = pd.read_csv(sheet, encoding="utf-8-sig")
    keys = table["subDirectory_filePath"].str.strip().str.replace("\\", "/", regex=False)
    excluded = {"neutral/lmbunimo_0.png", "neutral/wwweshdp_0.png", "happy/nbnwkyti_1.png"}
    available = ~keys.map(lambda k: "/".join(PurePosixPath(k).parts[-2:])).isin(excluded)
    keys = keys[available].reset_index(drop=True)
    labels = table.loc[available, "expression"].to_numpy(dtype=int)
    if len(labels) != 1289:
        raise ValueError(f"Expected the original 1,289 usable DiffusionFER rows, found {len(labels)}. Check CSV_PATH.")
    ids = np.arange(len(labels))
    pool, _ = train_test_split(ids, test_size=.15, stratify=labels, random_state=42)
    train_ids, _ = train_test_split(pool, test_size=.15/.85, stratify=labels[pool], random_state=42)

    root = Path(globals().get("IMAGE_ROOT") or sheet.parent)
    prefixes = {"cropped", "diffusionemotion_s_cropped", "difussionemotion_s_cropped"}

    def load_crop(key):
        rel = Path(key)
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError(f"Unexpected image path in the CSV: {key}")
        tail = Path(*rel.parts[1:]) if rel.parts[0].lower() in prefixes else rel
        candidates = [root / rel, root / "cropped" / tail, root / "DiffusionEmotion_S_cropped" / tail,
                      root / "DifussionEmotion_S_cropped" / tail, root / tail, root / "cropped" / rel,
                      root / "cropped" / tail.parent / tail, root / tail.parent / tail]
        path = next((p for p in candidates if p.is_file()), None)
        if path is None:
            raise FileNotFoundError(f"Original training crop missing: {key}. Check IMAGE_ROOT.")
        with Image.open(path) as im:
            return im.convert("RGB")

    features = []
    for pos in range(0, len(train_ids), 16):
        if pos % 256 == 0:
            print(f"Extracting DiffusionFER training features: {pos}/{len(train_ids)}", flush=True)
        images = [load_crop(keys.iloc[i]) for i in train_ids[pos:pos + 16]]
        features.append(encode_batch(images))
    return np.concatenate(features), labels[train_ids]


def arthur_video_predictions(clip, heads_for_video, encode_batch):
    # Both heads see the same crop and descriptor. I replicate the P02 YuNet cell's
    # one-face rule, box rounding, IoU reset and five-frame smoothing at 8 fps.
    from math import floor, ceil
    detector_file = globals().get("weights")
    if detector_file is None or not Path(detector_file).is_file():
        from huggingface_hub import hf_hub_download
        detector_file = hf_hub_download("opencv/face_detection_yunet", "face_detection_yunet_2023mar.onnx")
    detector = cv2.FaceDetectorYN.create(str(detector_file), "", (320, 320), 0.90)
    cap = cv2.VideoCapture(str(clip))
    logs = {tag: [] for tag in heads_for_video}
    history = {tag: deque(maxlen=5) for tag in heads_for_video}
    previous = None
    try:
        if not cap.isOpened() or abs(cap.get(cv2.CAP_PROP_FPS) - 8.0) > .001:
            raise ValueError(f"Expected the clean 8-fps video: {clip}")
        index = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            frame = frame[:h//2*2, :w//2*2]
            h, w = frame.shape[:2]
            detector.setInputSize((w, h))
            _, det = detector.detect(frame)
            boxes = []
            for row in ([] if det is None else det):
                x, y, bw, bh = map(float, row[:4])
                l, t = max(0, floor(x)), max(0, floor(y))
                r, b = min(w, ceil(x + bw)), min(h, ceil(y + bh))
                if l < r and t < b:
                    boxes.append((l, t, r, b))
            box = boxes[0] if len(boxes) == 1 else None
            if box is None or (previous is not None and arthur_iou(previous, box) < .3):
                for buf in history.values():
                    buf.clear()
            if box is not None:
                l, t, r, b = box
                crop = Image.fromarray(cv2.cvtColor(frame[t:b, l:r], cv2.COLOR_BGR2RGB))
                feature = encode_batch([crop])
            for tag, head in heads_for_video.items():
                raw = stable = "unknown"
                if box is not None:
                    raw = ARTHUR_LABELS[int(head.predict(feature)[0])]
                    buf = history[tag]
                    buf.append(raw)
                    if len(buf) == 5 and buf.count(raw) >= 3:
                        stable = raw
                logs[tag].append((index, round(index/8, 3), len(boxes), raw, stable))
            previous = box
            index += 1
    finally:
        cap.release()
    columns = ["frame", "video_seconds", "faces", "raw", "stable"]
    return {tag: pd.DataFrame(rows, columns=columns) for tag, rows in logs.items()}


def arthur_iou(a, b):
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return intersection / (area_a + area_b - intersection)


def arthur_trials(log, segments):
    rows = []
    for s in segments:
        if s["prompt"] == "speaking":
            continue
        part = log.loc[(log.video_seconds >= s["start_s"] + 1) & (log.video_seconds < s["end_s"])]
        if part.empty:
            raise ValueError(f"No scored frames in trial {s['trial']}; check the video and JSON.")
        votes = part.stable.value_counts()
        label = votes.index[0] if votes.iloc[0] * 2 > len(part) else "unknown"
        rows.append((s["trial"], s["prompt"], label))
    return pd.DataFrame(rows, columns=["trial", "prompt", "prediction"])


def compare_arthur_runs(old_log, new_log, segments, destination):
    # I verify that both models were scored on identical times and YuNet detections.
    pd.testing.assert_frame_equal(old_log[["frame", "video_seconds", "faces"]],
                                  new_log[["frame", "video_seconds", "faces"]], check_dtype=False)
    before = arthur_trials(old_log, segments).rename(columns={"prediction": "before"})
    after = arthur_trials(new_log, segments).rename(columns={"prediction": "after"})
    result = before.merge(after, on=["trial", "prompt"], validate="one_to_one")
    result["before_correct"] = result.before.eq(result.prompt)
    result["after_correct"] = result.after.eq(result.prompt)
    result.to_csv(destination / "trial_comparison.csv", index=False)
    summary = result.groupby("prompt").agg(trials=("trial", "size"), before=("before_correct", "sum"),
                                            after=("after_correct", "sum"))
    display(summary, result)
    print(f"Correct trials: {result.before_correct.sum()}/{len(result)} -> {result.after_correct.sum()}/{len(result)}")
    print("Saved:", destination / "trial_comparison.csv")
    return result


def train_p03_validate_p02():
    base_head, processor_dir = source_head_and_processor_dir()
    encode_batch, prep = arthur_encoder(processor_dir)
    source_x, source_y = source_training_set(encode_batch)
    if (source_x.shape != (901, 1536) or
            not np.array_equal(np.bincount(source_y, minlength=7), [287, 235, 63, 116, 51, 37, 112])):
        raise ValueError("The training features do not match the original notebook's 901-face split.")
    prompts = {s["trial"]: s["prompt"] for s in recordings["P03"]["segments"] if s["prompt"] != "speaking"}
    if not p03_faces or any(prompts.get(item["trial"]) != item["label"] for item in p03_faces):
        raise ValueError("Re-run the P03 crop cell to obtain crops and matching JSON prompt labels.")
    webcam_y = [ARTHUR_LABELS.index(item["label"]) for item in p03_faces]
    webcam_x = np.concatenate([encode_batch([r["image"].convert("RGB") for r in p03_faces[i:i+16]])
                               for i in range(0, len(p03_faces), 16)])
    print(f"Training: {len(source_y)} DiffusionFER + {len(webcam_y)} P03 frames; "
          f"{len(set(r['trial'] for r in p03_faces))} P03 trials.", flush=True)
    # The clone keeps the baseline settings and refits both the scaler and the seven-class SVM.
    candidate = clone(base_head).fit(np.concatenate([source_x, webcam_x]), np.r_[source_y, webcam_y])
    folder = Path(mkdtemp(prefix="arthur_p03_svm_", dir=ARTHUR_WORK))
    joblib.dump(candidate, folder / "patch_2x2_svm.joblib")
    joblib.dump(base_head, folder / "original_svm.joblib")
    prep.save_pretrained(folder / "image_processor")
    config = {"checkpoint": ARTHUR_REPO, "checkpoint_revision": ARTHUR_REVISION,
              "classes_in_id_order": ARTHUR_LABELS, "selected_features": "patch_2x2", "seed": 42,
              "source_train": len(source_y), "p03_train": len(webcam_y),
              "p03_by_label": dict(Counter(r["label"] for r in p03_faces)), "development_person": "P02"}
    (folder / "run_config.json").write_text(json.dumps(config, indent=2))
    print("Model saved:", folder, flush=True)

    cv_out = folder / "P02"
    cv_out.mkdir()
    new_log = arthur_video_predictions(video_8fps, {"after": candidate}, encode_batch)["after"]
    new_log.to_csv(cv_out / "predictions.csv", index=False)
    compare_arthur_runs(yunet_frames, new_log, recordings["P02"]["segments"], cv_out)
    archive_path = shutil.make_archive(str(folder), "zip", root_dir=folder)
    print("Download this model and results ZIP:", archive_path)
    return folder


def locate_final_recording(temp):
    mounted = globals().get("recordings", {}).get("P01")
    if mounted and Path(mounted["video"]).is_file():
        return Path(mounted["video"]), mounted["segments"]
    name = "arthur_meeting_P01"
    loose = [p for p in ARTHUR_INPUT.rglob(name + ".json") if "__MACOSX" not in p.parts]
    if len(loose) == 1:
        meta = json.loads(loose[0].read_text(encoding="utf-8-sig"))
        video = loose[0].parent / Path(meta["video"]).name
        if video.is_file():
            return video, meta["segments"]
    archives = [p for p in ARTHUR_INPUT.rglob(name + ".zip") if "__MACOSX" not in p.parts]
    if len(archives) != 1:
        raise FileNotFoundError("Attach one P01 .webm + .json pair or arthur_meeting_P01.zip.")
    with zipfile.ZipFile(archives[0]) as z:
        manifests = [n for n in z.namelist() if PurePosixPath(n).name == name + ".json"
                     and "__MACOSX" not in PurePosixPath(n).parts]
        if len(manifests) != 1:
            raise ValueError("Expected one arthur_meeting_P01.json inside the recording ZIP.")
        meta = json.loads(z.read(manifests[0]).decode("utf-8-sig"))
        video_member = PurePosixPath(manifests[0]).parent / PurePosixPath(meta["video"]).name
        video = Path(temp) / "recording.webm"
        with z.open(str(video_member)) as src, video.open("wb") as dst:
            shutil.copyfileobj(src, dst)
    return video, meta["segments"]


def run_final_p01(selected_run):
    # I call this only after freezing the model choice on P02. No fitting happens here.
    folder = Path(selected_run)
    encode_batch, _ = arthur_encoder(folder / "image_processor")
    destination = Path(mkdtemp(prefix="arthur_P01_final_", dir=ARTHUR_WORK))
    with TemporaryDirectory() as temp:
        raw_video, segments = locate_final_recording(temp)
        clip = Path(temp) / "P01_8fps.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw_video), "-an",
                        "-vf", "fps=8:start_time=0", "-c:v", "libx264", "-preset", "ultrafast",
                        "-pix_fmt", "yuv420p", str(clip)], check=True)
        heads_for_test = {"before": joblib.load(folder / "original_svm.joblib"),
                          "after": joblib.load(folder / "patch_2x2_svm.joblib")}
        logs = arthur_video_predictions(clip, heads_for_test, encode_batch)
    for tag, log in logs.items():
        log.to_csv(destination / f"{tag}_frames.csv", index=False)
    return compare_arthur_runs(logs["before"], logs["after"], segments, destination)


if MODE == "TRAIN_P03":
    arthur_run = train_p03_validate_p02()
elif MODE == "TEST_P01":
    if SAVED_RUN is None:
        raise ValueError("Set SAVED_RUN to the selected model folder before running the final P01 test.")
    p01_final_results = run_final_p01(SAVED_RUN)
else:
    raise ValueError("MODE must be TRAIN_P03 or TEST_P01.")

# %% [code cell 40]
p02_new = pd.read_csv(arthur_run / "P02" / "predictions.csv")
p02_pair = yunet_frames.merge(
    p02_new, on=["frame", "video_seconds", "faces"],
    suffixes=("_before", "_after"), validate="one_to_one"
)

p02_diag_rows = []
for s in recordings["P02"]["segments"]:
    label = s["prompt"]
    if label == "speaking":
        continue

    one = p02_pair.loc[
        p02_pair.video_seconds.ge(s["start_s"] + 1)
        & p02_pair.video_seconds.lt(s["end_s"])
        & p02_pair.faces.eq(1)
    ]
    p02_diag_rows.append({
        "trial": s["trial"], "prompt": label, "valid_frames": len(one),
        "old_frame_correct": one.raw_before.eq(label).sum(),
        "new_frame_correct": one.raw_after.eq(label).sum(),
        "new_stable_correct": one.stable_after.eq(label).sum(),
        "old_said_neutral": one.raw_before.eq("neutral").sum(),
        "new_said_neutral": one.raw_after.eq("neutral").sum(),
    })

p02_diag = pd.DataFrame(p02_diag_rows)
display(p02_diag.drop(columns="trial").groupby("prompt").sum())
display(p02_diag.loc[p02_diag.trial.eq(5)])

