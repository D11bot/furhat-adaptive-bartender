# Arthur — facial expression recognition module

Expression-recognition component of **Arthur, the bartender who cares**, a Furhat social-robot
project for the course *Intelligent Interactive Systems* (Uppsala University, autumn 2026).
The robot reads the customer's facial expression from a webcam and the dialogue side adapts
to it. This repository holds the code of the expression module only: the Kaggle experiments
that chose the classifier, the live module the robot runs, and the analysis script for the
user study.

**What is and is not in this repository.** The webcam recordings are of volunteers who
consented to a private evaluation only; they stay in a private Kaggle dataset. This repository
contains no video, image, face crop, extracted frame, feature cache or notebook output, and
nothing that names a participant. It does contain the de-identified tables the report is built
from (`results/`): trial-level predictions, blind rating keys and aggregate metrics, with
participants as pseudonyms P01 / P03. `.gitignore` enforces the rule by extension and
`python tools/check_privacy.py` checks a working copy before a push. If you clone this, you
need your own recordings in the format described below.

## What the module does

```
webcam frame ──► YuNet face detector ──► eye-aligned square crop (margin 0.10)
            ──► frame classifier (HSEmotion enet_b0_8_best_afew, frozen, ONNX)
            ──► keep 5 of its 8 classes: neutral, happy, sad, surprise, angry
            ──► mean logits over a sliding 2 s window at 8 fps, argmax
            ──► if top1 − top2 < τ  →  "unclear"  (the robot asks instead of guessing)
```

The deployable part is `live/arthur_live.py` (dependencies: numpy, opencv-python,
onnxruntime). It exposes `EmotionTracker.update(frame) -> EmotionState`, a
`SessionTrajectory` that logs the expression over a session, and `fuse()` for combining the
face signal with the LLM's text-affect estimate.

## How we got here (the experiments in `experiments/`)

Three rounds, all with the same detector, crop and averaging. Only the classifier and its
training data changed.

| round | frame classifier | trained on | synthetic val/test (7 cls) | real volunteers, 30 trials (7 cls) |
|---|---|---|---|---|
| 1 | frozen DINOv3 ViT-S/16 features + linear head | DiffusionFER (synthetic, 901 imgs) | 0.75 val · 0.73–0.76 test | **12/30** (per person 9/15, 3/15) |
| 2 | same | FER2013 (real, 48×48) ± DiffusionFER | — | errors move, no net gain |
| 3 | HSEmotion EfficientNet-B0, zero-shot | AffectNet (real, ~300k) | 0.73 test | **25/30** |

Round 1 failed on people it had never seen: for one volunteer most expressions came out as
angry or fear; splitting the score by face region showed it barely moved with the expression and
was mostly a per-person constant. Adding real frames of other people (leave-one-person-out,
weighted) or FER2013 did not fix it. The off-the-shelf network trained on real faces did.

Note that on the held-out synthetic test split all three are tied (0.73–0.76): a validation
or test split of the training distribution cannot tell you which one works on real people.

### Final numbers (HSEmotion zero-shot, 5 classes, 30 human-validated trials of 2 unseen people)

| | P03 | P01 | total | macro-F1 (trial, 5 classes) |
|---|---|---|---|---|
| 7 classes | 13/15 | 12/15 | 25/30 = 0.833 | — |
| 5 classes (deployed) | 15/15 | 14/15 | 29/30 = 0.967 | 0.97 |
| DINOv3 head, synthetic only, 5 classes | 9/15 | 6/15 | 15/30 = 0.500 | — |

Per-class (5 classes, trial level): precision neutral 1.00 · happy 1.00 · sad 0.86 · surprise
1.00 · angry 1.00; recall neutral 1.00 · happy 1.00 · sad 1.00 · surprise 1.00 · angry 0.83.
The one remaining error is an angry trial read as sad.

"Unclear" threshold τ on the margin (mean top1 − top2 logit), trial level:

| τ | decided | accuracy among decided |
|---|---|---|
| 0 | 30/30 | 0.967 |
| 0.5 | 28/30 | 0.964 |
| 0.75 | 27/30 | 1.000 |
| 1.0 | 26/30 | 1.000 |

Simulated on a live sliding window (1.5 / 2 / 3 s, stride 0.5 s) the picture is the same:
τ = 1.0 gives 1.00 accuracy at ≈0.87 coverage for every window length. The live module defaults
to **2 s, τ = 1.0**.

Things that were tried and not adopted: per-person neutral calibration in logit space (no
gain over zero-shot), a small recalibration head on top of the HSEmotion logits (worse in every
leave-one-person-out variant), re-cropping stored faces.

## Evaluation protocol

* Participants gave prompted expressions to a webcam (~4 s each, 15 per person). Trials are scored by the mean logit over the trial's frames; the first second
  is skipped.
* **Labels are human-validated**: a rater watched the stills without seeing the prompt and
  wrote what expression they saw. A trial is valid only if the rater's single answer equals
  the prompt (`a/b` and `x?` answers count as invalid). P02 had 4/15 valid trials and was
  excluded by this rule before any model was compared; P03 15/15, P01 15/15.
* Roles: P03 training/sanity, P01 development, then leave-one-person-out over both for the
  reported totals. The synthetic test split (194 images) was opened once, in `43_…D4`.
* Every number above is for people the model had never seen.

## Running the experiments on Kaggle

Each file in `experiments/` is one Kaggle notebook cell; paste and run them in numeric order in one
session (they share objects in memory and cache features under `/kaggle/working`).

Inputs to attach: the DiffusionFER `DiffusionEmotion_S` images with their `dataset_sheet.csv`;
the private recordings, one `arthur_meeting_<PID>.json` (segments with `prompt`, `trial`,
start/end) plus the video per person; `rating_key*.csv` files with a filled `manual1` column;
for `21_E8` the public `msambare/fer2013` dataset. Secrets: `HF_TOKEN` (DINOv3 weights are
gated on Hugging Face). Install once: `!pip -q install hsemotion-onnx onnxruntime`.

| file | what it does |
|---|---|
| `10_E0-E5_…` | setup with `globals()` guards (split, DINOv3, YuNet, recordings), crop function, DINOv3 patch-2×2 features, heads, 8 fps clips, trial scoring |
| `20_E6_…` | leave-one-person-out with real frames added to training (trial-weighted) |
| `21_E8_…` | FER2013 instead of / mixed with DiffusionFER |
| `22_E6b_…` | why "angry": rank of the true class, per-quadrant logit contributions, contact sheet |
| `30_phase3_A` | process P01, write the blind rating sheets and `rating_key_P01.csv` |
| `31_phase3_B` | apply the validity rule, develop on P01 |
| `40_phase4_D2` | HSEmotion zero-shot, 5-class restriction, neutral calibration, recalibration heads, P/R/F1, τ sweep |
| `41_phase4_D3` | `results_bundle/` + `arthur_phase4_results.zip` |
| `42_phase4_D4fix` | restores the DINOv3 model object if an older cell overwrote the name `model` |
| `43_phase4_D4` | held-out synthetic test split; DINO vs HSEmotion on the same 30 trials; live-window τ simulation |
| `50_phase5` | the deployed model on new recordings (per trial if a JSON is present, else a live timeline) + rating sheets |

`archive/` keeps the earlier notebook cells (Haar detector, first P02/P03 clips, OpenCV-Zoo
Progressive Teacher, the first rating sheets) for the record; they are superseded.

## Live module

```python
from arthur_live import EmotionTracker, SessionTrajectory, fuse

tracker = EmotionTracker("face_detection_yunet_2023mar.onnx", "enet_b0_8_best_afew.onnx",
                         tau=1.0, window_s=2.0)
traj = SessionTrajectory("session_01.csv")
state = tracker.update(frame_bgr)          # state.label in {neutral, happy, sad, surprise, angry, unclear, no_face}
traj.push(state)
decision = fuse(state, text_emotion=llm_guess, text_valence=llm_valence)   # .label, .source, .ask
```

`python live/arthur_live.py --yunet … --hse … --camera 0` runs it on a webcam.
`live/example_dialogue_integration.py` is a small end-to-end example for the dialogue side: a toy state
machine that handles the three face states, the adaptive on/off switch, the off-script rule (LLM
answers briefly, steer back, force the transition after two turns) and the event log. `python
live/example_dialogue_integration.py --simulate` runs it without a camera or model files and writes a
session CSV that `arthur_live.analyze_session()` and `study/study_analysis.py` can read. Model files:
YuNet `face_detection_yunet_2023mar.onnx` (OpenCV Zoo) and HSEmotion `enet_b0_8_best_afew.onnx`
(HSEmotion releases); they are not committed.

## User study (extension C)

`study/study_analysis.py --template sessions.csv` writes the sheet to fill in during the
between-subject study (adaptive vs baseline; SAM before/after, four 7-point items,
recommendation acceptance). Run it again on the filled sheet to get per-condition means,
Mann-Whitney U and the target checks (`study_results.csv`, `study_summary.md`).

## Known limitations

* The labels come from a single rater.
* Two unseen people is a small evaluation; the user study in January is the real test.
