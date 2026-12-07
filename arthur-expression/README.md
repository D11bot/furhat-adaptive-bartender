# Facial expression recognition for Arthur

I built the facial expression module for Arthur, our virtual Furhat bartender. I wanted to know how well a classifier trained on still images could recognise a prompted expression on a webcam. I compared a linear classifier trained on frozen DINOv3 features with a pretrained HSEmotion classifier. I then used HSEmotion in the live tracker.

## What I tested

I trained the first classifier on 901 synthetic faces from DiffusionFER. I kept the DINOv3 ViT-S/16 backbone frozen and pooled its patch features over four regions of each face. I also tried training with FER2013 images and adding labelled webcam frames from another participant. These runs changed which expressions the model confused, with little overall gain. The HSEmotion model used an EfficientNet-B0 trained on AffectNet. I evaluated its pretrained weights directly.

I used recordings from P01 and P03 for webcam validation. Each participant completed 15 prompted trials. A rater looked at stills with the prompt hidden and recorded the expression they saw. I included a trial when the rater gave one clear label that matched the prompt. All 30 validation trials met that rule.

Each prompt lasted about four seconds. I skipped the first second, aligned the face using YuNet's eye landmarks, and averaged the classifier scores over the remaining frames with one detected face. For experiments that trained on webcam frames, I held out one participant at a time.

## Webcam validation results

The five expressions used in the bartender dialogue are neutral, happy, sad, surprise and angry. For this comparison, each classifier returned its highest-scoring label on every trial.

| Classifier | Predictions matching the prompt | Trial accuracy |
|---|---:|---:|
| DINOv3 features and a linear head trained on DiffusionFER | 15/30 | 50.0% |
| HSEmotion with pretrained AffectNet weights | 29/30 | 96.7% |

HSEmotion reached a trial-level macro-F1 of 0.97. Its one mismatch was an angry prompt classified as sad. I chose HSEmotion for the live tracker and used these validation recordings to decide when Arthur should return `unclear`.

I also inspected how the four face regions contributed to the DINOv3 scores. For one participant, the scores changed little when the prompted expression changed. I checked the effect of cropping and, with HSEmotion, tried a neutral-trial adjustment and a second classifier fitted to the output scores. The original pretrained model had the best overall result in this comparison.

## When Arthur returns `unclear`

I measured the gap between the two highest mean class scores. Raising the minimum gap meant that Arthur gave an expression label on fewer trials. The table shows both how often it gave a label and how often that label was correct.

| Minimum gap | Trials with a label | Correct among labelled trials |
|---:|---:|---:|
| 0 | 30/30 | 29/30 (96.7%) |
| 0.5 | 28/30 | 27/28 (96.4%) |
| 0.75 | 27/30 | 27/27 (100%) |
| 1.0 | 26/30 | 26/26 (100%) |

For the live tracker I replayed the recordings with windows of 1.5, 2 and 3 seconds, moving each window forward by 0.5 seconds. At a minimum gap of 1.0, the tracker labelled about 87% of the evaluated windows, with 100% accuracy among the windows it labelled. I used this validation set to choose the live settings.

## Webcam test results

After choosing the settings on P01 and P03, I tested HSEmotion on recordings from P04, P16, P40 and P41. Each participant completed 15 prompted trials, three for each of the five expressions. I skipped the first second of each trial and averaged the scores from frames with one detected face. I compared each prediction with the trial prompt.

| Minimum score gap | Coverage (labelled / all) | Correct / all trials | Correct / labelled trials |
|---|---:|---:|---:|
| 0 | 60/60 (100%) | 49/60 (81.67%) | 49/60 (81.67%) |
| 1.0 | 42/60 (70.00%) | 41/60 (68.33%) | 41/42 (97.62%) |

At a minimum gap of 1.0, the tracker returned `unclear` on 18 trials. It labelled all 12 happy trials and all 12 surprise trials correctly. Of the 12 angry prompts, eight returned `unclear`, three returned `angry` and one returned `sad`. That last trial was the only mismatch among the 42 trials that received a label. The [results guide](results/README.md#reading-the-group-comparison) shows how the same measures were calculated for our full group comparison.

### What I learned from our recordings

Thank you to my teammates for volunteering to record these clips for Arthur. Watching them helped me notice how much I rely on small details to read an expression. Lighting can make a change around the eyes harder to see, hair can hide a slight lift of an eyebrow, and facial hair can make a small movement at the corner of the mouth less visible.

Sometimes I could see an expression change and still find it hard to choose a label. It made me wonder what a model can learn from a single label when the movement itself is hard for a person to interpret. That's one reason I like giving Arthur the option to return `unclear` and ask the guest how they feel.

## Running the live tracker

Run these commands from the `arthur-expression` directory. The download script places the YuNet and HSEmotion ONNX files in `live/models/` and prints the webcam command for those paths.

```shell
python -m pip install -r live/requirements.txt
python live/get_models.py
python live/arthur_live.py --yunet live/models/face_detection_yunet_2023mar.onnx --hse live/models/enet_b0_8_best_afew.onnx --camera 0 --log demo.csv
```

The tracker samples up to eight frames per second. It uses YuNet's eye landmarks to level a square face crop with a 10% margin, then averages HSEmotion's scores over a rolling two-second window. It returns a label when the window contains at least four usable frames and the gap is at least 1.0. An uncertain window returns `unclear`. When the window has no usable face left, the tracker returns `no_face`.

The dialogue example can also run with scripted turns and simulated face states.

```shell
python live/example_dialogue_integration.py --simulate
```

For a dialogue integration, `EmotionTracker.update(frame)` returns an `EmotionState`. `SessionTrajectory` records the session, and `fuse()` combines the facial estimate with a text-based estimate. The example shows how Arthur handles a clear label, asks a follow-up question, and returns to the ordering conversation. Adding `--no-adaptive` runs the baseline dialogue.

## Repeating the experiments

I ran the scripts as Kaggle notebook cells. The numbered blocks in the setup file share a kernel with the later comparisons. The new-recordings experiment can start in a fresh kernel.

| Experiment files | What I used them for |
|---|---|
| `10_E0-E5_…` | Split the synthetic dataset, align face crops, extract DINOv3 features and score webcam trials. |
| `20_E6_…`, `21_E8_…`, `22_E6b_…` | Fit heads with additional webcam or FER2013 data and inspect which face regions contributed to prediction errors. |
| `30_phase3_A_process_P01_rating_sheets.py`, `31_phase3_B_…` | Make blind rating sheets, match ratings to prompts and evaluate development settings. |
| `40_phase4_D2_…`, `41_phase4_D3_results_bundle.py` | Compare HSEmotion configurations, test uncertainty thresholds and export result tables. |
| `42_phase4_D4fix_…`, `43_phase4_D4_…` | Reload the DINOv3 backbone when needed, compare the models on the same trials and replay the live windows. |
| `50_phase5_new_recordings.py` | Apply the live settings to additional recordings. With segment annotations, the script scores trials against their prompts and prepares rating sheets. With video alone, it produces a timeline of predictions. |

The synthetic experiments use the `DiffusionEmotion_S` images and their `dataset_sheet.csv`. The FER2013 comparison uses the Kaggle dataset `msambare/fer2013`. Webcam runs use a video paired with `arthur_meeting_<PID>.json`, which records the prompt, trial and segment times. The validation step reads completed `rating_key*.csv` files. For DINOv3, set `HF_TOKEN` in Kaggle Secrets for an account with access to the weights. The experiment dependencies are listed in `requirements.txt`, and the video conversion uses FFmpeg.

I kept the volunteer recordings and face crops in the private evaluation workspace. The public repository contains the code and this summary. The [results guide](results/README.md) lists the tables the scripts generate. The [archive](archive/README.md) describes the earlier detector and classifier experiments.

## User study

I prepared an analysis script for the planned comparison of adaptive and baseline conversations. Running `python study/study_analysis.py --template sessions.csv` creates a template with two example rows. With completed session data, `python study/study_analysis.py sessions.csv` summarises the pre- and post-session SAM ratings, four questionnaire items, drink recommendation responses and session logs. It reports group means, target checks and two-sided Mann–Whitney U tests for eligible measures. It writes the group comparisons to `study_results.csv` and `study_summary.md`.
