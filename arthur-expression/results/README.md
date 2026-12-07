# Experiment outputs

The experiment scripts write their tables to `/kaggle/working/` during a run. I don't commit them to this repository, and the [module README](../README.md) reports the results. This page explains what each file contains so the tables are easier to read.

## Phase 4: validation (files 40 to 43)

| Generated file | Contents |
|---|---|
| `00_summary.md` | Correct predictions by configuration and the effect of the uncertainty threshold. |
| `01_summary_all_configs.csv` | Results for each configuration and evaluation participant. |
| `02_precision_recall_f1_all_models.csv` | Precision, recall and F1 for each class, calculated at frame and trial level. |
| `03_unclear_threshold_sweep.csv` | Number of trials given a label and accuracy among those trials at each threshold. |
| `04_heldout_diffusionemotion_test.csv` | DINOv3 and HSEmotion results on the held-out synthetic images. |
| `05_dino_vs_hsemotion_same_trials.csv`, `05b_dino_vs_hsemotion_prf.csv` | DINOv3 and HSEmotion results on the same validated five-class webcam task. |
| `06_live_window_tau_sweep.csv` | Coverage and accuracy among labelled windows for each window length and threshold. |
| `06b_live_window_decisions.csv` | One row per replayed live window, with its top class, margin and whether it matched the prompt. |
| `per_trial_*.csv` | The prompt, predicted class, score margin and validity flag for each trial. |

## Phase 5: new recordings (files 50 and 51)

| Generated file | Contents |
|---|---|
| `summary_new_persons.csv` | One row per participant. The `mode` column separates prompted trials from video timelines. |
| `per_trial_new_persons.csv` | One row per prompted trial. `raw` is the top class and `margin` is the gap to the second class. `correct_vs_prompt` marks a top class that matches the prompt, `decided` marks a trial with a label at the minimum gap of 1.0, and `correct_if_decided` marks a labelled trial that matches the prompt. |
| `tau_sweep.csv` | Coverage and accuracy among labelled trials for each minimum gap, overall and for each participant. |
| `rating_key*.csv` | Links each numbered rating-sheet item to a participant code, trial and prompt, with a column for my rating. |

The phase 3 rating sheets and any optional phase 5 sheets show face images, so they stay in the private evaluation workspace with the recordings and face crops.
