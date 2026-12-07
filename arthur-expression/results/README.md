# Experiment outputs

I used the Phase 4 scripts to compare classifiers on synthetic images and on webcam trials. This directory documents the tables produced by those scripts. The [module README](../README.md) reports validation on 30 trials from P01 and P03 and [test results on 60 prompted trials](../README.md#webcam-test-results) from P04, P16, P40 and P41.

| Generated file | Contents |
|---|---|
| `00_summary.md` | Correct predictions by configuration and the effect of the uncertainty threshold. |
| `01_summary_all_configs.csv` | Results for each configuration and evaluation participant. |
| `02_precision_recall_f1_all_models.csv` | Precision, recall and F1 for each class, calculated at frame and trial level. |
| `03_unclear_threshold_sweep.csv` | Number of trials given a label and accuracy among those trials at each threshold. |
| `04_heldout_diffusionemotion_test.csv` | DINOv3 and HSEmotion results on the held-out synthetic images. |
| `05_dino_vs_hsemotion_same_trials.csv`, `05b_dino_vs_hsemotion_prf.csv` | DINOv3 and HSEmotion results on the same validated five-class webcam task. |
| `06_live_window_tau_sweep.csv` | Coverage and accuracy among labelled windows for each window length and threshold. |
| `per_trial_*.csv` | The prompt, predicted class, score margin and validity flag for each trial. |

For the new-recordings test, Phase 5 writes `summary_new_persons.csv` with one row per participant. The `person` column records the participant code. The `mode` column distinguishes prompted trials from video timelines. For prompted trials the script also writes `per_trial_new_persons.csv`. I used `correct_vs_prompt` to count five-class matches across all trials, `decided` to count trials that received a label, and `correct_if_decided` to count matches among those labelled trials.

I used numbered rating sheets to compare the visible expression with the prompt. The corresponding `rating_key*.csv` files link each item to a participant code, trial, prompt and rater response. Face images and the sheets displaying them stay in the private evaluation workspace.

## Reading the group comparison

Our group spreadsheet includes seven recordings with 15 prompted trials each. This gives 105 trials in the full comparison. The separate webcam test in the module guide uses four of those recordings and has 60 trials. Here are the results for my YuNet-aligned HSEmotion tracker with five expression labels.

| Spreadsheet measure | Minimum gap 0 | Minimum gap 1.0 |
|---|---:|---:|
| Coverage (trials with an expression label / all trials) | 105/105 (100%) | 76/105 (72.38%) |
| Correct / all trials, counting `unclear` as a miss | 82/105 (78.10%) | 71/105 (67.62%) |
| Correct / trials with an expression label | 82/105 (78.10%) | 71/76 (93.42%) |

For example, a cell showing `10/11` means that the tracker gave a label on 11 of that recording's 15 trials, and 10 of the 11 labels matched the prompt. I added the counts across recordings before calculating the percentages.
