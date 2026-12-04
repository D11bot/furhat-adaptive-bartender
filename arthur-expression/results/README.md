# results/ — de-identified tables only

What goes here (all tabular, participants appear only as pseudonyms P01 / P03 / P66; P02 was
excluded by the label-validity rule before any model comparison):

    00_summary.md                              totals + τ sweep, written by kaggle/41_…D3 and 43_…D4
    01_summary_all_configs.csv                 every configuration, per held-out person
    02_precision_recall_f1_all_models.csv      per-class P/R/F1, trial and frame level
    03_unclear_threshold_sweep.csv             τ → coverage / accuracy among decided
    04_heldout_diffusionemotion_test.csv       synthetic test split (194 images), DINO heads vs HSEmotion
    05_dino_vs_hse_same_trials*.csv            same 43 trials, 5 classes, leave-one-person-out
    06_live_window_tau*.csv                    sliding-window simulation (1.5 / 2 / 3 s)
    per_trial_*.csv                            one row per trial: person, trial, prompt, decision, margin, valid
    labels/rating_key*.csv                     blind rating keys: item, person, trial, prompt, manual1

What must NOT go here, even though the Kaggle bundle contains it:

    *_happy_vs_neutral_vs_angry.png            contact sheet = a participant's face
    any crop, frame, video, .npy feature cache

`.gitignore` blocks all of those by extension; `python tools/check_privacy.py` from the repo
root reports anything that slipped through.
