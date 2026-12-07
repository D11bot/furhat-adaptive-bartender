# =====================================================================================
# Arthur, phase 4 (part D3). I bundle every D2 result into one
# folder plus a zip, and I print where to download it. I run this in the same session right after D2 (I use its objects).
# =====================================================================================
import shutil
import zipfile
from datetime import datetime

_need = ["res", "tables", "frame_preds", "prf_report", "crops", "valid_trials", "PHASE_DIR", "LOPO_PERSONS", "PERSONS_ALL",
         "M_ZS", "M_ZS5", "M_ZS14", "M_ZS514", "M_CAL", "M_CAL5", "M_SYN", "M_MIX", "M_REAL", "BEST_FOR_TAU"]
_missing = [n for n in _need if n not in globals()]
if _missing:
    raise RuntimeError(f"Run D2 first in this session. Missing: {_missing}")

OUT = PHASE_DIR / "results_bundle"
if OUT.exists():
    shutil.rmtree(OUT)
OUT.mkdir(parents=True)

# ---------- I bundle the results. ----------
res.to_csv(OUT / "01_summary_all_configs.csv", index=False)
variants = {"zero_shot": M_ZS, "zero_shot_5cls": M_ZS5, "zero_shot_same14": M_ZS14, "zero_shot_5cls_same14": M_ZS514,
            "neutral_cal": M_CAL, "neutral_cal_5cls": M_CAL5, "recal_synthetic": M_SYN,
            "recal_synthetic_plus_others": M_MIX, "recal_others_only": M_REAL}
prf_all = []
for short, label in variants.items():
    t = prf_report(label); t.insert(0, "model", label); prf_all.append(t.reset_index())
    per_trial = pd.concat([tables[(label, p)] for p in PERSONS_ALL if (label, p) in tables], ignore_index=True)
    per_trial.to_csv(OUT / f"per_trial_{short}.csv", index=False)
pd.concat(prf_all, ignore_index=True).to_csv(OUT / "02_precision_recall_f1_all_models.csv", index=False)

# I write the tau sweep table for the deployment candidate.
zs = pd.concat([tables[(BEST_FOR_TAU, p)] for p in LOPO_PERSONS], ignore_index=True); zs = zs[zs.valid]
tau_rows = []
for tau in (0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5):
    d = zs[zs.margin >= tau]
    tau_rows.append({"tau": tau, "decided": len(d), "of": len(zs), "coverage": round(len(d) / len(zs), 3),
                     "accuracy_among_decided": round(float(d.correct.mean()), 3) if len(d) else np.nan})
tau_df = pd.DataFrame(tau_rows); tau_df.to_csv(OUT / "03_unclear_threshold_sweep.csv", index=False)

totals = []
for model_name in res.model.unique():
    sub = res[(res.model == model_name) & res["held-out"].isin(LOPO_PERSONS)]
    ok = sum(int(s.split("/")[0]) for s in sub.valid); n = sum(int(s.split("/")[1]) for s in sub.valid)
    totals.append(f"| {model_name} | {ok}/{n} | {ok / max(n, 1):.3f} |")
summary = f"""# Arthur - Phase 4 results ({datetime.now():%Y-%m-%d %H:%M})

Frame model: HSEmotion enet_b0_8_best_afew (EfficientNet-B0, AffectNet), frozen, ONNX. Crops: YuNet + eye-aligned.
Decision: mean logits over the trial's one-face frames (first {SKIP_S:.0f} s skipped), argmax; "5 classes" masks fear/disgust.
Validity: {VALID_RULE} single-rater rule; P03 all valid, P02 excluded (4 strict-valid trials kept as spot check).

## Totals over held-out people {LOPO_PERSONS} (valid trials)
| model | correct | acc |
|---|---|---|
{chr(10).join(totals)}

## Deployment candidate: {BEST_FOR_TAU}
'unclear' threshold sweep (margin = mean top1 - top2 logit):
{tau_df.to_string(index=False)}

Files: 01_summary_all_configs.csv, 02_precision_recall_f1_all_models.csv, 03_unclear_threshold_sweep.csv,
per_trial_<variant>.csv, {SHEET_PERSON}_happy_vs_neutral_vs_angry.png
"""
(OUT / "00_summary.md").write_text(summary, encoding="utf-8")
zip_path = PHASE_DIR / "arthur_phase4_results.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(OUT.iterdir()):
        z.write(p, p.name)
print(summary)
print("=" * 78)
print(f"DOWNLOAD -> Kaggle right panel: Output -> {zip_path.relative_to('/kaggle/working')}   (full path: {zip_path})")
print(f"           individual files in: {OUT}")
print("=" * 78)
