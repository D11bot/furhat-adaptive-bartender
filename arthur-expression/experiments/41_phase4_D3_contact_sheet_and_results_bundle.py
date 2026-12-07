# =====================================================================================
# I used this earlier version to review a private contact sheet alongside the D2 results tables.
# =====================================================================================
import shutil
import zipfile
from datetime import datetime
import matplotlib.pyplot as plt

_need = ["res", "tables", "frame_preds", "prf_report", "crops", "valid_trials", "PHASE_DIR", "LOPO_PERSONS",
         "M_ZS", "M_ZS5", "M_ZS14", "M_ZS514", "M_CAL", "M_CAL5", "M_SYN", "M_MIX", "M_REAL", "BEST_FOR_TAU"]
_missing = [n for n in _need if n not in globals()]
if _missing:
    raise RuntimeError(f"Run D2 first in this session. Missing: {_missing}")

OUT = PHASE_DIR / "results_bundle"
if OUT.exists():
    shutil.rmtree(OUT)
OUT.mkdir(parents=True)

# I compare examples from happy, neutral and angry trials in a private contact sheet.
def frames_of(person, prompt, per_trial=3):
    df_c, imgs = crops[person]
    face = df_c.loc[df_c.face].reset_index(drop=True)
    out = []
    for t, part in face[face.prompt == prompt].groupby("trial", sort=True):
        pos = part.index.to_numpy()
        for fi in pos[np.round(np.linspace(0.2, 0.8, per_trial) * (len(pos) - 1)).astype(int)]:
            out.append((int(t), imgs[fi]))
    return out


SHEET_PERSON = "P66"
rows_img = [(f"{SHEET_PERSON} happy", frames_of(SHEET_PERSON, "happy")),
            (f"{SHEET_PERSON} neutral", frames_of(SHEET_PERSON, "neutral")),
            (f"{SHEET_PERSON} angry", frames_of(SHEET_PERSON, "angry"))]
ncol = max(len(r[1]) for r in rows_img)
fig, axes = plt.subplots(len(rows_img), ncol, figsize=(2.0 * ncol, 2.3 * len(rows_img)))
for r, (title, items) in enumerate(rows_img):
    for c in range(ncol):
        ax = axes[r, c]
        if c < len(items):
            t, im = items[c]
            ax.imshow(im); ax.set_title(f"trial {t}", fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])
    axes[r, 0].set_ylabel(title, fontsize=10)
plt.tight_layout()
fig.savefig(OUT / f"{SHEET_PERSON}_happy_vs_neutral_vs_angry.png", dpi=110)
plt.show()

# ---------- (2) I bundle the results. ----------
res.to_csv(OUT / "01_summary_all_configs.csv", index=False)
variants = {"zero_shot": M_ZS, "zero_shot_5cls": M_ZS5, "zero_shot_same14": M_ZS14, "zero_shot_5cls_same14": M_ZS514,
            "neutral_cal": M_CAL, "neutral_cal_5cls": M_CAL5, "recal_synthetic": M_SYN,
            "recal_synthetic_plus_others": M_MIX, "recal_others_only": M_REAL}
prf_all = []
for short, label in variants.items():
    t = prf_report(label); t.insert(0, "model", label); prf_all.append(t.reset_index())
    per_trial = pd.concat([tables[(label, p)] for p in ("P02", "P03", "P01", "P66") if (label, p) in tables], ignore_index=True)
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

I used YuNet to detect faces, aligned the crops by the eyes and scored them with the frozen HSEmotion EfficientNet-B0 trained on AffectNet.
I averaged the logits from frames with one face after the first {SKIP_S:.0f} s of each trial. In the five-class setting, I chose the highest score among the five bartender expressions.
I used trials whose manual rating matched the prompt under the {VALID_RULE} rule.

## Valid trials across the recordings in this run

| Model | Correct / total | Accuracy |
|---|---|---|
{chr(10).join(totals)}

## Unclear decisions with {BEST_FOR_TAU}

The margin is the difference between the two highest trial-averaged logits.
{tau_df.to_string(index=False)}

The bundle includes per-trial predictions, per-class scores, the threshold sweep and the private contact sheet.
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
