# =====================================================================================
# I use this cell to see how the "unclear" threshold changes the phase 5 results.
# I read the per-trial table from 50_phase5_new_recordings.py, so nothing runs on the videos again.
# The table keeps each trial's top class and its score margin. A trial gets a label when the margin
# is at least tau, and the label is correct when the top class matches the prompt.
# Changing tau never changes the top class. It only decides whether Arthur gives the label or says "unclear".
# I run this in the same Kaggle session after 50_phase5, or I set CSV_PATH to a downloaded copy of the table.
# =====================================================================================
from pathlib import Path
import numpy as np
import pandas as pd

CSV_PATH = Path("/kaggle/working/arthur_phase5/per_trial_new_persons.csv")
TAUS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5)

d = pd.read_csv(CSV_PATH)
d["hit"] = d.raw == d.prompt                       # I count a hit when the top class matches the prompt, whatever tau is.
persons = list(d.person.unique())
print(f"{len(d)} trials from {persons}; top class vs prompt (no gate): {d.hit.sum()}/{len(d)} = {d.hit.mean():.3f}\n")

rows = []
for tau in TAUS:
    dec = d[d.margin >= tau]
    row = {"tau": tau, "decided": f"{len(dec)}/{len(d)}", "coverage": round(len(dec) / len(d), 3),
           "acc_among_decided": round(dec.hit.mean(), 3) if len(dec) else np.nan,
           "wrong_decided": int((~dec.hit).sum()), "unclear_but_right": int(d[(d.margin < tau) & d.hit].shape[0])}
    for p in persons:
        dp, decp = d[d.person == p], dec[dec.person == p]
        row[p] = f"{int(decp.hit.sum())}/{len(decp)} of {len(dp)}"
    rows.append(row)
sweep = pd.DataFrame(rows)
print("Per tau: coverage, accuracy among decided, how many decided trials are wrong, how many right trials were held back as unclear.")
print("Per person: correct/decided of all trials.\n")
print(sweep.to_string(index=False))
sweep.to_csv(CSV_PATH.with_name("tau_sweep.csv"), index=False)

print("\nTrials the gate holds back at tau = 1.0, with what the top class would have been:")
held = d[d.margin < 1.0].sort_values(["person", "trial"])
print(held[["person", "trial", "prompt", "raw", "margin"]].assign(would_be=lambda x: np.where(x.raw == x.prompt, "right", "WRONG")).to_string(index=False))
print(f"\nSaved {CSV_PATH.with_name('tau_sweep.csv')}")
