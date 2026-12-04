"""
study_analysis.py: I analyse Arthur's user study (extension C), adaptive versus non-adaptive, between-subject.

Input 1: sessions.csv, one row per participant. I fill it during the study; --template writes an empty one:
    participant, condition, sam_pre, sam_post, q_attentive, q_appropriate, q_likeable, q_return, rec_accepted, rec_fit, log_path
      condition      adaptive | baseline
      sam_pre/post   1-9 (Self-Assessment Manikin valence; 9 = most positive), asked before / after the session
      q_*            1-7 Likert ("Arthur noticed how I felt", "Arthur's reactions fitted my mood", "I liked Arthur",
                     "I would come back")
      rec_accepted   1 if the first drink recommendation was accepted, else 0
      rec_fit        1-7 "the recommendation fitted my mood"
      log_path       the session CSV written by arthur_live.SessionTrajectory (optional)
Input 2: the per-session logs (optional). From them I get script completion, off-script redirection, the last-30 s mood and the latency.

Output: per-condition means, differences, Mann-Whitney U p-values (if scipy is installed), target checks,
        study_results.csv + study_summary.md.

    python study_analysis.py --template sessions.csv        # I write an empty template
    python study_analysis.py sessions.csv                   # I analyse a filled sheet
"""
import argparse
import csv
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "live"))   # I add the sibling folder live/ to the path, so `from arthur_live import ...` works in the repo layout.

import numpy as np
import pandas as pd

TARGETS = {  # These targets come from our revised project plan (Metrics 2-4).
    "sam_delta": ("adaptive mean >= 1.0 and >= baseline + 0.5", lambda a, b: a >= 1.0 and a - b >= 0.5),
    "q_mean": ("adaptive mean >= 5/7 and >= baseline + 0.5", lambda a, b: a >= 5.0 and a - b >= 0.5),
    "rec_accepted": ("adaptive >= 0.60 and >= baseline + 0.15", lambda a, b: a >= 0.60 and a - b >= 0.15),
    "rec_fit": ("adaptive mean >= 5/7", lambda a, b: a >= 5.0),
    "last_positive": (">= 0.70 of sessions end happy/neutral (adaptive)", lambda a, b: a >= 0.70),
    "script_complete": (">= 0.80 of sessions complete the script", lambda a, b: a >= 0.80),
    "redirect_success": (">= 0.80 of off-script excursions redirected", lambda a, b: a >= 0.80),
}
COLS = ["participant", "condition", "sam_pre", "sam_post", "q_attentive", "q_appropriate", "q_likeable", "q_return",
        "rec_accepted", "rec_fit", "log_path"]


def write_template(path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(COLS)
        w.writerow(["P001", "adaptive", 5, 7, 6, 6, 6, 5, 1, 6, "logs/P001.csv"])
        w.writerow(["P002", "baseline", 5, 5, 4, 4, 5, 4, 0, 4, "logs/P002.csv"])
    print("template written:", path, "(two example rows - replace them)")


def log_metrics(log_path):
    """I derive these from a SessionTrajectory CSV; all of them are optional."""
    out = {"last_positive": np.nan, "script_complete": np.nan, "redirect_success": np.nan,
           "decided_fraction": np.nan, "mean_proc_ms": np.nan, "duration_s": np.nan}
    if not log_path or not Path(log_path).is_file():
        return out
    try:
        from arthur_live import analyze_session
    except ImportError:
        return out
    a = analyze_session(log_path)
    if "error" in a:
        return out
    out["last_positive"] = float(a["last_dominant"] in ("happy", "neutral")) if a["last_dominant"] else np.nan
    out["decided_fraction"] = a["decided_fraction"]; out["mean_proc_ms"] = a["mean_proc_ms"]; out["duration_s"] = a["duration_s"]
    rows = list(csv.DictReader(open(log_path, encoding="utf-8")))
    events = [r["value"] for r in rows if r["kind"] == "event"]
    out["script_complete"] = float(any(v.startswith("state=complete") or v.startswith("script_complete") for v in events))
    n_off = sum(v.startswith("offscript=") for v in events); n_red = sum(v.startswith("redirected=") for v in events)
    out["redirect_success"] = (n_red / n_off) if n_off else np.nan
    return out


def mann_whitney(a, b):
    try:
        from scipy.stats import mannwhitneyu
        a, b = [x for x in a if not math.isnan(x)], [x for x in b if not math.isnan(x)]
        if len(a) < 2 or len(b) < 2:
            return np.nan
        return float(mannwhitneyu(a, b, alternative="two-sided").pvalue)
    except ImportError:
        return np.nan


def analyse(path):
    df = pd.read_csv(path)
    missing = [c for c in COLS if c not in df.columns]
    if missing:
        raise SystemExit(f"sessions.csv is missing columns: {missing}")
    df["condition"] = df["condition"].str.strip().str.lower()
    df["sam_delta"] = df["sam_post"] - df["sam_pre"]
    df["q_mean"] = df[["q_attentive", "q_appropriate", "q_likeable", "q_return"]].mean(axis=1)
    lm = pd.DataFrame([log_metrics(p) for p in df["log_path"].fillna("")])
    df = pd.concat([df, lm], axis=1)
    metrics = ["sam_delta", "q_mean", "q_attentive", "q_appropriate", "q_likeable", "q_return",
               "rec_accepted", "rec_fit", "last_positive", "script_complete", "redirect_success", "decided_fraction",
               "mean_proc_ms", "duration_s"]
    rows = []
    for m in metrics:
        a = df.loc[df.condition == "adaptive", m].astype(float); b = df.loc[df.condition == "baseline", m].astype(float)
        row = {"metric": m, "n_adaptive": int(a.notna().sum()), "adaptive_mean": round(a.mean(), 3),
               "n_baseline": int(b.notna().sum()), "baseline_mean": round(b.mean(), 3),
               "difference": round(a.mean() - b.mean(), 3), "p_mann_whitney": round(mann_whitney(a, b), 4) if not math.isnan(mann_whitney(a, b)) else np.nan}
        if m in TARGETS:
            desc, fn = TARGETS[m]
            row["target"] = desc
            row["met"] = bool(fn(a.mean(), b.mean())) if not (math.isnan(a.mean()) or (math.isnan(b.mean()) and "baseline" in desc)) else None
        rows.append(row)
    res = pd.DataFrame(rows)
    res.to_csv("study_results.csv", index=False)
    n_ad, n_ba = int((df.condition == "adaptive").sum()), int((df.condition == "baseline").sum())
    md = ["# Arthur user study - results", "",
          f"Participants: adaptive n={n_ad}, baseline n={n_ba} (spec target >= 10 per condition: "
          f"{'met' if min(n_ad, n_ba) >= 10 else 'NOT met'})", "",
          res.to_string(index=False), "",
          "p-values: Mann-Whitney U, two-sided (NaN if scipy is not installed or n < 2). "
          "With n~10 per group only large effects reach p < 0.05; report means, differences and the target checks "
          "as the primary evidence and p-values as supporting."]
    Path("study_summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md)); print("\nwritten: study_results.csv, study_summary.md")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("sessions", nargs="?", help="sessions.csv")
    ap.add_argument("--template", metavar="PATH", help="write an empty sessions.csv template and exit")
    args = ap.parse_args()
    if args.template:
        write_template(args.template)
    elif args.sessions:
        analyse(args.sessions)
    else:
        ap.print_help()
