"""Compare the adaptive and baseline conditions in Arthur's between-subjects user study.

I wrote this script to summarise the questionnaire and session logs. The input
is a CSV with one row per participant. The template includes two example rows
to replace with study observations.

    participant    Participant code
    condition      adaptive or baseline
    sam_pre/post   Self-Assessment Manikin valence before and after the session
                   (1 to 9, with 9 the most positive)
    q_*            Four ratings from 1 to 7 for attentiveness, appropriateness,
                   likeability and willingness to return
    rec_accepted   Acceptance of the first drink recommendation (1 or 0)
    rec_fit        How well the recommendation fitted the guest's mood (1 to 7)
    log_path       Optional CSV from SessionTrajectory

The script compares group means with the project targets. With a session log,
it also summarises tracker coverage and processing time, the final dominant
expression, completion events and redirections. Outputs are study_results.csv
and study_summary.md in the working directory.

From the arthur-expression directory, create a template, fill it in, then run the analysis.
    python study/study_analysis.py --template sessions.csv
    python study/study_analysis.py sessions.csv
"""
import argparse
import csv
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "live"))   # Import the session metrics from the sibling live module.

import numpy as np
import pandas as pd

TARGETS = {  # Metrics 2 to 4 in our project plan.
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
    """Calculate expression, timing and dialogue measures from an optional session log."""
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
          f"The adaptive condition had {n_ad} participants and the baseline had {n_ba}. "
          f"The study target of 10 per condition was {'met' if min(n_ad, n_ba) >= 10 else 'not met'}.", "",
          res.to_string(index=False), "",
          "The table gives group means, their differences (adaptive minus baseline) and the study targets. "
          "With SciPy installed, metrics with at least two observations per group also have a two-sided "
          "Mann-Whitney U p-value."]
    Path("study_summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md)); print("\nwritten: study_results.csv, study_summary.md")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("sessions", nargs="?", help="sessions.csv")
    ap.add_argument("--template", metavar="PATH", help="write a sessions.csv template with two example rows")
    args = ap.parse_args()
    if args.template:
        write_template(args.template)
    elif args.sessions:
        analyse(args.sessions)
    else:
        ap.print_help()
