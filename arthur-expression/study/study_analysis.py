"""Compare the adaptive and baseline sessions in Arthur's within-subject user study.

Each participant talks to Arthur twice, once with the adaptive dialogue and once with
the baseline, and half of the participants start with each version. I wrote this
script to summarise the questionnaires and session logs. The input is a CSV with
one row per participant and session, so each participant has two rows. The template
includes two example rows for one participant to replace with study observations.

    participant    Participant code
    order          adaptive_first or baseline_first
    condition      adaptive or baseline
    sam_pre/post   Self-Assessment Manikin valence before and after the session
                   (1 to 9, with 9 the most positive)
    q_*            Four ratings from 1 to 7 for attentiveness, appropriateness,
                   likeability and willingness to return
    rec_accepted   Acceptance of the first drink recommendation (1 or 0)
    rec_fit        How well the recommendation fitted the guest's mood (1 to 7)
    log_path       Optional CSV from SessionTrajectory

The script pairs the two sessions of each participant, compares the means with the
project targets and runs a two-sided Wilcoxon signed-rank test on the paired
differences. With a session log, it also summarises tracker coverage and processing
time, the final dominant expression, completion events and redirections. Outputs are
study_results.csv and study_summary.md in the working directory.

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

N_TARGET = 10  # The number of participants we plan to recruit.
TARGETS = {  # Metrics 2 to 4 in our project plan.
    "sam_delta": ("adaptive mean >= 1.0 and >= baseline + 0.5", lambda a, b: a >= 1.0 and a - b >= 0.5),
    "q_mean": ("adaptive mean >= 5/7 and >= baseline + 0.5", lambda a, b: a >= 5.0 and a - b >= 0.5),
    "rec_accepted": ("adaptive >= 0.60 and >= baseline + 0.15", lambda a, b: a >= 0.60 and a - b >= 0.15),
    "rec_fit": ("adaptive mean >= 5/7", lambda a, b: a >= 5.0),
    "last_positive": (">= 0.70 of sessions end happy/neutral (adaptive)", lambda a, b: a >= 0.70),
    "script_complete": (">= 0.80 of sessions complete the script", lambda a, b: a >= 0.80),
    "redirect_success": (">= 0.80 of off-script excursions redirected", lambda a, b: a >= 0.80),
}
COLS = ["participant", "order", "condition", "sam_pre", "sam_post", "q_attentive", "q_appropriate", "q_likeable",
        "q_return", "rec_accepted", "rec_fit", "log_path"]


def write_template(path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(COLS)
        w.writerow(["P001", "adaptive_first", "adaptive", 5, 7, 6, 6, 6, 5, 1, 6, "logs/P001_adaptive.csv"])
        w.writerow(["P001", "adaptive_first", "baseline", 5, 5, 4, 4, 5, 4, 0, 4, "logs/P001_baseline.csv"])
    print("template written:", path, "(two example rows for one participant - replace them)")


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


def wilcoxon_p(a, b):
    """Two-sided Wilcoxon signed-rank p-value for paired values, or NaN when it cannot be computed."""
    try:
        from scipy.stats import wilcoxon
    except ImportError:
        return np.nan
    pairs = [(x, y) for x, y in zip(a, b) if not (math.isnan(x) or math.isnan(y))]
    if len(pairs) < 2 or all(x == y for x, y in pairs):
        return np.nan
    return float(wilcoxon([x for x, _ in pairs], [y for _, y in pairs], alternative="two-sided").pvalue)


def analyse(path):
    df = pd.read_csv(path)
    missing = [c for c in COLS if c not in df.columns]
    if missing:
        raise SystemExit(f"sessions.csv is missing columns: {missing}")
    for c in ("condition", "order"):
        df[c] = df[c].astype(str).str.strip().str.lower()
    df["sam_delta"] = df["sam_post"] - df["sam_pre"]
    df["q_mean"] = df[["q_attentive", "q_appropriate", "q_likeable", "q_return"]].mean(axis=1)
    lm = pd.DataFrame([log_metrics(p) for p in df["log_path"].fillna("")])
    df = pd.concat([df.reset_index(drop=True), lm], axis=1)

    # I keep participants who have exactly one adaptive and one baseline session.
    counts = df.groupby("participant")["condition"].apply(lambda c: sorted(c) == ["adaptive", "baseline"])
    complete = counts[counts].index
    skipped = sorted(set(df["participant"]) - set(complete))
    df = df[df["participant"].isin(complete)]
    n = len(complete)
    n_order = df.drop_duplicates("participant")["order"].value_counts().to_dict()

    metrics = ["sam_delta", "q_mean", "q_attentive", "q_appropriate", "q_likeable", "q_return",
               "rec_accepted", "rec_fit", "last_positive", "script_complete", "redirect_success", "decided_fraction",
               "mean_proc_ms", "duration_s"]
    rows = []
    for m in metrics:
        wide = df.pivot(index="participant", columns="condition", values=m).astype(float)
        a, b = wide["adaptive"], wide["baseline"]
        both = a.notna() & b.notna()
        row = {"metric": m, "n_pairs": int(both.sum()), "adaptive_mean": round(a.mean(), 3),
               "baseline_mean": round(b.mean(), 3), "mean_paired_difference": round((a - b)[both].mean(), 3),
               "p_wilcoxon": wilcoxon_p(list(a), list(b))}
        row["p_wilcoxon"] = round(row["p_wilcoxon"], 4) if not math.isnan(row["p_wilcoxon"]) else np.nan
        if m in TARGETS:
            desc, fn = TARGETS[m]
            row["target"] = desc
            row["met"] = bool(fn(a.mean(), b.mean())) if not (math.isnan(a.mean()) or (math.isnan(b.mean()) and "baseline" in desc)) else None
        rows.append(row)
    res = pd.DataFrame(rows)
    res.to_csv("study_results.csv", index=False)
    md = ["# Arthur user study - results", "",
          f"{n} participants completed both sessions. The study target of {N_TARGET} participants was "
          f"{'met' if n >= N_TARGET else 'not met'}. Session order: {n_order}."]
    if skipped:
        md.append(f"I left out {len(skipped)} participant(s) without one adaptive and one baseline session: {skipped}.")
    md += ["", res.to_string(index=False), "",
           "The table gives the mean of each condition, the mean paired difference (adaptive minus baseline) "
           "and the study targets. With SciPy installed, metrics with at least two complete pairs also have a "
           "two-sided Wilcoxon signed-rank p-value."]
    Path("study_summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md)); print("\nwritten: study_results.csv, study_summary.md")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("sessions", nargs="?", help="sessions.csv")
    ap.add_argument("--template", metavar="PATH", help="write a sessions.csv template with two example rows for one participant")
    args = ap.parse_args()
    if args.template:
        write_template(args.template)
    elif args.sessions:
        analyse(args.sessions)
    else:
        ap.print_help()
