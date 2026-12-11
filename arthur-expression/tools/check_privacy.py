"""Check expression-module files for recordings, saved outputs and identifying fields.

I used this check to review files before sharing the code. It flags media,
archives, model files and feature caches by extension. It also checks for
notebook outputs, encoded data in text files, identifying field names in CSV
and JSON files, and files larger than 5 MiB.

Run from the arthur-expression directory with python tools/check_privacy.py.
An exit code of 1 means that the listed files need review. A code of 0 means
the check found no matches.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MEDIA = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".wav", ".mp3",
         ".jpg", ".jpeg", ".png", ".gif", ".bmp", ".tif", ".tiff", ".webp", ".svg",
         ".npy", ".npz", ".pt", ".pth", ".pkl", ".joblib", ".safetensors", ".onnx",
         ".zip", ".tar", ".gz"}
TEXT = {".csv", ".json", ".md", ".py", ".txt", ".yaml", ".yml"}
NAME_FIELDS = re.compile(r"^(name|full_?name|first_?name|last_?name|surname|email|e-?mail|phone|address|participant_?name)$", re.I)
BASE64_BLOB = re.compile(r"(data:image/|iVBORw0KGgo|/9j/4AAQ|[A-Za-z0-9+/]{400,}={0,2})")
SIZE_LIMIT = 5 * 1024 * 1024


def tracked_or_all():
    """List tracked and unignored files in the module. Fall back to a directory scan when Git returns no paths."""
    try:
        out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"],
                             cwd=ROOT, capture_output=True, text=True, check=True).stdout
        files = [ROOT / line for line in out.splitlines() if line.strip()]
        if files:
            return files, "git (tracked + untracked, .gitignore applied)"
    except Exception:
        pass
    return [p for p in ROOT.rglob("*") if p.is_file() and ".git" not in p.parts], "all module files (directory scan)"


def notebook_has_outputs(path):
    try:
        nb = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return True   # Flag unreadable notebooks for review.
    for cell in nb.get("cells", []):
        if cell.get("cell_type") == "code" and cell.get("outputs"):
            return True
    return False


def main():
    files, mode = tracked_or_all()
    flags = []
    for p in files:
        rel = p.relative_to(ROOT)
        ext = p.suffix.lower()
        if p.name in (".gitkeep",) or p.resolve() == Path(__file__).resolve():
            continue   # The checker contains the patterns it searches for.
        if ext in MEDIA:
            flags.append((rel, f"media/weights/cache file ({ext})"))
            continue
        if p.stat().st_size > SIZE_LIMIT:
            flags.append((rel, f"large file ({p.stat().st_size / 1e6:.1f} MB)"))
        if ext == ".ipynb":
            if notebook_has_outputs(p):
                flags.append((rel, "check notebook readability and clear saved cell outputs"))
            continue
        if ext in TEXT:
            try:
                text = p.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            if BASE64_BLOB.search(text):
                flags.append((rel, "text matches an embedded image or base64 pattern"))
            if ext == ".csv":
                header = text.splitlines()[0] if text else ""
                bad = [h for h in header.split(",") if NAME_FIELDS.match(h.strip().strip('"'))]
                if bad:
                    flags.append((rel, f"csv header has personal field(s): {bad}"))
            if ext == ".json":
                try:
                    keys = set()

                    def walk(o):
                        if isinstance(o, dict):
                            for k, v in o.items():
                                keys.add(str(k)); walk(v)
                        elif isinstance(o, list):
                            for v in o:
                                walk(v)
                    walk(json.loads(text))
                    bad = sorted(k for k in keys if NAME_FIELDS.match(k))
                    if bad:
                        flags.append((rel, f"json has personal key(s): {bad}"))
                except Exception:
                    pass
    print(f"checked {len(files)} files [{mode}]")
    if not flags:
        print("No files matched the checks.")
        return 0
    print(f"\n{len(flags)} item(s) to look at before pushing:")
    for rel, why in flags:
        print(f"  - {rel}: {why}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
