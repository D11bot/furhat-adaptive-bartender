"""
check_privacy.py: I run this from the repository root before every push.

It reports anything that could carry a participant's face or recording:
  * media / weight / cache files, by extension (even if .gitignore should have caught them)
  * notebooks that still have outputs (outputs embed images as base64)
  * text files (csv / json / md / py) that contain base64 image blobs or data: URIs
  * csv / json files with a column or key that looks like a real name or a contact field
  * any file larger than 5 MB
It exits with 1 if anything is flagged and 0 if the tree is clean. It never modifies a file.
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
    """I list the files git would commit (tracked + untracked and not ignored). Without git I fall back to every file."""
    try:
        out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"],
                             cwd=ROOT, capture_output=True, text=True, check=True).stdout
        files = [ROOT / line for line in out.splitlines() if line.strip()]
        if files:
            return files, "git (tracked + untracked, .gitignore applied)"
    except Exception:
        pass
    return [p for p in ROOT.rglob("*") if p.is_file() and ".git" not in p.parts], "all files (git not available)"


def notebook_has_outputs(path):
    try:
        nb = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return True   # If I cannot read it, I treat it as suspicious.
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
            continue   # I skip the checker itself, because it holds the blob patterns as literals.
        if ext in MEDIA:
            flags.append((rel, f"media/weights/cache file ({ext})"))
            continue
        if p.stat().st_size > SIZE_LIMIT:
            flags.append((rel, f"large file ({p.stat().st_size / 1e6:.1f} MB)"))
        if ext == ".ipynb":
            if notebook_has_outputs(p):
                flags.append((rel, "notebook still has outputs -> jupyter nbconvert --clear-output --inplace"))
            continue
        if ext in TEXT:
            try:
                text = p.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            if BASE64_BLOB.search(text):
                flags.append((rel, "contains a base64 / data-URI blob (embedded image?)"))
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
        print("clean: no media, no notebook outputs, no personal fields found")
        return 0
    print(f"\n{len(flags)} item(s) to look at before pushing:")
    for rel, why in flags:
        print(f"  - {rel}: {why}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
