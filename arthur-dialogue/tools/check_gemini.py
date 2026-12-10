"""Check the Gemini key and how busy each model is right now.

    cd arthur-dialogue
    python tools/check_gemini.py            # main + backup model, 3 calls each
    python tools/check_gemini.py gemini-3.6-flash --calls 5

Per model: OK + seconds per call, or why it failed:
  503 = model overloaded right now (try again in a minute; Arthur switches to the backup)
  429 = your free quota per minute / per day is used up (see https://ai.dev/rate-limit)
  400/403 = key wrong or not allowed, 404 = model name does not exist
Arthur needs about 1-2 s per call; above ~3 s his lines fall back to the script.
"""
import argparse
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from run_arthur import load_env  # noqa: E402


def main(argv=None):
    load_env(os.path.join(HERE, ".env"))
    from dialogue.llm import BACKUP_MODEL, DEFAULT_MODEL, REPHRASE_SCHEMA, GeminiPhraser

    ap = argparse.ArgumentParser(description="Is the Gemini key OK, and how busy are the models?")
    ap.add_argument("models", nargs="*", help="default: Arthur's main and backup model")
    ap.add_argument("--calls", type=int, default=3)
    args = ap.parse_args(argv)

    key = os.environ.get("GEMINI_API_KEY", "")
    if not key:
        print("No GEMINI_API_KEY in arthur-dialogue/.env")
        return 1
    print(f"Key: {key[:4]}...{key[-4:]} ({len(key)} characters)")
    models = args.models or [os.environ.get("GEMINI_MODEL") or DEFAULT_MODEL] + \
        [m.strip() for m in os.environ.get("GEMINI_BACKUP_MODEL", BACKUP_MODEL).split(",") if m.strip()]
    try:
        g = GeminiPhraser()
    except ImportError:
        print("pip install -U google-genai")
        return 1

    for model in models:
        times, errors = [], []
        for i in range(args.calls):
            g.models, g._cool = [model], {}           # this model only, no backup
            t0 = time.monotonic()
            try:
                g._call('Say hi to a guest. Return JSON: {"reply": "..."}', REPHRASE_SCHEMA, 0.0)
                times.append(time.monotonic() - t0)
            except Exception as e:
                code = getattr(e, "code", None) or getattr(e, "status_code", None) or type(e).__name__
                errors.append(str(code))
                if code == 429:                       # say which quota and when it comes back
                    m = re.search(r"requests per (day|minute)", str(e))
                    wait = re.search(r"retry in (\d+h)?(\d+m)?(\d+)?", str(e))
                    back = "".join(x for x in (wait.groups() if wait else ()) if x)
                    print(f"  {model}: free quota per {m.group(1) if m else '?'} used up"
                          + (f", back in {back}" + ("s" if back.isdigit() else "") if back else ""))
                    break
                if code in (400, 403, 404):
                    print(f"  {model}: {e}"[:300])
                    break
            time.sleep(0.5)
        ok = f"{len(times)}/{args.calls} OK" + (f", {sum(times) / len(times):.1f} s per call" if times else "")
        why = {"503": "overloaded", "429": "quota used up", "400": "bad request/key", "403": "key not allowed",
               "404": "unknown model"}
        bad = ", ".join(f"{e} ({why.get(e, 'error')})" for e in errors)
        verdict = "good" if times and not errors and sum(times) / len(times) < 2.5 else \
            "usable" if times else "not usable now"
        print(f"{model:24} {ok}{'  | ' + bad if bad else ''}  -> {verdict}")
    print("Free-tier limits and usage per model: https://ai.dev/rate-limit")
    return 0


if __name__ == "__main__":
    sys.exit(main())
