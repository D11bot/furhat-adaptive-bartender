"""LLM phrasing (Gemini). The script leads, the LLM only understands and words the reply.

The instructions live in ../prompts/*.md (edit those, not this file):
  persona.md     system instruction for every call (Arthur's role, golden rules)
  greeting.md    S1 greeting
  understand.md  classify every customer turn (JSON contract) + memory facts + "is the sentence complete?"
  say.md         word a scripted line; the state guide (S2_checkin / S6_checkback / S7_farewell /
                 turn_taking .md) and the drink facts from data/drinks.json are added
  S4_recommend.md  S4: the LLM runs the recommendation talk and picks the drink from a list the code filtered
  joke.md        joke slot after serving (only with --llm-jokes)

Every call has a hard timeout (3 s). Invalid JSON, a gesture outside the library, a missing question or
no answer in time -> the caller uses the seed line and logs a fallback.

Setup:
    pip install google-genai
    put GEMINI_API_KEY=... into arthur-dialogue/.env (run_arthur.py reads it)
    optional: GEMINI_MODEL (default: gemini-3.5-flash-lite, the fastest), GEMINI_BACKUP_MODEL
    (comma-separated, default: gemini-3.1-flash-lite,gemini-3.6-flash; used while the main model is
    overloaded or out of quota - every model has its own free quota),
    GEMINI_THINKING (minimal/low/...)
"""
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from pathlib import Path
from typing import Dict, Optional, Tuple

from .gestures import ARTHUR_LIBRARY

PROMPTS = Path(__file__).resolve().parent.parent / "prompts"
DEFAULT_MODEL = "gemini-3.5-flash-lite"
# Backups, each with its own free quota (Dec 2026): 3.1 Flash-Lite 15/min + 500/day, 3.6 Flash only 5/min + 20/day
BACKUP_MODEL = "gemini-3.1-flash-lite,gemini-3.6-flash"
GUIDES = {"S2": "S2_checkin", "S6": "S6_checkback", "S7": "S7_farewell", "turn_taking": "turn_taking"}
S4_ACTIONS = ("recommend", "explain", "serve", "ask", "options", "off_topic", "nothing")


def load_prompt(name: str) -> str:
    """prompts/<name>.md without the leading <!-- comment --> (that one is for humans)."""
    text = (PROMPTS / f"{name}.md").read_text(encoding="utf-8")
    return re.sub(r"^\s*<!--.*?-->\s*", "", text, flags=re.S).strip()


def fill(template: str, **values) -> str:
    """Replace {name} for the given names only, so JSON examples with braces stay as they are."""
    return re.sub(r"\{(\w+)\}", lambda m: str(values[m.group(1)]) if m.group(1) in values else m.group(0), template)


PERSONA = fill(load_prompt("persona"), gestures=", ".join(ARTHUR_LIBRARY))

STYLE_HINT = {
    "joke": "light joke or playful remark, self-irony about being only a head is welcome",
    "casual": "relaxed, friendly opener, a little self-irony is fine",
    "calm": "calm, warm, quiet; no jokes",
    "short": "short, efficient, calm; no jokes, no small talk",
    "ask": "neutral and friendly; you are not sure how they feel, so just ask",
    "small_talk": "friendly small talk; you cannot see the customer",
}
JOKE_HINT = {
    "puns": "wordplay about drinks or the bar",
    "self_irony": "about being only a head, a robot, bolted to the counter",
    "teasing": "gentle, friendly teasing about the occasion or the moment, never about the person",
    "absurd": "a short surreal bar story",
}

GREETING_SCHEMA = {
    "type": "object",
    "properties": {"welcome": {"type": "string"}, "question": {"type": "string"}, "gesture": {"type": "string"}},
    "required": ["welcome", "question"],
}
UNDERSTAND_SCHEMA = {
    "type": "object",
    "properties": {
        "intent": {"type": "string"}, "drink": {"type": "string"}, "category": {"type": "string"},
        "preferences": {"type": "object", "properties": {
            "taste": {"type": "array", "items": {"type": "string"}},
            "avoid": {"type": "array", "items": {"type": "string"}},
            "alcohol": {"type": ["boolean", "null"]}, "temperature": {"type": ["string", "null"]}}},
        "occasion": {"type": "string"}, "speech_sentiment": {"type": "string"}, "driving": {"type": "boolean"},
        "stated_mood": {"type": "string"}, "wants_other": {"type": "boolean"}, "complete": {"type": "boolean"},
        "remember": {"type": "array", "items": {"type": "string"}}, "offtopic_answer": {"type": "string"},
    },
    "required": ["intent", "speech_sentiment"],
}
REPHRASE_SCHEMA = {"type": "object", "properties": {"reply": {"type": "string"}}, "required": ["reply"]}
JOKE_SCHEMA = {"type": "object", "properties": {"joke": {"type": "string"}}, "required": ["joke"]}
RECOMMEND_SCHEMA = {
    "type": "object",
    "properties": {"action": {"type": "string", "enum": list(S4_ACTIONS)}, "drink": {"type": "string"},
                   "say": {"type": "string"}, "remember": {"type": "array", "items": {"type": "string"}},
                   "no_alcohol": {"type": "boolean"}},
    "required": ["action", "say"],
}


def _history(turns) -> str:
    """The visit so far (the state machine already cut it to cfg.history_turns)."""
    return " / ".join(f"{t['role']}: {t['text']}" for t in (turns or [])) or "(none)"


def _memory(facts) -> str:
    return "; ".join(facts) if facts else "(nothing yet)"


def menu_by_category() -> str:
    from .menu import MENU
    groups: Dict[str, list] = {}
    for d in MENU.values():
        groups.setdefault(d.category, []).append(d.name + ("" if d.alcohol else " (no alcohol)"))
    return " | ".join(f"{cat}: {', '.join(names)}" for cat, names in groups.items())


def build_prompt(request: dict) -> Tuple[str, dict, float]:
    """(prompt, JSON schema, temperature) for one request. No network, so tests can check every prompt."""
    task = request.get("task")
    humour = "yes" if request.get("humour_allowed") else "no"
    if task == "greeting":
        return fill(load_prompt("greeting"), mood=request["mood"], style=request["style"],
                    style_hint=STYLE_HINT.get(request["style"], ""), humour=humour,
                    seed_welcome=request["seed_welcome"], seed_question=request["seed_question"]), GREETING_SCHEMA, 0.9
    if task == "understand":
        return fill(load_prompt("understand"), state=request.get("state"), question=request.get("question"),
                    pending=request.get("pending") or "none", mood=request.get("mood"),
                    memory=_memory(request.get("memory")), history=_history(request.get("history")),
                    utterance=request.get("utterance"), menu=menu_by_category()), UNDERSTAND_SCHEMA, 0.2
    if task == "rephrase":
        guide = GUIDES.get(request.get("guide") or request.get("state") or "")
        return fill(load_prompt("say"), state=request.get("state"), mood=request.get("mood"), humour=humour,
                    memory=_memory(request.get("memory")), history=_history(request.get("history")),
                    guide=load_prompt(guide) if guide else "",
                    facts=" ".join(request.get("facts") or []) or "(none needed)",
                    seed=request.get("seed")), REPHRASE_SCHEMA, 0.9
    if task == "recommend":
        return fill(load_prompt("S4_recommend"), situation=request.get("situation") or "-",
                    mood=request.get("mood") or "unknown", mood_fit=request.get("mood_fit") or "",
                    memory=_memory(request.get("memory")), history=_history(request.get("history")),
                    pending=request.get("pending") or "none", guest=request.get("guest") or "",
                    drinks="\n".join(request.get("drinks") or []), house=request.get("house") or "-",
                    notes="\n".join(request.get("notes") or [])), RECOMMEND_SCHEMA, 0.7
    if task == "joke":
        return fill(load_prompt("joke"), style=request.get("style"), style_hint=JOKE_HINT.get(request.get("style"), ""),
                    mood=request.get("mood"), drink=request.get("drink") or "-", memory=_memory(request.get("memory")),
                    used=" / ".join(request.get("used") or []) or "(none)"), JOKE_SCHEMA, 1.0
    raise ValueError(f"unknown task {task}")


def default_thinking(model: str) -> str:
    """Flash-Lite thinks "minimal" by default; Flash would think "medium" (too slow for a 3 s budget)."""
    return "minimal" if re.search(r"flash-lite|\b3(\.6)?-flash", model) else ""


class GeminiPhraser:
    def __init__(self, model: Optional[str] = None, api_key: Optional[str] = None):
        from google import genai  # imported lazily: tests and seed-only runs need no key
        key = api_key or os.environ.get("GEMINI_API_KEY")
        try:                     # no SDK retries (they eat the 3 s budget and block the pool); 10 s = API minimum
            from google.genai import types
            self.client = genai.Client(api_key=key, http_options=types.HttpOptions(
                timeout=10000, retry_options=types.HttpRetryOptions(attempts=1)))
        except Exception:        # older google-genai
            self.client = genai.Client(api_key=key)
        self.model = model or os.environ.get("GEMINI_MODEL") or DEFAULT_MODEL
        backups = [m.strip() for m in os.environ.get("GEMINI_BACKUP_MODEL", BACKUP_MODEL).split(",") if m.strip()]
        self.models = [self.model] + [m for m in dict.fromkeys(backups) if m != self.model]
        self.thinking_override = os.environ.get("GEMINI_THINKING")
        self.no_thinking = set()             # models that refused the thinking setting
        self._cool: Dict[str, float] = {}    # model -> time until which it is skipped (503 / 429)
        self.last_model = self.model
        self._pool = ThreadPoolExecutor(max_workers=4)

    @property
    def thinking(self) -> str:
        return self.thinking_override if self.thinking_override is not None else default_thinking(self.model)

    def _model_now(self) -> str:
        now = time.monotonic()
        for m in self.models:
            if self._cool.get(m, 0.0) <= now:
                return m
        return min(self.models, key=lambda m: self._cool.get(m, 0.0))

    def _prompt(self, request: dict) -> Tuple[str, dict]:
        prompt, schema, _ = build_prompt(request)
        return prompt, schema

    def _call(self, prompt: str, schema: dict, temperature: float = 0.9, _retry: int = 0) -> str:
        model = self._model_now()
        config = {
            "system_instruction": PERSONA,
            "response_mime_type": "application/json",
            "response_json_schema": schema,
            "temperature": temperature,
            "max_output_tokens": 512,          # includes thinking tokens
        }
        thinking = self.thinking_override if self.thinking_override is not None else default_thinking(model)
        if thinking and model not in self.no_thinking:
            config["thinking_config"] = {"thinking_level": thinking}
        t0 = time.monotonic()
        try:
            resp = self.client.models.generate_content(model=model, contents=prompt, config=config)
        except Exception as e:
            code = getattr(e, "code", None) or getattr(e, "status_code", None)
            if code in (429, 503):           # out of quota / overloaded: use the other model for a while
                wait = 3600.0 if "per day" in str(e) else 30.0 if code == 429 else 5.0   # daily quota: skip it
                self._cool[model] = time.monotonic() + wait
                other = self._model_now()
                if other != model and time.monotonic() - t0 < 1.2 and _retry < len(self.models) - 1:
                    return self._call(prompt, schema, temperature, _retry=_retry + 1)   # still time: ask the next
            elif "think" in str(e).lower():
                self.no_thinking.add(model)
            raise
        self.last_model = model
        return resp.text

    def ping(self, timeout_s: float = 15.0) -> Tuple[bool, float, str]:
        """Tiny calls at start-up (also opens the connection): (ok, seconds of the last call, error).
        Tries the backup model if the main one is overloaded / out of quota."""
        error = "unknown"
        for attempt in range(len(self.models) + 1):
            t0 = time.monotonic()
            future = self._pool.submit(self._call, 'Say hi to a guest. Return JSON: {"reply": "..."}',
                                       REPHRASE_SCHEMA, 0.0)
            try:
                json.loads(future.result(timeout=timeout_s))
                return True, time.monotonic() - t0, ""
            except FutureTimeout:
                error = "timeout"
            except Exception as e:
                error = f"{type(e).__name__}: {str(e)[:200]}"
                if "API_KEY" in str(e) or "API key" in str(e) or "PERMISSION_DENIED" in str(e):
                    break
        return False, time.monotonic() - t0, error

    def understand(self, request: dict, timeout_s: float = 3.0) -> Tuple[Optional[dict], str]:
        return self.phrase(dict(request, task="understand"), timeout_s)

    def rephrase(self, request: dict, timeout_s: float = 3.0) -> Tuple[Optional[dict], str]:
        return self.phrase(dict(request, task="rephrase"), timeout_s)

    def recommend(self, request: dict, timeout_s: float = 3.0) -> Tuple[Optional[dict], str]:
        return self.phrase(dict(request, task="recommend"), timeout_s)

    def joke(self, request: dict, timeout_s: float = 3.0) -> Tuple[Optional[dict], str]:
        return self.phrase(dict(request, task="joke"), timeout_s)

    def phrase(self, request: dict, timeout_s: float = 3.0) -> Tuple[Optional[dict], str]:
        """Returns (parsed JSON, "ok") or (None, reason)."""
        try:
            prompt, schema, temperature = build_prompt(request)
        except Exception as e:
            return None, f"prompt_error:{e}"
        future = self._pool.submit(self._call, prompt, schema, temperature)
        try:
            text = future.result(timeout=timeout_s)
        except FutureTimeout:
            return None, "timeout"
        except Exception as e:
            return None, f"error:{type(e).__name__}"
        try:
            data = json.loads(text)
        except (TypeError, ValueError):
            return None, "invalid_json"
        if not isinstance(data, dict):
            return None, "invalid_json"
        return data, "ok"
