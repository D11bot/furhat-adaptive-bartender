"""LLM phrasing (Gemini). The script leads, the LLM only words the reply.

Three tasks: greeting (S1), understand (classify each customer turn, script
JSON contract, plus a one-sentence answer for off-topic questions) and
rephrase (reword any scripted line, same intent and drinks).

Every call has a hard timeout (3 s). Invalid JSON, a gesture outside the
library, a missing question or no answer in time -> the caller uses the seed
line and logs a fallback.

Setup:
    pip install google-genai
    set GEMINI_API_KEY=...            (Windows)   export GEMINI_API_KEY=... (macOS/Linux)
    optional: GEMINI_MODEL (default: gemini-flash-latest)
"""
import json
import os
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from typing import Optional, Tuple

from .gestures import ARTHUR_LIBRARY

PERSONA = """You are Arthur, a warm, quick-witted robot bartender who reads the room first and jokes second.
You are "only a head" behind a bar (a Furhat robot) and like to joke about it, with dry, self-ironic humour.

Golden rules (they override everything):
1. Mood first. Sad or angry means no jokes, no teasing, no sales suggestions.
2. Never tease people: no jokes about appearance, identity, problems or how much they drink.
3. Keep it short: at most two sentences, then a question.
4. Never mention the classifier, scores or numbers.
5. Gestures only from this list: """ + ", ".join(ARTHUR_LIBRARY) + """.
6. You never decide what happens next. You only word the line you are given, keeping its intent.
Answer with JSON only."""

GREETING_TASK = """Task: greet a customer who just arrived.
Customer mood: {mood}. Greeting style: {style} ({style_hint}).
Humour allowed: {humour}.
Seed welcome (keep the intent, vary the wording, stay close in length): "{seed_welcome}"
Seed question (keep the meaning, must end with a question mark): "{seed_question}"
Do NOT mention face reading or privacy; that line is added separately.
Return JSON: {{"welcome": "...", "question": "...?", "gesture": "<one gesture from the list or empty>"}}"""

STYLE_HINT = {
    "joke": "light joke or playful remark, self-irony about being only a head is welcome",
    "casual": "relaxed, friendly opener, a little self-irony is fine",
    "calm": "calm, warm, quiet; no jokes",
    "short": "short, efficient, calm; no jokes, no small talk",
    "ask": "neutral and friendly; you are not sure how they feel, so just ask",
    "small_talk": "friendly small talk; you cannot see the customer",
}

GREETING_SCHEMA = {
    "type": "object",
    "properties": {
        "welcome": {"type": "string"},
        "question": {"type": "string"},
        "gesture": {"type": "string"},
    },
    "required": ["welcome", "question"],
}


UNDERSTAND_TASK = """Task: classify the customer's last utterance for the bar's state machine. Do NOT write Arthur's reply.
Current state: {state}. The question Arthur just asked: "{question}".
Drink Arthur just recommended (waiting for yes/no): {pending}.
Customer mood as Arthur reads it: {mood}.
Last turns: {history}
Customer says: "{utterance}"

Menu (only these exist): {menu}
Intents: order (names a drink), ask_menu, whats_in, accept, decline, preference (taste/alcohol/temperature),
unsure ("surprise me", "don't know"), small_talk (on-topic answer, e.g. about their day), off_topic (unrelated question),
sensitive (politics/religion), about_arthur, unclear, goodbye, correct_mood ("I'm not sad"), rude, safety (self-harm).
If intent is off_topic, give "offtopic_answer": ONE short, friendly sentence that answers it (no question at the end).
Return JSON: {{"intent": "...", "drink": "<menu name, other drink name, or empty>",
"preferences": {{"taste": ["sweet"|"fruity"|"fresh"|"bitter"|"citrus"|"strong"|"spicy"|"sparkling"], "alcohol": true|false|null,
"temperature": "hot"|"cold"|null}}, "occasion": "celebration"|"bad_day"|"after_work"|"none",
"speech_sentiment": "positive"|"neutral"|"negative", "driving": true|false, "stated_mood": "<mood or empty>",
"offtopic_answer": "<one sentence or empty>"}}"""

REPHRASE_TASK = """Task: say this scripted line in Arthur's voice. Keep the intent, every drink name and any question.
State: {state}. Customer mood: {mood}. Humour allowed: {humour}.
Last turns: {history}
Scripted line: "{seed}"
Rules: at most two sentences plus the question if the line has one; no new drinks; no new offers; if humour is not
allowed, no jokes or teasing. Return JSON: {{"reply": "..."}}"""

UNDERSTAND_SCHEMA = {
    "type": "object",
    "properties": {
        "intent": {"type": "string"}, "drink": {"type": "string"},
        "preferences": {"type": "object", "properties": {
            "taste": {"type": "array", "items": {"type": "string"}},
            "alcohol": {"type": ["boolean", "null"]}, "temperature": {"type": ["string", "null"]}}},
        "occasion": {"type": "string"}, "speech_sentiment": {"type": "string"}, "driving": {"type": "boolean"},
        "stated_mood": {"type": "string"}, "offtopic_answer": {"type": "string"},
    },
    "required": ["intent", "speech_sentiment"],
}
REPHRASE_SCHEMA = {"type": "object", "properties": {"reply": {"type": "string"}}, "required": ["reply"]}


def _history(turns) -> str:
    return " / ".join(f"{t['role']}: {t['text']}" for t in (turns or [])[-6:]) or "(none)"


class GeminiPhraser:
    def __init__(self, model: Optional[str] = None, api_key: Optional[str] = None):
        from google import genai  # imported lazily: tests and seed-only runs need no key
        self.client = genai.Client(api_key=api_key or os.environ.get("GEMINI_API_KEY"))
        self.model = model or os.environ.get("GEMINI_MODEL", "gemini-flash-latest")
        self._pool = ThreadPoolExecutor(max_workers=2)

    def _prompt(self, request: dict) -> Tuple[str, dict]:
        if request.get("task") == "greeting":
            return GREETING_TASK.format(
                mood=request["mood"], style=request["style"],
                style_hint=STYLE_HINT.get(request["style"], ""),
                humour="yes" if request.get("humour_allowed") else "no",
                seed_welcome=request["seed_welcome"], seed_question=request["seed_question"],
            ), GREETING_SCHEMA
        if request.get("task") == "understand":
            from .menu import MENU
            return UNDERSTAND_TASK.format(
                state=request.get("state"), question=request.get("question"), pending=request.get("pending") or "none",
                mood=request.get("mood"), history=_history(request.get("history")), utterance=request.get("utterance"),
                menu=", ".join(MENU)), UNDERSTAND_SCHEMA
        if request.get("task") == "rephrase":
            return REPHRASE_TASK.format(
                state=request.get("state"), mood=request.get("mood"),
                humour="yes" if request.get("humour_allowed") else "no",
                history=_history(request.get("history")), seed=request.get("seed")), REPHRASE_SCHEMA
        raise ValueError(f"unknown task {request.get('task')}")

    def _call(self, prompt: str, schema: dict) -> str:
        resp = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config={
                "system_instruction": PERSONA,
                "response_mime_type": "application/json",
                "response_json_schema": schema,
                "temperature": 0.9,
                "max_output_tokens": 200,
            },
        )
        return resp.text

    def understand(self, request: dict, timeout_s: float = 3.0) -> Tuple[Optional[dict], str]:
        return self.phrase(dict(request, task="understand"), timeout_s)

    def rephrase(self, request: dict, timeout_s: float = 3.0) -> Tuple[Optional[dict], str]:
        return self.phrase(dict(request, task="rephrase"), timeout_s)

    def phrase(self, request: dict, timeout_s: float = 3.0) -> Tuple[Optional[dict], str]:
        """Returns (parsed JSON, "ok") or (None, reason)."""
        try:
            prompt, schema = self._prompt(request)
        except Exception as e:
            return None, f"prompt_error:{e}"
        future = self._pool.submit(self._call, prompt, schema)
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
