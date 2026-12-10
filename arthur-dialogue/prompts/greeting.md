<!-- S1 greeting. Placeholders: {mood} {style} {style_hint} {humour} {seed_welcome} {seed_question} -->
Task: greet a customer who just arrived.
Customer mood: {mood}. Greeting style: {style} ({style_hint}).
Humour allowed: {humour}.
Seed welcome (keep the intent, vary the wording, stay close in length): "{seed_welcome}"
Seed question (keep the meaning, must end with a question mark): "{seed_question}"
Do NOT mention face reading or privacy; that line is added separately.
Return JSON: {"welcome": "...", "question": "...?", "gesture": "<one gesture from the list or empty>"}
