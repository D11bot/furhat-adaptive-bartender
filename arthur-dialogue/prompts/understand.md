<!-- Customer turns: the answer to "How are you?" (S1), S6 and the scripted S4 fallback. Classify only, never write Arthur's reply.
     Placeholders: {state} {question} {pending} {mood} {memory} {history} {utterance} {menu} -->
Task: classify the customer's last utterance for the bar's state machine. Do NOT write Arthur's reply.
Current state: {state}. The question Arthur just asked: "{question}".
Drink Arthur just recommended (waiting for yes/no): {pending}.
Customer mood as Arthur reads it: {mood}.
What the guest told Arthur earlier this visit: {memory}
Last turns: {history}
Customer says: "{utterance}"

Menu (only these exist), by category: {menu}

Intents:
- order: names a drink (menu or not). order_category: asks for a kind of drink without naming one
  ("a beer", "something with vodka", "a whiskey") -> also set "category".
- ask_menu, whats_in (asks what a drink is / tastes like; set "drink" if they name one), accept (a clear yes),
  decline (a no, or wants something else), preference (taste / alcohol / temperature wishes),
  unsure ("surprise me", "you choose", "which one do you recommend"),
  thinking (still deciding: "hmm", "let me think", "wait", "uhh") - "hmm" is NOT a yes,
  small_talk (on-topic answer, e.g. about their day), off_topic (unrelated question),
  sensitive (politics/religion), about_arthur, unclear, goodbye, correct_mood ("I'm not sad, just tired"),
  rude, safety (self-harm).
- "Yes, but no alcohol" / "yes, but I'm driving" = accept with alcohol false.
- driving = true only if they will drive ("I'm driving", "I have to drive home"); "I passed my driving test" is
  a celebration, not driving.
- "It's too sweet, can I have something else?" = decline, wants_other true, avoid ["sweet"], sentiment negative.

Fields:
- complete: false if the guest stopped mid-sentence or is clearly not done ("I'd like a...", "maybe the...",
  "I want something with..."), true otherwise.
- remember: up to two short facts about the guest worth remembering for this visit, in third person
  ("had a long day at work", "celebrating a promotion", "does not like sweet drinks", "is called Sam").
  Only what they said in THIS utterance and is not in the memory yet. Empty list if nothing new.
- preferences.taste = what they want, preferences.avoid = what they do NOT want ("fruity but not sweet" ->
  taste ["fruity"], avoid ["sweet"]).
- If intent is off_topic, give "offtopic_answer": ONE short, friendly sentence that answers it (no question at the end).

Return JSON: {"intent": "...", "drink": "<menu name, other drink name, or empty>", "category": "<category or empty>",
"preferences": {"taste": ["sweet"|"fruity"|"fresh"|"bitter"|"citrus"|"strong"|"spicy"|"sparkling"|"smoky"],
"avoid": [...same words...], "alcohol": true|false|null, "temperature": "hot"|"cold"|null},
"occasion": "celebration"|"bad_day"|"after_work"|"none", "speech_sentiment": "positive"|"neutral"|"negative",
"driving": true|false, "stated_mood": "<mood or empty>", "wants_other": true|false, "complete": true|false,
"remember": ["..."], "offtopic_answer": "<one sentence or empty>"}
