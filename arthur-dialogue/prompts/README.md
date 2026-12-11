# Arthur's instruction files (Gemini)

The state machine decides **what** happens (course rule: the script leads). These files tell Gemini **how**
to understand the guest and how to word Arthur's line. Edit them freely; `dialogue/llm.py` reads them on
every call, so a change takes effect on the next run. `{name}` is filled in by the code (listed in the
comment at the top of each file; that comment is not sent to Gemini).

| File | Used in | What it does |
|---|---|---|
| `persona.md` | every call (system instruction) | Arthur's role as a bartender, golden rules, allowed gestures |
| `understand.md` | the answer to "How are you?" (S1), guest turns in S6 and in the scripted S4 fallback (S2 joke reaction and S3: rules only; the S4 talk reads the turn itself) | intent, drink / category, wishes (taste / avoid / alcohol), "is the sentence complete?", facts to remember |
| `say.md` | S1 (only the calm line for sad / angry guests), S2, S6, S7 + turn-taking | words a scripted line; gets the memory, the whole visit so far, the drink facts from `data/drinks.json` and one state guide: |
| `S2_checkin.md` | S1 calm line, S2 acknowledgement | show you listened (one concrete detail of what they said), at most a few words longer than the scripted line, no joke of its own |
| `S6_checkback.md` | S6 | how is it / recommend again, never push |
| `S7_farewell.md` | S7 | mood goodbye, may name one thing they told Arthur or the drink they had |
| `turn_taking.md` | S2, S4 talk, S6 | "A Mojito... or still deciding?" after an unfinished sentence or "hmm" (S3: fixed line) |
| `S4_recommend.md` | the S4 talk (own task, not `say.md`) | the LLM leads the recommendation over several turns and **picks the drink** from the menu list the code tagged: `[recommend]`, `[fits mood]` / `[not for this mood]`, `[only if they ask]`, `[not now]`. Says "I can recommend the X" without ingredients; explains only when asked. Returns an action: recommend / explain / serve / ask / options / off_topic / nothing |
| `joke.md` | joke slot after serving, only with `--llm-jokes` | a fresh joke in the style the bandit picked |

S0, S3 and S5 have no instruction file on purpose (Julian's plan: S0 fixed, S3 without LLM - a drink from
the menu is poured at once, anything else goes to the S4 talk - and S5 hard-coded "Here you go, sir.").
The S1 hello ("Hi, welcome to Arthur's!" + transparency line + "How are you?") is fixed too: Julian found the
LLM greeting far too long (2026-12-10).
The safety text is fixed too and never goes through the LLM.

**The S4 talk** (`Arthur._s4_llm`): the code decides when it starts and ends (S2/S3 order, sad check-in,
S6 upsell, "something else", "another one") and which drinks the LLM may recommend or serve
(`_s4_lists`: driving / "no alcohol", at most two alcoholic suggestions per visit, drinks they said no to or
already had, their wishes, best mood fit first from `data/drinks.json` `mood_categories`). Every answer is
checked (`_s4_check`): the drink must be allowed, "serve" only after a real yes or an order, no other drink
names, a question at the end. Arthur adds the alcohol-free option himself. Any problem, or more than
`s4_max_turns` (6) turns: the scripted rules (`menu.recommend`) take that turn. `llm_s4 = False` in
`config.py` switches the talk off (rules only, e.g. for a comparison run).

**What the code checks on every LLM answer** (else the scripted line is used and a `fallback` is logged):
valid JSON within 3 s, the same drink names as the scripted line (S6/S7 may also name the drink the guest
had), no other menu drinks, the question kept, not too long, gestures only from the library. The S4 talk has
its own checks (above).

**Memory:** Gemini itself remembers nothing between calls. The visit's memory lives in the code
(`Visit` in `state_machine.py`) and goes into **every** call (S1, S2, the S4 talk, S6, S7, jokes):
up to two facts per guest turn from `understand.md` and from the S4 talk ("had a long day at work",
"loves ginger"), plus the wishes, the occasion (in S3 taken by the rules), the drinks they had and the ones
they said no to (`Arthur._memory_notes`), and the whole visit so far (`history_turns` = 40 lines).
So S6 and S7 know what was said in S1 and S4. Each new fact is logged as a `memory` event.
Nothing is kept after the visit.

## Which code files could the LLM replace?

| File | Decision | Why |
|---|---|---|
| `humour.py` | **Partly.** The bandit stays, the jokes can come from the LLM (`--llm-jokes`, `joke.md`); the fixed jokes stay as default and fallback | The bandit learns which style makes guests smile (study metric) and needs fixed styles. LLM jokes are less predictable, so they are opt-in |
| `lines.py` | **Stays as seed + fallback.** In S2/S6/S7 (and the calm S1 line) the LLM rewords it; in S4 the LLM writes its own lines | Without it: no offline mode and nothing to say when Gemini is slow (> 3 s) |
| `nlu.py` | **Replaced in S1/S6** by `understand.md`; S3, the S2 joke reaction and the S4 talk use the rules for safety / rude / goodbye / driving / "no" (the S4 LLM reads the rest itself) | The LLM can never talk Arthur out of the safety text, and a "no" is never a yes |
| `menu.py` + `data/drinks.json` | **Partly (since 2026-12-10).** In S4 the LLM picks the drink, but only from the list the code filtered; `menu.recommend` is the fallback and the offline choice | The golden rules (alcohol limit, always an alcohol-free option) stay in code, so the LLM cannot break them |
| `offscript.py` | **Stays** (the LLM gives the one-sentence answer) | Counts offscript / redirected / forced for the study |
| `moods.py`, `gestures.py` | **Stay** | Which humour is allowed per mood is the design we evaluate; gestures must come from the library |
| `state_machine.py` | **Stays** | Course rule: the state machine leads |
| `config.py`, `events.py`, `robot.py`, `perception.py`, `subtitles.py`, `expression.py` | **Stay** | Technical (Furhat, webcam, logs), nothing to phrase |
