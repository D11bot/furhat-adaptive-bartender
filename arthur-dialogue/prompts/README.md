# Arthur's instruction files (Gemini)

The state machine decides **what** happens (course rule: the script leads). These files tell Gemini **how**
to understand the guest and how to word Arthur's line. Edit them freely; `dialogue/llm.py` reads them on
every call, so a change takes effect on the next run. `{name}` is filled in by the code (listed in the
comment at the top of each file; that comment is not sent to Gemini).

| File | Used in | What it does |
|---|---|---|
| `persona.md` | every call (system instruction) | Arthur's role as a bartender, golden rules, allowed gestures |
| `greeting.md` | S1 | mood-based greeting from the seed welcome + question |
| `understand.md` | every guest turn (S2-S7) | intent, drink / category, wishes (taste / avoid / alcohol), "is the sentence complete?", facts to remember |
| `say.md` | S1, S2, S4, S6, S7 + turn-taking | words a scripted line; gets the memory, the last 12 turns, the drink facts from `data/drinks.json` and one state guide: |
| `S2_checkin.md` | S2 | show you listened (one detail of what they said) |
| `S4_recommend.md` | S4 (every recommendation, wherever it is offered) | explain why the drink fits and how it tastes, only from the facts |
| `S6_checkback.md` | S6 | how is it / recommend again, never push |
| `S7_farewell.md` | S7 | mood goodbye, may name one thing they told Arthur or the drink they had |
| `turn_taking.md` | any state | "A Mojito... or still deciding?" after an unfinished sentence or "hmm" |
| `joke.md` | joke slot after serving, only with `--llm-jokes` | a fresh joke in the style the bandit picked |

S0, S3 and S5 have no instruction file on purpose (Julian's plan: S0 and S3 fixed, S5 hard-coded
"Here you go, sir."). The safety text is fixed too and never goes through the LLM.

**What the code checks on every LLM answer** (else the scripted line is used and a `fallback` is logged):
valid JSON within 3 s, the same drink names as the scripted line (S6/S7 may also name the drink the guest
had), no other menu drinks, the question kept, not too long, gestures only from the library.

**Memory:** `understand.md` returns up to two facts per turn ("had a long day at work"). Together with the
wishes, the occasion, the drinks they had and the ones they said no to, they go into every later call
(`Arthur._memory_notes`). Nothing is kept after the visit.

## Which code files could the LLM replace?

| File | Decision | Why |
|---|---|---|
| `humour.py` | **Partly.** The bandit stays, the jokes can come from the LLM (`--llm-jokes`, `joke.md`); the fixed jokes stay as default and fallback | The bandit learns which style makes guests smile (study metric) and needs fixed styles. LLM jokes are less predictable, so they are opt-in |
| `lines.py` | **Stays as seed + fallback.** In S1/S2/S4/S6/S7 the LLM rewords it | Without it: no offline mode and nothing to say when Gemini is slow (> 3 s) |
| `nlu.py` | **Replaced in normal use** by `understand.md`; the rules stay as fallback and as the safety / rude guard | The LLM can never talk Arthur out of the safety text |
| `menu.py` + `data/drinks.json` | **Stays code.** The LLM only gets the facts to explain | The drink choice must follow the golden rules (alcohol limit, always an alcohol-free option) and the house picks |
| `offscript.py` | **Stays** (the LLM gives the one-sentence answer) | Counts offscript / redirected / forced for the study |
| `moods.py`, `gestures.py` | **Stay** | Which humour is allowed per mood is the design we evaluate; gestures must come from the library |
| `state_machine.py` | **Stays** | Course rule: the state machine leads |
| `config.py`, `events.py`, `robot.py`, `perception.py`, `subtitles.py`, `expression.py` | **Stay** | Technical (Furhat, webcam, logs), nothing to phrase |
