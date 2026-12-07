# Arthur – dialogue manager

The dialogue side of *Arthur the intelligent bartender* (virtual Furhat, software only).
It follows `Arthur_Dialogue_Script.pdf`: **the script leads, the LLM only phrases.**

| Status | |
|---|---|
| S0 Wait | done: idle expression every ~20 s, voice-without-face prompt, face → S1 |
| S1 Greeting | done: mood-based greeting (joke / casual / calm / short), transparency line, angry skips to S3 |
| Customer leaves (global) | done: no face for 5 s → goodbye → S0 |
| LLM phrasing | done for S1 (Gemini, JSON, 3 s timeout, seed fallback) |
| Off-script tracker | done (offscript / redirected / forced + redirection rate); wired into S2+ next |
| S2–S7, other global handlers | next iteration |

## Run

```bash
pip install -r requirements.txt
python -m pytest -q                              # 41 tests, no camera / robot / key needed
python run_arthur.py --simulate                  # console only
python run_arthur.py --furhat 127.0.0.1          # virtual Furhat (Realtime API enabled), add --ssml for mood speech rate
python run_arthur.py --simulate --adaptive off   # baseline condition for the study
set GEMINI_API_KEY=...  &&  python run_arthur.py --simulate --llm gemini
```

**VS Code:** open the repo folder, pick a Python interpreter with the requirements installed, then
F5 → "Arthur: Simulation" / "Arthur: virtual Furhat" (breakpoints work), tests in the Testing tab.
For Gemini copy `.env.example` to `.env` and add the key.

Until the webcam module is wired in, the face comes from the keyboard:
`/face happy|neutral|surprise|sad|angry|unclear|none`, `/voice` (someone talks off-camera), `/quit`.

## How the three requests from the expression module are handled

1. **Three outputs.** `happy/neutral/surprise/sad/angry` change the talk. `unclear` → neutral lines and Arthur asks
   ("How's your day going?"). `no_face` → normal small talk. S1 waits up to 2 s (the module's window) for a
   confident label before deciding.
2. **Off-script.** `dialogue/offscript.py`: brief answer + the step's question; back on script → `redirected`,
   still off after two turns → scripted options, `forced`. `redirection_rate()` gives the report metric.
3. **Adaptive switch + one log line per event.** `--adaptive off` = same script and menu, face ignored
   (neutral lines, Smile + Nod only, no check-in skip). Every event is one JSON line in `logs/<session>.jsonl`
   and is forwarded to `SessionTrajectory.log_event(kind, value)` if that object is passed to `EventLog`.

## Gestures

Furhat has 19 built-in gestures: BigSmile, Blink, BrowFrown, BrowRaise, CloseEyes, ExpressAnger, ExpressDisgust,
ExpressFear, ExpressSad, GazeAway, Nod, Oh, OpenEyes, Roll, Shake, Smile, Surprise, Thoughtful, Wink.
Arthur uses the 12 from the script and never mirrors anger. How often and how strongly he uses them depends on
the mood (`dialogue/gestures.py`):

| Mood | Gesture chance per turn | Gestures | Mirroring |
|---|---|---|---|
| happy | 80 %, full | Smile, BigSmile, Nod, Wink | BigSmile |
| neutral | 50 %, medium | Smile, Nod, Thoughtful | – |
| surprised | 60 % | BrowRaise, Oh, Smile | Surprise → Smile |
| sad | 30 %, subtle, slow | slow Nod, CloseEyes, GazeAway | concern: subtle ExpressSad |
| angry | 15 % | slow Nod only, no smile | never |
| baseline | 50 % | Smile, Nod | – |

S0 idle pool: Blink, Smile, Thoughtful, BrowRaise, GazeAway, Roll, Nod, Oh (never the same twice in a row).

## Layout

```
dialogue/config.py        all timings and thresholds, adaptive switch
dialogue/moods.py         module labels, mood policy table
dialogue/gestures.py      Furhat gestures, per-mood styles, idle pool
dialogue/lines.py         seed lines from the script
dialogue/state_machine.py S0–S7 (S0, S1 done)
dialogue/llm.py           Gemini phraser
dialogue/offscript.py     off-script tracker, redirection rate
dialogue/events.py        JSONL event log (+ SessionTrajectory forwarding)
dialogue/robot.py         FurhatRobot / ConsoleRobot
dialogue/perception.py    face sources (keyboard, timeline, hook for the live module)
run_arthur.py             entry point
```
