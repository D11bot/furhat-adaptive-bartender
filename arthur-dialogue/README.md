# Arthur – dialogue manager

The dialogue side of *Arthur the intelligent bartender* (virtual Furhat, software only).
It follows `Arthur_Dialogue_Script.pdf`: **the script leads, the LLM only phrases.**

Lives next to Dan's `../arthur-expression/` and uses his `arthur_live.py` unchanged:
`EmotionTracker` runs in a background thread on the webcam (`--camera 0`), every new `EmotionState`
goes into his `SessionTrajectory`, and every dialogue event is written there too. So
`logs/<session>.csv` is directly readable by `arthur-expression/study/study_analysis.py`
(redirection rate, strategies, mood change). `logs/<session>.jsonl` has the full details.

| Status | |
|---|---|
| S0 Wait | never just standing there: every ~6 s a look around (left, right, door, counter, …) or an idle gesture; with nobody in view a short whistled tune every ~25 s (`--no-whistle`); voice-without-face prompt; face → S1 |
| S1 Greeting | short fixed hello + transparency line, then "How are you?". The mood is set only after the answer: the face right after it (up to 2 s), fused with the words. Sad / angry → one calm line + the order question (S2 skipped). An order in the answer is handled at once, no answer → the order question |
| S2 Joke loop | happy / neutral / surprise / unsure: a few words on their answer ("Congratulations!", the LLM may add a detail), one joke in a style the bandit picks, up to 5 s for the reaction (smile, laugh, "good one" = landed), then "I'll be here all night." / "Tough crowd." + the order question. `s2_max_jokes` in `config.py`: 2 = one more if it landed, 0 = no joke |
| S3 Order / S4 Recommend | S3 without LLM: a drink from the menu is poured at once. Everything else (a kind of drink, a drink we don't have, wishes, "what do you have?", "surprise me") goes to the S4 talk: Gemini leads it over several turns and picks the drink from the list the code filtered (mood fit from `data/drinks.json` `mood_categories`), "I can recommend the X", ingredients only when asked. Offline / fallback: scripted rules (closest match, mood + profile recommendation, decline twice) |
| S5 Serve | "Here you go, sir." + a tip, gestures; joke slot only if no joke was told yet this visit (Thompson-sampling bandit, reward = smile within 5 s) |
| S6 Check-back | upsell only on a positive signal, water for sad, "anything else?" for angry |
| S7 Farewell | mood goodbye, "you look lighter" if the mood improved, logs `script_complete` |
| Global handlers | silence, unclear speech, off-topic (offscript / redirected / forced), rude, safety (fixed text), goodbye, mood correction, driving |
| Golden rules | max. two alcoholic suggestion turns, always a non-alcoholic option, driving → only non-alcoholic |
| LLM | Gemini (default `gemini-3.5-flash-lite`) understands the answer to "How are you?" (S1) and the turns in S6, words the calm S1 line for sad / angry guests, the S2 acknowledgement, S6, S7 and the turn-taking question, and runs the S4 talk (also the S6 upsell and "something else"), with the drink facts and what the guest said this visit; S0, the S1 hello, the S2 joke reaction, S3 and S5 stay fixed. Instructions in `prompts/` (see `prompts/README.md`). Offline rules + scripted lines as fallback |

Drinks, house picks (beer → Franziskaner Weissbier, liquor → Hennessy, cocktail → Mojito, vodka → Moscow Mule) and mood roles live in `data/drinks.json` – edit that file, not the code.

Not yet: name handling, "neutral face looks surprised" reaction.

## Run

```bash
pip install -r requirements.txt -r ../arthur-expression/live/requirements.txt
python -m pytest -q                                    # 230 tests, no camera / robot / key needed
python run_arthur.py --simulate                        # console, face from the keyboard
python run_arthur.py --simulate --camera 0             # console + Dan's webcam tracker
python run_arthur.py --furhat 127.0.0.1 --camera 0     # virtual Furhat (Realtime API on) + webcam window + always-on-top subtitle window (--no-preview / --no-subtitles); --ssml for mood speech rate
python run_arthur.py --simulate --adaptive off         # baseline condition for the study
python run_arthur.py --simulate --llm off                # without Gemini (default: on if .env has a key)
python run_arthur.py --furhat 127.0.0.1 --no-whistle    # S0 without the whistle (--idle-every 10 = calmer idle)
python -m dialogue.sounds                              # writes the three whistle tunes as WAV files to listen to
```

**Arthur does not hear you?** Each `silence` event in `logs/<session>.jsonl` carries Furhat's reason (`cause`:
`silence_timeout` = no voice reached Furhat, `failure` = speech recognition failed, `robot_speak` = Furhat thought it
was speaking). After three listens without any voice the terminal says so and Arthur resets Furhat's audio once.
Then check the microphone in the Windows sound settings and in the Furhat web interface. The S0 whistle is closed
before every line and listen, and Furhat does not listen while it plays (`--no-whistle` to rule it out).

Model files for the webcam: `face_detection_yunet_2023mar.onnx` and `enet_b0_8_best_afew.onnx` in
`../arthur-expression/live/models/` (or pass `--yunet` / `--hse`). They are git-ignored; Dan's
`python ../arthur-expression/live/get_models.py` downloads them.

**VS Code:** open the repo root, pick a Python interpreter with the requirements installed, then
F5 → "Arthur: Simulation", "… + webcam", "Arthur: virtual Furhat + webcam" (breakpoints work);
tests in the Testing tab.

**Gemini:** `pip install -U google-genai`, copy `.env.example` to `.env` and put your key from
https://aistudio.google.com/apikey there. At start Arthur prints `[LLM: Gemini ..., test call 0.8 s]`.
`--llm-jokes` lets Gemini write the joke after serving (style still picked by the bandit).

Without `--camera` the face comes from the keyboard:
`/face happy|neutral|surprise|sad|angry|unclear|none`, `/voice` (someone talks off-camera), `/quit`.

## How the three requests from the expression module are handled

1. **Three outputs.** Every guest is asked "How are you?" first. After the answer S1 waits up to 2 s (the
   module's window) for a confident label, then fuses face and words: `happy/neutral/surprise/sad/angry` change
   the talk, `unclear` / `no_face` → the words decide (neutral if they say nothing clear).
2. **Off-script.** `dialogue/offscript.py`: brief answer + the step's question. `offscript` once per excursion,
   back on script within two turns → `redirected`, still off after two turns → scripted options, `forced`.
   Same formula as `study_analysis.py`: redirection rate = redirected / offscript (target ≥ 80 %).
3. **Adaptive switch + one log line per event.** `--adaptive off` = same script and menu, face ignored
   (neutral lines, Smile + Nod only, no check-in skip). Every event is one line in Dan's
   `SessionTrajectory` CSV (`kind=value`) and one JSON line in `logs/<session>.jsonl`.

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

S0 (waiting): every ~6 s either a look (left, right, door, counter, ceiling, ahead) or an idle gesture from Blink,
Smile, Thoughtful, BrowRaise, GazeAway, Roll, Nod, Oh (never the same twice in a row). With nobody in view Arthur
whistles one of three short tunes every ~25 s (first after ~10 s): synthesised in `dialogue/sounds.py`, streamed
through the Realtime API (`request.speak.audio`), mouth rounded while it plays (`MOUTH_PUCKER`, untested on the
virtual Furhat). His own whistle is never taken for a guest's voice, and a guest walking in stops it.

## Layout

```
dialogue/config.py        all timings and thresholds, adaptive switch
dialogue/moods.py         module labels, mood policy table
dialogue/gestures.py      Furhat gestures, per-mood styles, idle pool + looks
dialogue/sounds.py        S0 whistle tunes (synthesised, no files needed)
dialogue/lines.py         seed lines from the script
dialogue/state_machine.py S0–S7, global handlers, mood fusion, S2 joke loop + S5 joke slot
dialogue/menu.py          the 11 drinks, closest match, recommendation
dialogue/nlu.py           rule-based understanding (offline fallback for Gemini)
dialogue/humour.py        humour library + Thompson-sampling bandit
dialogue/llm.py           Gemini phraser
dialogue/offscript.py     off-script tracker, redirection rate
dialogue/events.py        JSONL event log (+ SessionTrajectory forwarding)
dialogue/robot.py         FurhatRobot / ConsoleRobot
dialogue/perception.py    face sources: Dan's webcam tracker (thread), keyboard, timeline (tests)
dialogue/expression.py    imports ../arthur-expression/live/arthur_live.py without changing it
run_arthur.py             entry point
```
