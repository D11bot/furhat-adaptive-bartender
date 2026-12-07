# furhat-adaptive-bartender
Arthur is a virtual Furhat bartender designed to adapt its conversation and drink recommendations to a guest's speech and facial expressions.

## Layout

| Folder | Who | What |
|---|---|---|
| `arthur-expression/` | Dan | facial expression module (`live/arthur_live.py`), experiments, study analysis |
| `arthur-dialogue/` | Julian | dialogue manager: state machine S0–S7 after the dialogue script, Furhat, Gemini |

The dialogue uses Dan's module as it is (`EmotionTracker` in a background thread, `SessionTrajectory`
for the log), nothing in `arthur-expression/` is changed. See `arthur-dialogue/README.md`.

Quick start (VS Code: F5 and pick a config from `.vscode/launch.json`):

```bash
pip install -r arthur-expression/live/requirements.txt -r arthur-dialogue/requirements.txt
cd arthur-dialogue
python run_arthur.py --simulate                 # face from the keyboard
python run_arthur.py --simulate --camera 0      # Dan's webcam tracker (model files in arthur-expression/live/models/)
```
