# Arthur, the adaptive bartender

Arthur is our virtual Furhat bartender for the *Intelligent Interactive Systems* course at Uppsala University. Our group is exploring how Arthur can use a guest's words and facial expressions to guide the conversation and suggest a drink.

The facial expression module supplies a webcam estimate for the dialogue. Arthur can use the estimate to choose a response or ask the guest how they feel. The [module guide](arthur-expression/README.md) explains the five expressions, the webcam test and how to run the demo.

## Layout

| Folder | Who | What |
|---|---|---|
| `arthur-expression/` | Dan | facial expression module (`live/arthur_live.py`), experiments, study analysis |
| `arthur-dialogue/` | Julian, Chu | dialogue manager: state machine S0–S7 after the dialogue script, Furhat, Gemini, drink list |
| `mood-reco/` | Helmut | mood recognition experiments: DINOv3 with attentive pooling on AffectNet, mood per webcam frame (InsightFace alignment), dataset converters to the YOLO layout |

The dialogue uses Dan's module as it is (`EmotionTracker` in a background thread, `SessionTrajectory`
for the log), nothing in `arthur-expression/` is changed. See the [dialogue guide](arthur-dialogue/README.md).

Quick start (VS Code: F5 and pick a config from `.vscode/launch.json`).
PyCharm: open the repo folder as a project and pick the same configs from the run dropdown at the top right (they come from `.run/`). From a terminal:

```bash
pip install -r arthur-expression/live/requirements.txt -r arthur-dialogue/requirements.txt
python arthur-expression/live/get_models.py          # webcam model files into arthur-expression/live/models/
cd arthur-dialogue
python run_arthur.py --simulate                      # face from the keyboard
python run_arthur.py --simulate --camera 0           # Dan's webcam tracker
python run_arthur.py --furhat 127.0.0.1 --camera 0   # virtual Furhat (Realtime API on) + webcam
```
