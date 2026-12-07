"""Connect Arthur's expression tracker to a five-state bartender dialogue.

I used fixed replies to try the interaction in the terminal. In the adaptive
condition, a confident expression can change the drink recommendation. In the
baseline, Arthur follows the same sequence with the default recommendation.
The session log records the dialogue state, the chosen strategy, the response
to the recommendation and any return to the script after an off-script question.

From the live directory, compare both conditions using the same simulated turns.
    python example_dialogue_integration.py --simulate
    python example_dialogue_integration.py --simulate --no-adaptive

To try the webcam tracker, type one guest reply per turn.
    python example_dialogue_integration.py --yunet models/face_detection_yunet_2023mar.onnx --hse models/enet_b0_8_best_afew.onnx --camera 0

The default log is session_example.csv. It can be read by analyze_session()
or supplied as a session log to study/study_analysis.py.
"""
from __future__ import annotations

import argparse
import time

from arthur_live import DEMO_CLASSES, EmotionState, SessionTrajectory, fuse

# Dialogue states in order
SCRIPT = ["greet", "ask_mood", "recommend", "small_talk", "goodbye"]

# The adaptive condition uses the expression estimate to select a drink recommendation.
LINES = {
    "greet":      {"any": "Welcome in! I'm Arthur. What can I get you tonight?"},
    "ask_mood":   {"any": "How's your day been?"},
    "recommend":  {"happy": "You look like you're in a good mood, so something fun: a passion fruit spritz?",
                   "sad": "Long day? I'd go for something warm and simple, a hot toddy.",
                   "angry": "Something strong and straightforward, then. An old fashioned?",
                   "surprise": "Didn't expect a robot bartender, did you? Let me surprise you again: an espresso martini.",
                   "neutral": "The house favourite is a gin and tonic. Shall I make you one?",
                   "any": "The house favourite is a gin and tonic. Shall I make you one?"},
    "small_talk": {"any": "While I mix that: anything nice planned for the weekend?"},
    "goodbye":    {"any": "Here you go. Enjoy, and come back soon!"},
}

# Strategy labels for the session log.
STRATEGY_FOR = {"happy": "light_joke", "sad": "comfort", "angry": "calm_direct", "surprise": "playful", "neutral": "plain"}

OFFSCRIPT_MAX_TURNS = 2     # Advance on the second consecutive off-script turn.


class ArthurDialogue:
    """Choose a scripted reply from the dialogue state and the available expression estimates."""

    def __init__(self, traj: SessionTrajectory, adaptive: bool = True):
        self.traj, self.adaptive = traj, adaptive
        self.i = 0                      # index into SCRIPT
        self.offscript_turns = 0        # how many turns in a row the user has been off-script
        self.done = False               # True once Arthur has said goodbye
        self._t = None                  # Use the same timestamp for each turn and its expression estimate.
        self.log("adaptive", adaptive)
        self.log("state", SCRIPT[self.i])

    @property
    def state(self):
        return SCRIPT[self.i]

    def log(self, kind, value):
        """Log each event with the timestamp of the current expression estimate."""
        self.traj.log_event(kind, value, t=self._t)

    def mood_for_dialogue(self, face: EmotionState, text_emotion: str | None = None) -> str | None:
        """Choose an expression label, a check-in ("ask"), or the default script (None)."""
        if not self.adaptive:
            return None                                  # The baseline uses the default script.
        if face.label == "no_face":
            return None                                  # Use the default script when no face is available.
        fused = fuse(face, text_emotion=text_emotion)    # Use the text estimate when the face label is unclear.
        if fused.ask:
            return "ask"                                 # Ask the guest when fusion returns a check-in.
        return fused.label if fused.label in DEMO_CLASSES else None

    @staticmethod
    def is_offscript(user_text: str) -> bool:
        """Treat a question as off-script when its text does not contain "drink"."""
        return user_text.strip().endswith("?") and "drink" not in user_text.lower()

    def step(self, user_text: str, face: EmotionState, llm_text_emotion: str | None = None) -> str:
        """Choose Arthur's next line from the guest's words and the current tracker state."""
        self._t = face.t or None
        mood = self.mood_for_dialogue(face, llm_text_emotion)

        if self.is_offscript(user_text):
            self.offscript_turns += 1
            self.log("offscript", f"{self.state}:{self.offscript_turns}")
            if self.offscript_turns < OFFSCRIPT_MAX_TURNS:
                # Follow the brief reply with the current scripted line.
                answer = llm_stub(f"Answer in one short sentence, then return to '{self.state}': {user_text}")
                return answer + " " + self.line(mood)
            # After the second off-script turn, advance and deliver the next line.
            self.log("redirected", f"{self.state}->{self.next_state()}")
            self.offscript_turns = 0
            self.advance()
            return "Anyway! " + self.scripted_turn("", mood)

        self.offscript_turns = 0
        return self.scripted_turn(user_text, mood)

    def scripted_turn(self, user_text: str, mood) -> str:
        """Record the events for the current turn and advance to the next state."""
        if self.state == "ask_mood" and mood == "ask":
            self.log("strategy", "ask_mood")          # Record the check-in as a strategy.
        if self.state == "recommend":
            # The guest's next scripted reply determines the acceptance label.
            self.log("strategy", STRATEGY_FOR.get(mood, "plain") if mood not in (None, "ask") else "plain")
        if self.state == "small_talk":
            accepted = user_text.strip().lower().startswith(("yes", "sure", "ok", "sounds good", "please"))
            self.log("recommendation", "accepted" if accepted else "declined")
        line = self.line(mood)
        if self.state == "goodbye":
            self.done = True
        self.advance()
        return line

    def line(self, mood):
        options = LINES[self.state]
        return options[mood] if mood in options else options["any"]

    def next_state(self):
        return SCRIPT[min(self.i + 1, len(SCRIPT) - 1)]

    def advance(self):
        if self.i < len(SCRIPT) - 1:
            self.i += 1
            self.log("state", self.state)


def llm_stub(prompt: str) -> str:
    """Return a fixed reply for the off-script example."""
    return "(LLM) Good question, short answer: yes."


# Simulated session
def simulated_states():
    """Generate missing, unclear and confident tracker states for the scripted session."""
    t0 = time.monotonic()
    seq = [("no_face", "no_face", 0.0), ("unclear", "sad", 0.4), ("sad", "sad", 1.6), ("sad", "sad", 1.9),
           ("unclear", "neutral", 0.3), ("happy", "happy", 2.2), ("happy", "happy", 2.5)]
    for k, (label, raw, margin) in enumerate(seq):
        yield EmotionState(label=label, raw_label=raw, margin=margin, n_frames=16, t=t0 + 3.0 * (k + 1))


SIMULATED_USER = ["Hi there.", "Is this place always this quiet?", "Do you have wifi?", "Sure, sounds good.",
                  "Not much, just resting.", "Thanks, bye!"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--simulate", action="store_true", help="run scripted user turns with simulated tracker states")
    ap.add_argument("--no-adaptive", action="store_true", help="the non-adaptive condition of the user study")
    ap.add_argument("--yunet"); ap.add_argument("--hse"); ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--log", default="session_example.csv")
    args = ap.parse_args()

    traj = SessionTrajectory(args.log)
    arthur = ArthurDialogue(traj, adaptive=not args.no_adaptive)

    if args.simulate:
        states = simulated_states()
        for user_text in SIMULATED_USER:
            face = next(states)
            traj.push(face)
            print(f"[face: {face.label:8s} margin {face.margin:.1f}]  user: {user_text}")
            print(f"{'':30s}Arthur ({arthur.state}): {arthur.step(user_text, face)}")
            if arthur.done:
                break
    else:
        import cv2
        from arthur_live import EmotionTracker
        tracker = EmotionTracker(args.yunet, args.hse)
        cap = cv2.VideoCapture(args.camera)
        print("Type a guest reply after each set of webcam frames. Press Enter on an empty line to quit.")
        while True:
            for _ in range(16):                      # Sample 16 webcam frames before reading the next reply.
                ok, frame = cap.read()
                if ok:
                    traj.push(tracker.update(frame))
            user_text = input("user: ").strip()
            if not user_text:
                break
            print(f"[face: {tracker.state.label} margin {tracker.state.margin:.1f}]")
            print(f"Arthur ({arthur.state}): {arthur.step(user_text, tracker.state)}")
        cap.release()

    print("\nmood line for the LLM prompt:", traj.summary())
    traj.close()
    print(f"log written to {args.log}  (events: {len(traj.events)})")


if __name__ == "__main__":
    main()
