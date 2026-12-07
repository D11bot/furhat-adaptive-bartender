"""
example_dialogue_integration.py: a small example of how the dialogue side plugs into arthur_live.py.

This is NOT the real Furhat dialogue. The LLM and Furhat are stubs that print to the terminal. I wrote it so that
the dialogue team can see the whole loop in one file, run it without any model files, and copy the parts they need:

  1. the three kinds of face state  -> confident label / "unclear" / "no_face", and what Arthur does with each
  2. the adaptive switch            -> adaptive=False means the same script and menu, and the face is ignored
  3. the off-script rule            -> the LLM answers briefly, Arthur steers back within two turns, then forces the transition
  4. the event log                  -> traj.log_event(kind, value) for state / strategy / recommendation / offscript / redirected
  5. the LLM prompt                 -> traj.summary() gives one line about the mood so far; fuse() combines face and text affect

Run without a camera (fake face states, scripted user turns):
    python example_dialogue_integration.py --simulate
    python example_dialogue_integration.py --simulate --no-adaptive
Run with the real tracker (you type the user's turns, the webcam gives the face):
    python example_dialogue_integration.py --yunet face_detection_yunet_2023mar.onnx --hse enet_b0_8_best_afew.onnx --camera 0
Both write session_example.csv, which study/study_analysis.py and arthur_live.analyze_session() can read.
"""
from __future__ import annotations

import argparse
import time

from arthur_live import DEMO_CLASSES, EmotionState, SessionTrajectory, fuse

# ---------------- the script: Arthur's states in order ----------------
SCRIPT = ["greet", "ask_mood", "recommend", "small_talk", "goodbye"]

# What Arthur says in each state. In the real system the LLM writes the words; the state machine only decides
# which state we are in. For the adaptive version I pick a different line per confident mood.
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

# The humour / comfort strategy I log for each confident mood. The user study compares these afterwards.
STRATEGY_FOR = {"happy": "light_joke", "sad": "comfort", "angry": "calm_direct", "surprise": "playful", "neutral": "plain"}

OFFSCRIPT_MAX_TURNS = 2     # I let the user stay off-script for at most two turns, then I force the next state.


class ArthurDialogue:
    """I hold the state machine of the demo, with the three-state face handling and the off-script rule."""

    def __init__(self, traj: SessionTrajectory, adaptive: bool = True):
        self.traj, self.adaptive = traj, adaptive
        self.i = 0                      # index into SCRIPT
        self.offscript_turns = 0        # how many turns in a row the user has been off-script
        self.done = False               # True once Arthur has said goodbye
        self._t = None                  # the clock of the current turn (the face state's time), so the log lines up
        self.log("adaptive", adaptive)
        self.log("state", SCRIPT[self.i])

    @property
    def state(self):
        return SCRIPT[self.i]

    def log(self, kind, value):
        """4. One line per event. I pass the face state's time so the events and the emotion rows share one clock."""
        self.traj.log_event(kind, value, t=self._t)

    # ---- 1. the three kinds of face state ----
    def mood_for_dialogue(self, face: EmotionState, text_emotion: str | None = None) -> str | None:
        """I return a confident mood label, "ask" when Arthur should ask instead of guessing, or None when he should not adapt."""
        if not self.adaptive:
            return None                                  # 2. adaptive switch off: I ignore the face completely
        if face.label == "no_face":
            return None                                  # no face: neutral small talk, nothing mood-specific
        fused = fuse(face, text_emotion=text_emotion)    # face when confident, text when the face is unclear
        if fused.ask:
            return "ask"                                 # unclear or a clear conflict: Arthur asks instead of guessing
        return fused.label if fused.label in DEMO_CLASSES else None

    # ---- 3. the off-script rule ----
    @staticmethod
    def is_offscript(user_text: str) -> bool:
        """The real system asks the LLM whether the turn belongs to the script. Here I use a toy rule."""
        return user_text.strip().endswith("?") and "drink" not in user_text.lower()

    def step(self, user_text: str, face: EmotionState, llm_text_emotion: str | None = None) -> str:
        """One dialogue turn: I take the user's words and the current face state, and I return Arthur's line."""
        self._t = face.t or None
        mood = self.mood_for_dialogue(face, llm_text_emotion)

        if self.is_offscript(user_text):
            self.offscript_turns += 1
            self.log("offscript", f"{self.state}:{self.offscript_turns}")
            if self.offscript_turns < OFFSCRIPT_MAX_TURNS:
                # I let the LLM answer briefly, then I repeat the current scripted line to steer back.
                answer = llm_stub(f"Answer in one short sentence, then return to '{self.state}': {user_text}")
                return answer + " " + self.line(mood)
            # Two off-script turns in a row: I force the transition and I deliver the next state's line.
            self.log("redirected", f"{self.state}->{self.next_state()}")
            self.offscript_turns = 0
            self.advance()
            return "Anyway! " + self.scripted_turn("", mood)

        self.offscript_turns = 0
        return self.scripted_turn(user_text, mood)

    def scripted_turn(self, user_text: str, mood) -> str:
        """I handle one on-script turn in the current state: log what matters, say the line, move on."""
        if self.state == "ask_mood" and mood == "ask":
            self.log("strategy", "ask_mood")          # the face was unclear: the question itself is the strategy
        if self.state == "recommend":
            # I log which humour / comfort strategy I used; the next user turn tells me if the drink was accepted.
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
    """I stand in for Gemini. The real call goes here; the prompt should include traj.summary()."""
    return "(LLM) Good question, short answer: yes."


# ---------------- a simulated session: no camera, no model files ----------------
def simulated_states():
    """I fake what EmotionTracker.update() would return over the turns: no face, then unclear, then confident sad."""
    t0 = time.monotonic()
    seq = [("no_face", "no_face", 0.0), ("unclear", "sad", 0.4), ("sad", "sad", 1.6), ("sad", "sad", 1.9),
           ("unclear", "neutral", 0.3), ("happy", "happy", 2.2), ("happy", "happy", 2.5)]
    for k, (label, raw, margin) in enumerate(seq):
        yield EmotionState(label=label, raw_label=raw, margin=margin, n_frames=16, t=t0 + 3.0 * (k + 1))


SIMULATED_USER = ["Hi there.", "Is this place always this quiet?", "Do you have wifi?", "Sure, sounds good.",
                  "Not much, just resting.", "Thanks, bye!"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--simulate", action="store_true", help="no camera: I use fake face states and scripted user turns")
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
        print("Type the user's turns; empty line quits. The webcam runs in the background.")
        while True:
            for _ in range(16):                      # I read about two seconds of frames before each turn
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
