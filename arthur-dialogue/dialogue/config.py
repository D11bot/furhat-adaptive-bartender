"""All tunable numbers in one place, so the study setup is easy to check."""
from dataclasses import dataclass


@dataclass
class Config:
    # Study switch (Dan's point 3): False = baseline, same script and menu, face ignored.
    adaptive: bool = True

    # S0 Wait
    idle_gesture_every_s: float = 20.0       # change the idle expression roughly this often
    idle_gesture_jitter_s: float = 4.0       # +/- random jitter so it does not look mechanical
    voice_no_face_cooldown_s: float = 12.0   # do not repeat "step into the frame" more often than this
    face_confirm_s: float = 0.5              # face must be seen this long before Arthur greets

    # S1 Greeting
    mood_wait_s: float = 2.0                 # wait up to this long for a confident label (module averages over 2 s)

    # Global handlers
    customer_left_s: float = 5.0             # no face for this long -> short goodbye, back to S0
    silence_s: float = 8.0                   # silence timeout per listening turn
    think_silence_s: float = 10.0            # S3/S4: choosing a drink takes longer, so wait longer before nudging
    end_speech_s: float = 1.6                # pause that ends an utterance (was 1.0: "I'd like ... a Mojito" got cut)
    continue_s: float = 3.0                  # after an unfinished sentence, wait this long for the rest
    offscript_max_turns: int = 2             # steer back within two turns, then force the transition
    after_farewell_max_s: float = 30.0       # after the goodbye, wait at most this long for the customer to go

    # S5-S6
    drink_pause_s: float = 4.0               # short pause after serving before the check-back
    max_drinks: int = 3                      # study budget: three tokens per participant
    max_jokes: int = 4                       # joke slots per visit
    joke_smile_window_s: float = 5.0         # bandit reward: smile within 5 s

    # LLM
    llm_timeout_s: float = 3.0               # no answer in time -> scripted seed line
    llm_enabled: bool = True
    llm_rephrase: bool = True                # let the LLM reword scripted lines (seed = fallback)
    llm_states: tuple = ("S1", "S2", "S6", "S7")   # LLM rewords the scripted lines here; S0/S3 fixed, S5 hard-coded
    llm_s4: bool = True                      # S4: the LLM runs the recommendation talk and picks the drink (filtered list)
    s4_max_turns: int = 6                    # LLM turns per S4 talk, then the scripted three options
    llm_understand_states: tuple = ("S2", "S4", "S6")    # S3: rules only (a menu drink is poured, the rest -> S4)
    llm_jokes: bool = False                  # joke slot: LLM writes the joke in the bandit's style (fixed jokes = fallback)
    history_turns: int = 40                  # lines of this visit the LLM sees: the whole visit (was 12: S2 fell out by S7)
