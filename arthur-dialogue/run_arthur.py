"""Run Arthur.

  python run_arthur.py --simulate                          # console only, face from the keyboard
  python run_arthur.py --simulate --camera 0               # console + Dan's webcam tracker
  python run_arthur.py --furhat 127.0.0.1 --camera 0       # virtual Furhat + webcam window + subtitle window
  options: --adaptive off (baseline)   --llm auto|gemini|off [--llm-rephrase off] [--llm-jokes]   --ssml
           --voice NAME   --log-dir logs   --idle-every 6   --no-whistle

Gemini: put GEMINI_API_KEY=... into arthur-dialogue/.env (see .env.example). With --llm auto (default) Arthur
uses Gemini when that key is there and google-genai is installed, otherwise the offline rules.

Logs: logs/<session>.csv (Dan's SessionTrajectory format, read by
arthur-expression/study/study_analysis.py) and logs/<session>.jsonl (all details).

Keyboard (always): anything you type is what the customer says.
  /face happy | neutral | surprise | sad | angry | unclear | none     (only without --camera)
  /voice        someone talks off-camera (S0, console only)
  /quit
"""
import argparse
import os
import queue
import sys
import threading
import time


from dialogue.config import Config
from dialogue.events import EventLog
from dialogue.expression import DEFAULT_HSE, DEFAULT_YUNET, try_arthur_live
from dialogue.perception import ManualPerception, WebcamPerception
from dialogue.robot import ConsoleRobot, FurhatRobot
from dialogue.state_machine import Arthur


def load_env(path=os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")):
    """Read KEY=VALUE lines from arthur-dialogue/.env (no extra package needed). Real env vars win."""
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8-sig") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key, value = key.strip(), value.strip().strip('"').strip("'")
            if key and value and key not in os.environ:
                os.environ[key] = value


def make_phraser(choice):
    """--llm auto|gemini|off -> GeminiPhraser or None, with a one-line status in the terminal."""
    if choice == "off":
        print("  [LLM off: offline rules and scripted lines]")
        return None
    if not os.environ.get("GEMINI_API_KEY"):
        print("  [LLM off: no GEMINI_API_KEY in arthur-dialogue/.env]" if choice == "auto" else
              "  [--llm gemini needs GEMINI_API_KEY in arthur-dialogue/.env; running without LLM]")
        return None
    try:
        from dialogue.llm import GeminiPhraser
        phraser = GeminiPhraser()
    except ImportError:
        print("  [LLM off: pip install google-genai]")
        return None
    ok, seconds, error = phraser.ping()
    if ok:
        print(f"  [LLM: Gemini {phraser.last_model}, test call {seconds:.1f} s"
              + (" - slow, many lines will fall back to the script" if seconds > 2.5 else "") + "]")
    else:
        print(f"  [LLM test call failed ({error}); Arthur still tries every turn and falls back to the script]")
    return phraser


def keyboard(perception, robot, utterances, stop, live, traj, camera_on):
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        if line == "/quit":
            stop.set()
            return
        if line.startswith("/face"):
            if camera_on:
                print("  [the webcam decides the face; /face is ignored with --camera]")
                continue
            label = (line.split(maxsplit=1) + ["none"])[1]
            perception.set("no_face" if label == "none" else label)
            label = perception.read().label
            print(f"  [face: {label}]")
            if traj is not None:   # fake emotion row, so the CSV looks like a webcam session
                traj.push(live.EmotionState(label=label, raw_label=label, margin=2.0, n_frames=16, t=time.monotonic()))
        elif line == "/voice":
            robot.inject_voice()
        else:
            utterances.put(line)
            robot.inject_voice()


def main(argv=None):
    ap = argparse.ArgumentParser(description="Arthur the bartender")
    ap.add_argument("--simulate", action="store_true", help="console instead of Furhat (default if --furhat is not given)")
    ap.add_argument("--furhat", metavar="HOST", help="virtual/real Furhat with the Realtime API, e.g. 127.0.0.1")
    ap.add_argument("--auth-key")
    ap.add_argument("--voice", help="Furhat voice name (default: any male en-US voice, so Arthur never speaks Swedish)")
    ap.add_argument("--ssml", action="store_true", help="speech rate by mood via SSML (voice must support it)")
    ap.add_argument("--camera", type=int, help="webcam index for Dan's tracker (Windows: try 1 if 0 fails)")
    ap.add_argument("--no-preview", action="store_true", help="with --camera: no live webcam window")
    ap.add_argument("--no-mirror", action="store_true", help="show the webcam window unmirrored")
    ap.add_argument("--no-subtitles", action="store_true",
                    help="with --furhat: no subtitle window (the transcript goes into the webcam window instead)")
    ap.add_argument("--yunet", default=str(DEFAULT_YUNET))
    ap.add_argument("--hse", default=str(DEFAULT_HSE))
    ap.add_argument("--tau", type=float, default=1.0)
    ap.add_argument("--adaptive", choices=["on", "off"], default="on")
    ap.add_argument("--llm", choices=["auto", "off", "gemini"], default="auto",
                    help="auto (default): Gemini if GEMINI_API_KEY is in .env, else offline rules")
    ap.add_argument("--llm-rephrase", choices=["on", "off"], default="on",
                    help="LLM words the lines in S1, S2, S4, S6, S7 (off = only greeting + understanding)")
    ap.add_argument("--llm-jokes", action="store_true",
                    help="joke slot: the LLM writes the joke in the style the bandit picked (fixed jokes = fallback)")
    ap.add_argument("--log-dir", default="logs")
    ap.add_argument("--idle-every", type=float, help="S0: an idle action about every N seconds (default 6)")
    ap.add_argument("--no-whistle", action="store_true", help="S0: no whistling while nobody is there")
    ap.add_argument("--verbose", action="store_true", help="print every gesture and every log event")
    args = ap.parse_args(argv)
    load_env()

    cfg = Config(adaptive=args.adaptive == "on", whistle=not args.no_whistle,
                 llm_rephrase=args.llm_rephrase == "on", llm_jokes=args.llm_jokes)
    if args.idle_every:
        cfg.idle_gesture_every_s = args.idle_every
    log = EventLog(adaptive=cfg.adaptive, log_dir=args.log_dir, echo=args.verbose)

    live = try_arthur_live()
    traj = None
    if live is not None:
        traj = live.SessionTrajectory(log_path=f"{args.log_dir}/{log.session_id}.csv")
        log.trajectory = traj
    else:
        print("  [arthur_live not importable (pip install -r ../arthur-expression/live/requirements.txt); JSONL log only]")
    log.log_event("adaptive", cfg.adaptive)

    utterances: "queue.Queue[str]" = queue.Queue()
    stop = threading.Event()

    def listen(timeout):
        try:
            return utterances.get(timeout=timeout)
        except queue.Empty:
            return ""

    subtitles = None
    if args.furhat and not args.no_subtitles:     # always-on-top window to put under Furhat's face
        try:
            from dialogue.subtitles import SubtitleWindow
            subtitles = SubtitleWindow()
        except Exception as e:                    # e.g. OpenCV not installed
            print(f"  [subtitle window off: {e}]")

    if args.camera is not None:
        perception = WebcamPerception(args.yunet, args.hse, camera=args.camera, tau=args.tau, trajectory=traj,
                                      preview=not args.no_preview, mirror=not args.no_mirror, subtitles=subtitles)
    else:
        perception = ManualPerception("no_face")

    if args.furhat:
        robot = FurhatRobot(args.furhat, args.auth_key, voice=args.voice, ssml=args.ssml)
        robot.inject_voice = lambda: None      # Furhat hears real voices itself
    else:
        robot = ConsoleRobot(listen_fn=listen, verbose=args.verbose)

    phraser = make_phraser(args.llm)

    arthur = Arthur(robot, perception, log, cfg, phraser=phraser)
    arthur.stop_event = stop
    def status():                            # live transcript: subtitle window, else the webcam window
        last, mood = arthur.last, (arthur.visit.mood.value if arthur.visit.mood else "-")
        return "\n".join([f"State: {arthur.state} | mood: {mood}",
                          f"You: {last['guest'] or '-'}",
                          f"Understood: {last['understood'] or '-'}",
                          f"Arthur: {last['arthur'] or '-'}"])
    if subtitles is not None:
        subtitles.status_fn = status
        if args.camera is None:
            subtitles.start()                # no camera thread to draw it
    elif hasattr(perception, "status_fn"):
        perception.status_fn = status
    if args.furhat:                          # Furhat speaks, so print the transcript in the terminal
        def transcript(kind, text):
            print({"guest": f"\nYou: {text}", "understood": f"  [understood: {text}]",
                   "arthur": f"Arthur: {text}"}[kind])
        arthur.on_transcript = transcript
    threading.Thread(target=keyboard, args=(perception, robot, utterances, stop, live, traj, args.camera is not None),
                     daemon=True).start()

    print("Arthur is running. " + __doc__[__doc__.index("Keyboard"):])
    print(f"Condition: {'adaptive' if cfg.adaptive else 'baseline'} | logs: {args.log_dir}/{log.session_id}.csv/.jsonl")
    print("Arthur is waiting for a guest. Start with e.g.  /face happy   (then just type what the guest says)\n")
    try:
        arthur.run()
    except KeyboardInterrupt:
        pass
    finally:
        if hasattr(perception, "close"):
            perception.close()
        if subtitles is not None:
            subtitles.close()
        log.close()
        if traj is not None:
            traj.close()
            try:
                print("session summary:", live.analyze_session(f"{args.log_dir}/{log.session_id}.csv"))
            except Exception:
                pass


if __name__ == "__main__":
    main()
