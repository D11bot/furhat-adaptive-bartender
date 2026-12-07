"""Run Arthur.

  python run_arthur.py --simulate                 # console only, no robot, no camera
  python run_arthur.py --furhat 127.0.0.1         # virtual Furhat via the Realtime API
  options: --adaptive off (baseline)  --llm gemini  --log-dir logs

Face input for now comes from the keyboard (until the webcam module is wired in):
  /face happy | neutral | surprise | sad | angry | unclear | none
  /voice        someone talks off-camera (S0)
  /quit
Anything else you type is what the customer says.
"""
import argparse
import queue
import sys
import threading

from dialogue.config import Config
from dialogue.events import EventLog
from dialogue.perception import ManualPerception
from dialogue.robot import ConsoleRobot, FurhatRobot
from dialogue.state_machine import Arthur


def keyboard(perception, robot_ref, utterances, stop):
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        if line == "/quit":
            stop.set()
            return
        if line.startswith("/face"):
            label = (line.split(maxsplit=1) + ["none"])[1]
            perception.set("no_face" if label == "none" else label)
            print(f"  [face -> {perception.read().label}]")
        elif line == "/voice":
            robot_ref[0].inject_voice()
        else:
            utterances.put(line)
            if hasattr(robot_ref[0], "inject_voice"):
                robot_ref[0].inject_voice()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--furhat", metavar="HOST")
    ap.add_argument("--auth-key")
    ap.add_argument("--ssml", action="store_true", help="speech rate by mood via SSML (voice must support it)")
    ap.add_argument("--adaptive", choices=["on", "off"], default="on")
    ap.add_argument("--llm", choices=["off", "gemini"], default="off")
    ap.add_argument("--log-dir", default="logs")
    ap.add_argument("--idle-every", type=float, default=20.0)
    args = ap.parse_args(argv)

    cfg = Config(adaptive=args.adaptive == "on", idle_gesture_every_s=args.idle_every)
    perception = ManualPerception("no_face")
    utterances: "queue.Queue[str]" = queue.Queue()
    stop = threading.Event()

    def listen(timeout):
        try:
            return utterances.get(timeout=timeout)
        except queue.Empty:
            return ""

    if args.furhat:
        robot = FurhatRobot(args.furhat, args.auth_key, ssml=args.ssml)
        robot.inject_voice = lambda: None
    else:
        robot = ConsoleRobot(listen_fn=listen)

    phraser = None
    if args.llm == "gemini":
        from dialogue.llm import GeminiPhraser
        phraser = GeminiPhraser()

    log = EventLog(adaptive=cfg.adaptive, log_dir=args.log_dir, echo=True)
    arthur = Arthur(robot, perception, log, cfg, phraser=phraser)
    threading.Thread(target=keyboard, args=(perception, [robot], utterances, stop), daemon=True).start()

    print("Arthur is running. Face input" + __doc__.split("Face input")[1])
    print(f"Condition: {'adaptive' if cfg.adaptive else 'baseline'} | log: {args.log_dir}/{log.session_id}.jsonl")
    try:
        arthur.stop_event = stop
        arthur.run()
    except KeyboardInterrupt:
        pass
    finally:
        log.close()


if __name__ == "__main__":
    main()
