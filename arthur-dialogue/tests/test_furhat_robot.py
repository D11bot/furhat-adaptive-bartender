"""FurhatRobot against a fake Realtime API server (same events as the real one)."""
import asyncio
import json
import threading
import time

import pytest

websockets = pytest.importorskip("websockets")
pytest.importorskip("furhat_realtime_api")

from dialogue.gestures import G  # noqa: E402
from dialogue.robot import FurhatRobot  # noqa: E402


class FakeFurhat:
    def __init__(self):
        self.received = []
        self.end_watch = False          # True: the S0 voice-watch listen ends (as after 30 s without speech)
        self.loop = asyncio.new_event_loop()
        self.ready = threading.Event()
        threading.Thread(target=self._run, daemon=True).start()
        assert self.ready.wait(5)

    def _run(self):
        asyncio.set_event_loop(self.loop)

        async def handler(ws):
            async for msg in ws:
                ev = json.loads(msg)
                self.received.append(ev)
                t, rid = ev["type"], ev.get("request_id")
                if t == "request.auth":
                    await ws.send(json.dumps({"type": "response.auth", "access": True, "scope": "all", "request_id": rid}))
                elif t == "request.voice.config":
                    await ws.send(json.dumps({"type": "response.voice.status", "name": "Matthew",
                                              "language": "en-US", "request_id": rid}))
                elif t == "request.speak.text":
                    await ws.send(json.dumps({"type": "response.speak.end", "request_id": rid}))
                elif t == "request.listen.start" and self.end_watch and ev.get("no_speech_timeout") == 30.0:
                    await asyncio.sleep(0.05)
                    await ws.send(json.dumps({"type": "response.listen.end", "request_id": rid}))
                elif t == "request.listen.start":
                    await ws.send(json.dumps({"type": "response.hear.start"}))
                    await asyncio.sleep(0.05)
                    await ws.send(json.dumps({"type": "response.hear.end", "text": "a sparkling water please",
                                              "request_id": rid}))

        async def main():
            async with websockets.serve(handler, "127.0.0.1", 9000):
                self.ready.set()
                await asyncio.Future()

        self.loop.run_until_complete(main())


@pytest.fixture(scope="module")
def fake():
    try:
        return FakeFurhat()
    except OSError:
        pytest.skip("port 9000 busy")


def test_furhat_robot_speaks_gestures_and_listens(fake):
    robot = FurhatRobot("127.0.0.1", out=lambda _msg: None)
    voice = next(e for e in fake.received if e["type"] == "request.voice.config")
    assert voice["language"] == "en-US"                # English voice even if the robot starts in Swedish
    assert robot.voice_status["name"] == "Matthew"
    robot.say("Hello there.")
    robot.gesture(G("BigSmile", 0.7, 1.2))
    robot.start_voice_watch()
    time.sleep(0.3)
    assert robot.voice_detected() is True
    robot.stop_voice_watch()
    assert robot.listen(5.0) == "a sparkling water please"
    types = [e["type"] for e in fake.received]
    assert "request.listen.config" in types
    speak = next(e for e in fake.received if e["type"] == "request.speak.text")
    assert speak["text"] == "Hello there."            # no SSML unless switched on
    gest = next(e for e in fake.received if e["type"] == "request.gesture.start")
    assert (gest["name"], gest["intensity"], gest["duration"]) == ("BigSmile", 0.7, 1.2)
    robot.close()


def test_voice_watch_restart_does_not_freeze_the_robot(fake):
    """The S0 microphone watch restarts itself when a listen ends. That handler runs on the client's event loop:
    it must not wait there for its own loop, or every later say / gesture hangs (Arthur 'does nothing')."""
    robot = FurhatRobot("127.0.0.1", out=lambda _msg: None)
    fake.end_watch = True
    try:
        robot.start_voice_watch()
        time.sleep(0.4)                                  # listen.end arrives, the watch restarts
        done = threading.Event()

        def act():
            robot.gesture(G("Nod", 0.5))
            robot.say("Still here.")
            done.set()

        threading.Thread(target=act, daemon=True).start()
        assert done.wait(3.0), "Furhat client froze after the voice watch restarted"
        restarts = [e for e in fake.received if e["type"] == "request.listen.start" and e.get("no_speech_timeout") == 30.0]
        assert len(restarts) >= 2
        robot.stop_voice_watch()
    finally:
        fake.end_watch = False


def test_whistle_streams_pcm_and_rounds_the_mouth(fake):
    import base64
    from dialogue import sounds
    robot = FurhatRobot("127.0.0.1", out=lambda _msg: None)
    n0 = len(fake.received)
    name, pcm, secs = sounds.whistle(__import__("random").Random(1))
    assert robot.play_sound(pcm, sounds.RATE, name) is True
    time.sleep(0.3)
    evs = fake.received[n0:]
    types = [e["type"] for e in evs]
    start = next(e for e in evs if e["type"] == "request.speak.audio.start")
    assert start["sample_rate"] == 16000 and start["lipsync"] is False
    data = b"".join(base64.b64decode(e["audio"]) for e in evs if e["type"] == "request.speak.audio.data")
    assert data == pcm and types.index("request.speak.audio.end") > types.index("request.speak.audio.start")
    assert any(e["type"] == "request.face.params" and e["params"].get("MOUTH_PUCKER") for e in evs)
    robot.look_at(0.8, 0.0, 1.5, "left")
    robot.stop_sound()
    time.sleep(0.2)
    evs = fake.received[n0:]
    assert any(e["type"] == "request.attend.location" and e["x"] == 0.8 for e in evs)
    assert any(e["type"] == "request.speak.stop" for e in evs)
    assert any(e["type"] == "request.face.params" and e["params"].get("MOUTH_PUCKER") == 0.0 for e in evs)
    robot.close()
