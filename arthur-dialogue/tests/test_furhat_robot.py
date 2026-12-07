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
