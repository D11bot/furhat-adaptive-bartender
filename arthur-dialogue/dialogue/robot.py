"""Robot backends: the real (virtual) Furhat via the Realtime API, and a console stand-in.

Both offer the same small interface, so the state machine never knows which one runs.
"""
import threading
import time
from typing import Callable, Optional

from .gestures import G


class ConsoleRobot:
    """Prints what Furhat would do. Customer input comes from a callback (keyboard or test script).

    verbose=False (default): one line per Arthur turn, gestures in brackets, idle expressions hidden,
    so typing in the terminal is not interrupted every 20 s.
    """

    def __init__(self, listen_fn: Optional[Callable[[float], str]] = None, out=print, verbose: bool = False):
        self._listen_fn = listen_fn or (lambda timeout: input("  you> "))
        self._voice = False
        self.out = out
        self.verbose = verbose
        self._pending_gestures = []
        self.said = []        # for tests
        self.rates = []
        self.gestures = []    # for tests

    def say(self, text: str, rate: float = 1.0) -> None:
        self.said.append(text)
        self.rates.append(rate)
        tag = f" [{', '.join(self._pending_gestures)}]" if self._pending_gestures and not self.verbose else ""
        self._pending_gestures = []
        speed = f" (rate {rate:.2f})" if self.verbose and abs(rate - 1.0) > 1e-6 else ""
        self.out(f"\nArthur{tag}{speed}: {text}\n")

    def gesture(self, g: G, idle: bool = False) -> None:
        self.gestures.append(g.name)
        if self.verbose:
            self.out(f"  *{g.name}* (intensity {g.intensity:.1f}, duration {g.duration:.1f})")
        elif not idle:
            self._pending_gestures.append(g.name)

    def attend_user(self) -> None:
        pass

    def start_voice_watch(self) -> None:
        self._voice = False          # forget voices heard before S0 started

    def stop_voice_watch(self) -> None:
        pass

    def inject_voice(self) -> None:      # simulation: someone speaks off-camera
        self._voice = True

    def voice_detected(self) -> bool:
        v, self._voice = self._voice, False
        return v

    def listen(self, timeout_s: float, end_speech_s: Optional[float] = None) -> str:
        return (self._listen_fn(timeout_s) or "").strip()


class FurhatRobot:
    """Virtual Furhat (SDK / web interface) through furhat-realtime-api.

    pip install furhat-realtime-api
    Start the virtual Furhat, enable the Realtime API, then pass its host (usually 127.0.0.1).
    """

    def __init__(self, host: str = "127.0.0.1", auth_key: Optional[str] = None,
                 voice: Optional[str] = None, language: str = "en-US", gender: Optional[str] = "male",
                 ssml: bool = False, out: Callable[[str], None] = print):
        from furhat_realtime_api import FurhatClient, Events  # imported here so tests run without it
        self._Events = Events
        self.client = FurhatClient(host, auth_key)
        self.client.connect()
        self.voice_status = self._set_voice(voice, language, gender, out)
        self.client.request_listen_config(languages=[language])
        self._voice = threading.Event()
        self.last_listen_had_voice = False
        self._watching = False
        self.ssml = ssml   # only switch on for voices that support SSML (e.g. Polly / Azure)

        async def on_hear_start(_ev):
            self._voice.set()

        async def on_listen_end(_ev):
            # keep the microphone open while waiting in S0
            if self._watching:
                self._listen_async(no_speech_timeout=30.0)

        self.client.async_client.add_handler(Events.response_hear_start, on_hear_start)
        self.client.async_client.add_handler(Events.response_listen_end, on_listen_end)

    def _set_voice(self, voice: Optional[str], language: str, gender: Optional[str],
                   out: Callable[[str], None]) -> Optional[dict]:
        """Always pick an English voice at start.

        The virtual Furhat can start with a Swedish (or other) voice, which then reads Arthur's
        English lines with the wrong pronunciation. Order: --voice NAME, then language + gender,
        then language only. A failed request never stops Arthur.
        """
        attempts = ([{"name": voice}] if voice else []) + [
            {"language": language, "gender": gender}, {"language": language}]
        for kw in attempts:
            kw = {k: v for k, v in kw.items() if v}
            try:
                status = self.client.request_voice_config(**kw) or {}
            except Exception:          # timeout / unknown voice -> try the next option
                continue
            lang = str(status.get("language") or "")
            if lang and not lang.lower().startswith(language[:2].lower()):
                continue               # the robot kept a non-English voice
            name = status.get("name") or status.get("voice_id") or kw
            out(f"  [Furhat voice: {name}{f' ({lang})' if lang else ''}]")
            return status
        out(f"  [Furhat voice: could not switch to {language}. Pass --voice <name> "
            "or pick an English voice in the Furhat settings.]")
        return None

    def _listen_async(self, no_speech_timeout: float):
        ac = self.client.async_client
        self.client._run_coroutine(ac.request_listen_start(
            partial=False, concat=True, stop_no_speech=True, stop_robot_start=True,
            stop_user_end=True, no_speech_timeout=no_speech_timeout, end_speech_timeout=1.0))

    def say(self, text: str, rate: float = 1.0) -> None:
        if self.ssml and abs(rate - 1.0) > 1e-6:
            text = f'<prosody rate="{int(rate * 100)}%">{text}</prosody>'
        self.client.request_speak_text(text, wait=True, abort=True)

    def gesture(self, g: G, idle: bool = False) -> None:
        self.client.request_gesture_start(name=g.name, intensity=g.intensity, duration=g.duration, wait=False)

    def attend_user(self) -> None:
        self.client.request_attend_user("closest")

    def start_voice_watch(self) -> None:
        self._voice.clear()
        self._watching = True
        self._listen_async(no_speech_timeout=30.0)

    def stop_voice_watch(self) -> None:
        self._watching = False
        self.client._run_coroutine(self.client.async_client.request_listen_stop())

    def voice_detected(self) -> bool:
        if self._voice.is_set():
            self._voice.clear()
            return True
        return False

    def listen(self, timeout_s: float, end_speech_s: Optional[float] = None) -> str:
        """One utterance. last_listen_had_voice tells the dialogue whether someone was talking even if no words
        came back, so Arthur does not say 'still with me?' into the middle of a sentence."""
        self._voice.clear()
        text = self.client.request_listen_start(no_speech_timeout=timeout_s,
                                                end_speech_timeout=end_speech_s or 1.6) or ""
        self.last_listen_had_voice = self._voice.is_set() or bool(text.strip())
        return text

    def close(self):
        self.client.disconnect()
