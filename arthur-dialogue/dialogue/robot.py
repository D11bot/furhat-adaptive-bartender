"""Robot backends: the real (virtual) Furhat via the Realtime API, and a console stand-in.

Both offer the same small interface, so the state machine never knows which one runs.
"""
import asyncio
import base64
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
        self.sounds = []      # for tests: whistled tunes
        self.looks = []       # for tests: where Arthur looked while waiting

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

    def look_at(self, x: float, y: float, z: float, name: str = "") -> None:
        self.looks.append(name or (x, y, z))
        if self.verbose:
            self.out(f"  *looks {name or (x, y, z)}*")

    def play_sound(self, pcm: bytes, rate: int, name: str = "") -> bool:
        self.sounds.append(name)
        self.out(f"  ~ Arthur whistles a little tune ({name}) ~")
        return True

    def stop_sound(self) -> None:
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
        self.language = language
        self.client.request_listen_config(languages=[language])
        self._voice = threading.Event()
        self.last_listen_had_voice = False
        self.last_listen = {}          # how the last dialogue listen ended (cause, seconds, voice): for the log
        self._deaf = 0                 # dialogue listens in a row in which Furhat heard no voice at all
        self._watching = False
        self._watch_task = None
        self.ssml = ssml   # only switch on for voices that support SSML (e.g. Polly / Azure)
        self.out = out
        self._sound_warned = False
        self._sound_open = False       # a whistle Furhat has not reported as finished (response.speak.end)
        self._pucker_reset = None

        async def on_hear_start(_ev):
            self._voice.set()

        async def on_listen_end(_ev):
            # Keep the microphone open while waiting in S0. This handler runs ON the client's event loop: it must
            # not wait there (a blocking call froze Arthur in S0, a sleep holds up every other event), so the
            # restart runs as its own task.
            if self._watching:
                self._watch_task = asyncio.ensure_future(self._restart_watch())

        async def on_speak_end(_ev):
            self._sound_open = False   # Furhat finished playing: nothing left open that could keep it "speaking"

        self.client.async_client.add_handler(Events.response_hear_start, on_hear_start)
        self.client.async_client.add_handler(Events.response_listen_end, on_listen_end)
        self.client.async_client.add_handler(Events.response_speak_end, on_speak_end)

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

    # S0 microphone watch: only "did someone speak?" (response.hear.start), restarted whenever a listen ends
    _WATCH = dict(partial=False, concat=True, stop_no_speech=True, stop_robot_start=True, stop_user_end=True,
                  no_speech_timeout=30.0, end_speech_timeout=1.0)

    def _listen_async(self):
        """Start the watch from the dialogue thread (never from an event handler, see on_listen_end)."""
        self.client._run_coroutine(self.client.async_client.request_listen_start(**self._WATCH))

    async def _restart_watch(self):
        await asyncio.sleep(0.5)       # no tight loop if Furhat ends the listen at once
        if self._watching:
            try:
                await self.client.async_client.request_listen_start(**self._WATCH)
            except Exception:
                pass

    def say(self, text: str, rate: float = 1.0) -> None:
        self._close_sound()
        if self.ssml and abs(rate - 1.0) > 1e-6:
            text = f'<prosody rate="{int(rate * 100)}%">{text}</prosody>'
        self.client.request_speak_text(text, wait=True, abort=True)

    def gesture(self, g: G, idle: bool = False) -> None:
        self.client.request_gesture_start(name=g.name, intensity=g.intensity, duration=g.duration, wait=False)

    def attend_user(self) -> None:
        self.client.request_attend_user("closest")

    def look_at(self, x: float, y: float, z: float, name: str = "") -> None:
        """Look at a spot in the room (meters, relative to the robot): Arthur looks around while he waits."""
        try:
            self.client.request_attend_location(x, y, z)
        except Exception:
            pass                       # only decoration, never stops the dialogue

    # Mouth shape while whistling (ARKit face parameters; if the robot does not know them, nothing happens).
    PUCKER = {"MOUTH_PUCKER": 0.7, "MOUTH_FUNNEL": 0.25}

    def play_sound(self, pcm: bytes, rate: int, name: str = "") -> bool:
        """Stream a sound (16-bit mono PCM) to Furhat's speaker: request.speak.audio.start / data / end.
        Returns at once (Furhat buffers and plays it); False if the robot refused the stream."""
        ac = self.client.async_client
        chunk = rate                   # 0.5 s per message (2 bytes per sample)
        secs = len(pcm) / 2 / rate

        async def stream():
            try:
                await ac.request_face_params(self.PUCKER)
            except Exception:
                pass
            await ac.request_speak_audio_start(sample_rate=rate, lipsync=False)
            for i in range(0, len(pcm), chunk):
                await ac.request_speak_audio_data(base64.b64encode(pcm[i:i + chunk]).decode("ascii"))
            await ac.request_speak_audio_end()

        async def relax():
            await asyncio.sleep(secs + 0.2)
            await ac.request_face_params({k: 0.0 for k in self.PUCKER})

        try:
            self._sound_open = True
            self.client._run_coroutine(stream())
            self._pucker_reset = asyncio.run_coroutine_threadsafe(relax(), self.client._loop)
            return True
        except Exception as e:
            self._sound_open = False
            if not self._sound_warned:
                self._sound_warned = True
                self.out(f"  [Furhat cannot play the whistle ({e}); Arthur waits without it]")
            return False

    def stop_sound(self) -> None:
        """A guest arrived: stop the tune and relax the mouth."""
        self._close_sound(force=True)

    def _close_sound(self, force: bool = False) -> None:
        """Close a whistle Furhat has not reported as finished. An open audio stream can leave Furhat "speaking",
        and while it speaks it does not hear the guest (2026-12-10: after the first whistle every listen was silent).
        Runs before every line, listen and watch restart; does nothing once response.speak.end came."""
        if not (self._sound_open or force):
            return
        self._sound_open = False
        try:
            if self._pucker_reset is not None:
                self._pucker_reset.cancel()
                self._pucker_reset = None
            self.client.request_speak_stop()
            self.client._run_coroutine(self.client.async_client.request_face_params({k: 0.0 for k in self.PUCKER}))
        except Exception:
            pass

    def start_voice_watch(self) -> None:
        self._close_sound()
        self._voice.clear()
        self._watching = True
        self._listen_async()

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
        came back, so Arthur does not say 'still with me?' into the middle of a sentence. last_listen keeps why the
        listen ended (Furhat's cause: silence_timeout, speech_end, robot_speak, failure, ...) for the log."""
        self._close_sound()
        self._voice.clear()
        ev = self._Events
        req = {"type": ev.request_listen_start, "partial": False, "concat": True, "stop_no_speech": True,
               "stop_robot_start": True, "stop_user_end": True, "resume_robot_end": False,
               "no_speech_timeout": timeout_s, "end_speech_timeout": end_speech_s or 1.6}
        t0 = time.monotonic()
        try:   # like client.request_listen_start, but it keeps the whole answer (the cause), not only the text
            res = self.client._run_coroutine(self.client.async_client.send_event_and_wait(
                req, return_type=[ev.response_hear_end, ev.response_listen_end],
                timeout=max(30.0, timeout_s + 20.0))) or {}
        except Exception as e:         # no answer from Furhat in time: treat it as silence, never crash the visit
            res = {"cause": f"no reply from Furhat ({type(e).__name__})"}
        text = str(res.get("text") or "").strip()
        voice = self._voice.is_set() or bool(text)
        self.last_listen_had_voice = voice
        cause = res.get("cause") or ("speech" if text else "speech_not_recognised" if voice else "unknown")
        self.last_listen = {"cause": cause, "secs": round(time.monotonic() - t0, 1), "voice": voice}
        self._check_hearing(voice, cause)
        return text

    def _check_hearing(self, voice: bool, cause: str) -> None:
        """Say so in the terminal when Furhat hears nothing at all, and reset its audio once."""
        if voice:
            self._deaf = 0
            return
        self._deaf += 1
        if cause == "failure":
            self.out("  [Furhat: speech recognition failed - check the internet connection and the recognizer "
                     "in the Furhat web interface]")
        if self._deaf == 3:
            self.out(f"  [Furhat heard no voice in 3 listens in a row (last: {cause}). Check that the right microphone "
                     "is selected and not muted (Windows sound settings, Furhat web interface). Resetting Furhat's "
                     "audio and listening again.]")
            try:
                self.client.request_speak_stop()
                self.client._run_coroutine(self.client.async_client.request_listen_stop())
                self.client.request_listen_config(languages=[self.language])
            except Exception:
                pass

    def close(self):
        self.client.disconnect()
