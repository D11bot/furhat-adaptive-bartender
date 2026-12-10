"""Arthur's whistle in S0 (nobody at the bar yet): short tunes made in code, no sound file needed.

16-bit mono little-endian PCM at 16 kHz, the format Furhat's Realtime API streams
(request.speak.audio.start / data / end). The tunes are short original motifs.

    python -m dialogue.sounds [folder]     writes every tune as a WAV file, to listen to them
"""
import math
import os
import random
import struct
import sys
import wave
from functools import lru_cache
from typing import Tuple

RATE = 16000
BEAT_S = 0.22

# (MIDI note, beats). Whistling range: G5 (784 Hz) to G6 (1568 Hz).
TUNES = {
    "stroll": ((79, 1), (84, 1), (88, 2), (86, 1), (84, 1), (88, 1), (91, 3)),
    "wonder": ((84, 1), (88, 1), (86, 1), (83, 1), (84, 4)),
    "lazy": ((88, 2), (91, 1), (88, 1), (86, 2), (84, 1), (81, 1), (84, 3)),
}


def _hz(note: int) -> float:
    return 440.0 * 2 ** ((note - 69) / 12)


@lru_cache(maxsize=None)
def tune(name: str) -> bytes:
    """One tune as PCM: a pure tone with short glides between the notes, a little vibrato and breath noise,
    which is what makes a sine sound whistled. Cached: every tune is computed once."""
    notes = TUNES[name]
    rng = random.Random(name)
    segments, t = [], 0.0
    for note, beats in notes:
        segments.append((t, beats * BEAT_S, _hz(note)))
        t += beats * BEAT_S
    tail = 0.12
    n = int((t + tail) * RATE)
    out = []
    phase, breath, k = 0.0, 0.0, 0
    prev_hz = segments[0][2]
    glide, attack, release, dip = 0.04, 0.025, 0.06, 0.5
    for i in range(n):
        ts = i / RATE
        while k + 1 < len(segments) and ts >= segments[k + 1][0]:
            prev_hz = segments[k][2]
            k += 1
        start, dur, hz = segments[k]
        local = ts - start
        if k > 0 and local < glide:                       # slide up / down into the note
            hz = prev_hz + (hz - prev_hz) * (local / glide)
        if local > 0.12:                                  # vibrato only on held notes
            hz *= 1 + 0.007 * math.sin(2 * math.pi * 5.5 * (local - 0.12))
        if ts >= t:                                       # tail after the last note: fade out
            env = max(0.0, 1 - (ts - t) / tail) * 0.6
        else:
            env = 1.0
            if local < attack:                            # legato: a small dip between notes, not silence
                env = dip + (1 - dip) * local / attack if k else local / attack
            elif dur - local < release and k + 1 < len(segments):
                env = dip + (1 - dip) * (dur - local) / release
            elif dur - local < release:
                env = 0.6 + 0.4 * (dur - local) / release
        phase += 2 * math.pi * hz / RATE
        breath += 0.12 * (rng.uniform(-1, 1) - breath)    # low-passed noise = air
        s = (math.sin(phase) + 0.06 * breath) * env * 0.3
        out.append(int(max(-1.0, min(1.0, s)) * 32767))
    fade = int(0.01 * RATE)                               # no click at the start or the end
    for i in range(min(fade, n)):
        out[i] = int(out[i] * i / fade)
        out[n - 1 - i] = int(out[n - 1 - i] * i / fade)
    return struct.pack(f"<{n}h", *out)


def seconds(pcm: bytes, rate: int = RATE) -> float:
    return len(pcm) / 2 / rate


def whistle(rng: random.Random, last: str = "") -> Tuple[str, bytes, float]:
    """A tune (a different one than last time): (name, pcm, seconds)."""
    name = rng.choice([k for k in TUNES if k != last] or list(TUNES))
    pcm = tune(name)
    return name, pcm, seconds(pcm)


def wav_bytes(pcm: bytes, rate: int = RATE) -> bytes:
    import io
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return buf.getvalue()


if __name__ == "__main__":
    folder = sys.argv[1] if len(sys.argv) > 1 else "."
    for name in TUNES:
        path = os.path.join(folder, f"whistle_{name}.wav")
        with open(path, "wb") as f:
            f.write(wav_bytes(tune(name)))
        print(f"{path}  ({seconds(tune(name)):.1f} s)")
