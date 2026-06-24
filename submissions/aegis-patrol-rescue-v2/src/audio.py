"""Audio alarm — generate a 880 Hz beep WAV on entry to RESPOND state.

We do not depend on any external audio library. The WAV file is hand-built
from a numpy sine wave, so it works on any system with just `numpy` and
the standard library.

The function `write_wav` writes a 16-bit PCM mono WAV file.
"""
from __future__ import annotations

import math
import struct
import wave
from pathlib import Path

import numpy as np


def generate_alarm_wav(duration_s: float = 0.3,
                       frequency: float = 880.0,
                       sample_rate: int = 44100) -> np.ndarray:
    """Return a float32 numpy array of mono PCM samples in [-1, 1]."""
    t = np.linspace(0, duration_s, int(sample_rate * duration_s), endpoint=False)
    # Apply a short linear fade-in/out (10ms each) to avoid clicks.
    envelope = np.ones_like(t)
    fade = int(0.010 * sample_rate)
    if fade > 0:
        envelope[:fade] = np.linspace(0, 1, fade)
        envelope[-fade:] = np.linspace(1, 0, fade)
    # Combine two harmonics for a "siren-like" beep.
    wave_data = (
        0.6 * np.sin(2 * math.pi * frequency * t)
        + 0.3 * np.sin(2 * math.pi * frequency * 1.5 * t)
    )
    return (envelope * wave_data).astype(np.float32)


def write_wav(path: Path, samples: np.ndarray, sample_rate: int = 44100) -> None:
    """Write a mono 16-bit PCM WAV file. `samples` are floats in [-1, 1]."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # Clip and convert to int16.
    pcm = np.clip(samples, -1.0, 1.0)
    pcm = (pcm * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
