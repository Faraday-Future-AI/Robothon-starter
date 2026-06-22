"""Offline text-to-speech (Windows SAPI via pyttsx3) + audio muxing.

The robot "speaks" the text it decoded by touch. The narration is rendered to a
wav offline (no network) and muxed onto the demo video with ffmpeg.
"""

from __future__ import annotations

import os
import subprocess


def synth(text: str, wav_path: str, rate: int = 150) -> str | None:
    """Render `text` to a wav. Returns path, or None if TTS unavailable."""
    try:
        import pyttsx3
    except Exception:
        return None
    os.makedirs(os.path.dirname(wav_path) or ".", exist_ok=True)
    engine = pyttsx3.init()
    engine.setProperty("rate", rate)
    engine.save_to_file(text, wav_path)
    engine.runAndWait()
    return wav_path if os.path.exists(wav_path) else None


def _ffmpeg_exe() -> str:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def mux_audio(video_path: str, wav_path: str, out_path: str) -> str | None:
    """Mux wav onto video. Returns out_path, or None on failure."""
    if not (os.path.exists(video_path) and os.path.exists(wav_path)):
        return None
    # No -shortest: keep the full video length; narration plays over the start.
    cmd = [
        _ffmpeg_exe(), "-y",
        "-i", video_path,
        "-i", wav_path,
        "-c:v", "copy", "-c:a", "aac",
        out_path,
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True)
    except Exception:
        return None
    return out_path if os.path.exists(out_path) else None


def narrate_onto_video(decoded: str, video_path: str,
                       wav_path: str = "out/narration.wav") -> bool:
    """Speak the decoded text and mux it onto video in place. True on success."""
    line = (f"Reading Braille by touch. I decoded: {decoded}."
            if decoded.strip() else "Reading Braille by touch.")
    wav = synth(line, wav_path)
    if wav is None:
        return False
    tmp = video_path.replace(".mp4", "_av.mp4")
    if mux_audio(video_path, wav, tmp) is None:
        return False
    os.replace(tmp, video_path)
    return True
