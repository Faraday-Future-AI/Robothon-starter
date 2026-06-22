"""Concatenate the Shadow Hand dexterity clip and the probe read/write/narration
clip into a single submission video (with narration audio preserved).

    python src/make_video.py
"""

from __future__ import annotations

import os
import subprocess

import imageio.v2 as imageio
import imageio_ffmpeg


def _ff():
    return imageio_ffmpeg.get_ffmpeg_exe()


def _dur(path):
    v = imageio.get_reader(path)
    n = v.count_frames()
    v.close()
    return n / 30.0


def _with_audio(src, dst):
    """Re-encode `src` to 1280x720/30fps with an aac audio track (silent if the
    source has none), so clips can be concatenated uniformly."""
    ff = _ff()
    cmd = [
        ff, "-y",
        "-i", src,
        "-f", "lavfi", "-i", "anullsrc=channel_layout=mono:sample_rate=22050",
        "-shortest",
        "-filter_complex", "[0:v]scale=1280:720,fps=30,format=yuv420p[v]",
        "-map", "[v]", "-map", "1:a",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
        dst,
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return dst


def _merge_narration(video, narration_src, out):
    """Lay the narration audio from `narration_src` over `video` (full length)."""
    ff = _ff()
    cmd = [ff, "-y", "-i", video, "-i", narration_src,
           "-map", "0:v", "-map", "1:a?", "-c:v", "copy", "-c:a", "aac", out]
    try:
        subprocess.run(cmd, check=True, capture_output=True)
        return out
    except Exception:
        return video


def main():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = os.path.join(here, "out")
    shadow = os.path.join(out, "shadow_demo.mp4")
    probe = os.path.join(out, "demo.mp4")
    final = os.path.join(out, "submission.mp4")

    clips = [c for c in (shadow, probe) if os.path.exists(c)]
    if not clips:
        raise SystemExit("no clips; run shadow_read.py and run.py first")

    ff = _ff()
    normed = []
    for i, c in enumerate(clips):
        d = os.path.join(out, f"_norm_{i}.mp4")
        _with_audio(c, d)
        normed.append(d)

    # concat demuxer (uniform codecs now)
    listfile = os.path.join(out, "_list.txt")
    with open(listfile, "w") as f:
        for c in normed:
            f.write(f"file '{os.path.abspath(c)}'\n")
    concated = os.path.join(out, "_concat.mp4")
    subprocess.run([ff, "-y", "-f", "concat", "-safe", "0", "-i", listfile,
                    "-c", "copy", concated], check=True, capture_output=True)

    # lay the probe narration over the whole thing
    _merge_narration(concated, probe, final)

    for p in normed + [listfile, concated]:
        if os.path.exists(p):
            os.remove(p)
    print(f"wrote {final} ({os.path.getsize(final)//1024} KB, {_dur(final):.1f}s)")


if __name__ == "__main__":
    main()
