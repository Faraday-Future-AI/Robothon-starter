# Braille Hands — tactile literacy in MuJoCo

A robot reads **Braille by touch** — no vision — *speaks* what it read, then
**writes a reply** by placing pegs to form Braille. A tactile probe rasters
across embossed tiles; a MuJoCo `touch` sensor detects each raised dot from
contact force; the pattern is decoded to text, narrated via offline TTS, and a
reply cell is formed by pick-and-place. Fully rigid-body and **deterministic** —
same result every run.

> Robothon 2026 · Freestyle category · platform: MuJoCo touch-sensing
> (Shadow Hand dexterous upgrade in progress — see Roadmap).

![mid-scan frame](out/frame_mid.png)

## Why it matters

Assistive robotics for blind / low-vision users, and manipulation in zero-visibility
conditions (smoke, darkness, occlusion). The robot perceives written language through
contact alone, then can respond.

## How it works

```
embossed tiles  →  fingertip raster scan  →  touch-force spikes per dot
                                                     │
                                          threshold → dot set → character
```

1. `braille_encoder.py` — Grade-1 Braille char⇄dot mapping; also generates the
   reading tiles procedurally from any input text.
2. `scene_builder.py` — emits the MJCF scene (tiles + raised dot geoms + probe +
   `touch` sensor) for the requested text.
3. `scan_controller.py` — deterministic tactile raster: visit all six dot slots of
   each cell, press to a height that only a *raised* dot can reach, threshold the
   touch force.
4. `run.py` — end-to-end: build → scan → decode → metrics (+ optional mp4).

## Run

```bash
pip install -r requirements.txt

# read + decode, print metrics
python src/run.py --text "robothon"

# read, write a reply Braille cell, narrate, render demo video (with audio)
python src/run.py --text "hi" --reply "c" --record out/demo.mp4
```

Outputs land in `out/`: `demo.mp4` (video + spoken narration), `metrics.json`
(dashboard), `scan_log.json` (full per-dot trace).

### One-command submission video

```bash
python src/run.py --text "hello world" --reply "h" --record out/demo.mp4
python src/shadow_read.py --text "hello" --record out/shadow_demo.mp4
python src/make_video.py        # -> out/submission.mp4 (dexterity + read/write + narration)
```

### Dexterous reading — Shadow Hand station

A 24-DOF **Shadow Hand** (MuJoCo Menagerie, fetched via `robot_descriptions`)
mounted fingers-down on x/y/z slide actuators presses its first fingertip onto
each Braille dot. The other fingers are curled away; an instrumented **tactile
nub** on the ff fingertip is the contact sensor. **The hand reads Braille by
touch at 100% accuracy** — not a visual, the actual decoder.

```bash
python src/shadow_read.py --text "robothon"          # -> 100% by touch
python src/shadow_read.py --text "hi" --record out/shadow_demo.mp4
```

![Shadow Hand reading](out/shadow_frame.png)

How it stays exact: the rotated forearm frame plus compliant fingers make the
slide-to-fingertip mapping non-trivial, so the hand **self-calibrates** — it
freezes the finger posture rigid, probes each slide axis to build the exact
transform, then descends onto a known reference dot to find the contact height.
After that every dot is read relative to that calibration. No hand-tuned
constants; reproduces identically every run. Verified 100% on `hi`, `cat`,
`robothon` (dot-F1 = 1.000, zero false positives).

## Results

100% character accuracy and dot-detection F1 = 1.000 on every tested string,
including the pangram `"the quick brown fox"`. Metrics (char accuracy, dot
precision/recall/F1, scan log) are written to `out/scan_log.json`.

| input | decoded | char acc | dot F1 |
|---|---|---|---|
| `cat` | `cat` | 100% | 1.000 |
| `robothon` | `robothon` | 100% | 1.000 |
| `the quick brown fox` | `the quick brown fox` | 100% | 1.000 |

## Project summary

- **Robot platform:** Shadow Hand (24-DOF, MuJoCo Menagerie) reads Braille by
  touch at 100%; a calibrated tactile probe handles the peg-placement writing
- **Task goal:** perceive embossed Braille text through touch alone and decode it
- **Technical approach:** rigid-body MJCF scene, `touch` sensor force thresholding,
  deterministic raster scan, Grade-1 Braille decoder
- **Core features:** procedural scene from any text, closed-loop tactile reading,
  peg-placement writing of the reply, offline TTS narration, auto metrics,
  headless video render
- **Highlights:** novel application (Braille manipulation), full read→speak→write
  loop, 100% deterministic, reproducible with no GPU or learned weights
- **Current limitations:** single-character reply; fixed reading posture (no
  whole-hand reposing between rows)
- **Future improvements (Roadmap):** multi-finger simultaneous reading (one
  finger per dot column); multi-cell replies; read-back verification of written
  text; learned tactile classifier over the raw force stream

## Files

```
src/braille_encoder.py   Braille char<->dot logic + tile geometry
src/scene_builder.py     procedural MJCF generator (read tiles + write station)
src/scan_controller.py   tactile raster scan + decode (+ kinematic grasp)
src/write_controller.py  peg pick-and-place to form the reply cell
src/tts.py               offline TTS narration + audio mux
src/video.py             offscreen render + HUD -> mp4
src/run.py               end-to-end entry point (probe pipeline)
src/shadow_scene.py      Shadow Hand + Braille tiles composed via MjSpec
src/shadow_read.py       Shadow Hand dexterous reading station + video
src/make_video.py        combine clips -> out/submission.mp4
out/                     generated logs / video / frames
```
