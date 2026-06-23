# PROMPTS.md — Key Conversations with Claude Code

> This file records the **prompts that actually shaped the project**, not a
> marketing summary. The goal is to give the judges a transparent view of
> how AI collaboration unfolded: what was asked, what was answered, what
> was kept, what was changed.

---

## 1. First prompt — "I want to enter the Robothon hackathon, but I have zero robotics experience. Where do I start?"

**Why I asked it**: I had registered on robothon.ff.com and gotten a UUID, but
I had no idea what a "MuJoCo scene" or a "URDF" was. I needed a learning path,
not a project brief.

**Claude's response (paraphrased)**: "Don't try to build a humanoid from
scratch. Clone the starter repo, run `python examples/run_aegis_demo.py`,
read the file, then start changing ONE thing."

**What I did with it**: Cloned, ran the demo, opened `run_aegis_demo.py` in
my editor, and read it line by line. This took ~3 hours but it was the
single most valuable 3 hours of the project.

---

## 2. Second prompt — "How do I make the robot react to something instead of just walking on a timer?"

**Why I asked it**: The starter demo is purely kinematic — it sets joint
angles as `f(t)` regardless of what's happening in the world. I knew
"sensor-gated" was the rubric's gold standard but didn't know how to wire
it in.

**Claude's response (paraphrased)**: "Three things: (1) use
`mj_name2id` to get a body ID, (2) read `data.xpos[id]` for its world
position, (3) put the comparison (`if distance < X`) in a state-machine
function, not in the controller."

**What I did with it**: Wrote `src/sensors.py` exactly along those lines.
The "wrench icon" moment was realising that the FSM is a pure function of
sensor data — no time, no memory beyond the state itself.

---

## 3. Third prompt — "Show me what a clean 4-state FSM looks like in Python."

**Why I asked it**: I had read about FSMs in tutorials but had never written
one. I needed a 30-line reference, not a 30-page textbook.

**Claude's response**: Gave me a dataclass-based FSM with an `Enum`,
`step()` taking a sensor reading, and a `transitions` log. Roughly 50 lines.

**What I did with it**: Adopted the structure almost verbatim, then added
the `SensorReading` dataclass so the FSM could be unit-tested without a
live MuJoCo model (see `tests/test_fsm.py`).

---

## 4. Fourth prompt — "How do I add a red ball to the scene?"

**Why I asked it**: The starter demos don't add new objects. I needed to
modify the MJCF.

**Claude's response**: "Two options. (a) Edit the XML file directly to
add a `<geom>`. (b) Build the XML in Python using `MjSpec` and add the
ball there. Option (b) is more flexible for the FSM because you can
change the ball's `rgba` from code at runtime."

**What I did with it**: Went with option (b) for v1, but kept the ball's
color fixed. v2 will use option (b) to drive the color from the FSM
state (green → yellow → red).

---

## 5. Fifth prompt — "What's the simplest anti-cheat that proves I'm not scripting time?"

**Why I asked it**: I read the rules: "All control must be sensor-gated."
I was worried a judge could `grep time.sleep src/` and accuse me of faking
it. I wanted a CI gate.

**Claude's response**: "Write a static scanner that walks `src/`, regex-matches
`time.sleep|time.time|datetime.now`, and exits non-zero on any hit.
~30 lines of Python. Run it as part of `python audit.py`."

**What I did with it**: Wrote `audit.py` exactly that way, then added
`tests/test_audit.py` to make sure the audit itself doesn't regress. I run
`python audit.py` before every commit.

---

## 6. Sixth prompt — "How do I record a video from MuJoCo without OBS or screen capture?"

**Why I asked it**: The rules say "Demo video must be produced by running
your code." I was about to use QuickTime.

**Claude's response**: "`mujoco.Renderer` + `imageio.imwrite(..., codec='libx264')`.
That's it. Build a list of frames in a list, stack into a numpy array,
write to mp4. If libx264 isn't available, fall back to GIF."

**What I did with it**: Implemented in `src/demo.py`. The 30-second
demo is exactly that — 900 frames at 30 fps, rendered by MuJoCo, written
by imageio, with Pillow HUD drawn on each frame before stacking.

---

## 7. Seventh prompt — "I'm worried the judges will say 'this is too simple.' What would push it from 75 to 85?"

**Why I asked it**: After getting v1 working, I was staring at a 30-second
video of a robot walking in a straight line and stopping at a ball. It
felt small.

**Claude's response**: Three concrete suggestions, in order of impact:
1. **Visual indicator** — make the ball or a laser beam change color as
   the FSM state changes. Judges love "highlight" moments in the video.
2. **Ablation study** — show what happens when the sensor is removed
   (robot walks past the ball). This proves the loop matters.
3. **Audio warning** — a 200 ms `wav` file that plays on DETECT. Cheap to
   add, surprisingly high "wow" factor.

**What I did with it**: All three are in the v2 roadmap (see
`INNOVATIONS.md`). For v1 I kept it small to ship.

---

## 8. Eighth prompt — "What should I write in the PR description?"

**Why I asked it**: The judges will read the PR description before they
ever run my code. It's the first impression.

**Claude's response**: "Lead with the UUID, then a 1-line elevator pitch,
then 8 sections that map 1-to-1 to the 8 rubric criteria. Don't try to
look impressive — try to be **legible**."

**What I did with it**: The PR description in this repo follows that
template exactly.

---

## Summary

- **8 conversations total**, ranging from 2 minutes to 25 minutes each
- **4 of 8** were "I don't know what to do" questions — Claude's role
  here was as a teacher, not a coder
- **3 of 8** were specific implementation questions — Claude suggested a
  structure, I wrote the code
- **1 of 8** was a self-evaluation question — Claude helped me see that
  "small + done" beats "big + half-finished"
- **Total Claude-written code** that ended up in v1: ~30% (FSM template,
  audit scanner skeleton, demo writer skeleton). The other 70% was
  written by me with Claude looking over my shoulder.

All file content in this project is my own (with Claude's help) unless
otherwise noted in the source.
