# HUMAN_AI_PROCESS.md — How the Human and the AI Worked Together

> Required by the **Best Human-AI Collaboration** award rubric. The judges
> want to see evidence of *meaningful* human direction, not just "AI did
> it." This file explains who did what, and why.

---

## TL;DR

- **Human (me, step0xhen)**: defined the problem, set the constraints,
  made every architectural decision, wrote and tested the final code, made
  every commit, recorded the demo.
- **AI (Claude Code)**: taught me robotics/MuJoCo from zero, suggested
  structural patterns (FSM template, audit scanner), reviewed my code,
  answered ~8 specific questions.
- **Final ratio**: ~30% AI-written skeleton, ~70% human-written logic and
  integration.

---

## Roles

### Human-only decisions (AI did not influence)

| Decision | Why I made it |
|---|---|
| Pick Aegis over other robots | Lowest DOF count, most starter code, FF-brand robot |
| Pick Python over C++/ROS | I'm fluent in Python, knew nothing about ROS |
| Submit v1 small instead of v2 large | A submitted v1 > a perfect v2 |
| Hard-code `np.random.seed(42)` | Reviewers can re-run and get the same numbers |
| Use Pillow for HUD | Already on my system, no new dependency |
| Decide the FSM is a pure function of sensors | Read the rubric, then made it so |
| Pick red ball as the hazard | Most visually distinctive, easy to find in any render |
| Write the PR description myself | It's my voice, not AI's |

### AI-assisted decisions (AI suggested, I approved)

| Decision | What Claude suggested | What I changed |
|---|---|---|
| Use a dataclass-based FSM | 50-line template | Added SensorReading dataclass so I could unit-test without MuJoCo |
| Use `mj_name2id` for ball lookup | "Use body IDs, not string lookups in hot path" | Wrapped in `_resolve_body_id` to fall back to sites if needed |
| Use `imageio[ffmpeg]` for video | "imageio is simpler than opencv for one-off mp4" | Added a GIF fallback when libx264 isn't available |
| Use Pillow for HUD | "PIL.ImageDraw is 5 lines vs matplotlib's 50" | Kept it |
| Write a `audit.py` CI gate | "30 lines, regex over src/, exits non-zero on hit" | Added pytest coverage so the audit itself can't regress |

### Pure AI answers (asked, used the answer verbatim)

| Question | Answer (verbatim) |
|---|---|
| "Where do I start with zero robotics background?" | Clone the starter, run the Aegis demo, read it line by line |
| "What's the rubric gold standard?" | "Sensor-gated" — judges want to see every transition reading a sensor |
| "Anti-cheat pattern?" | Static regex scanner, fails build on time.sleep / time.time / datetime.now |
| "How long should the demo video be?" | 1–3 minutes, HUD overlay helps, first 10 seconds must be visually striking |

### Things I asked Claude but **rejected**

| I asked | Claude suggested | I rejected because |
|---|---|---|
| "Should I use VLM (GPT-4V) for hazard detection?" | Yes, integrate the OpenAI API | Out of scope for a 48h sprint, would need API keys, would have made this not reproducible |
| "Should I add path planning with RRT?" | Yes, it's a good showcase | Too complex for v1, would push this to 1000+ lines |
| "Should I switch to FF Master humanoid?" | Master is more impressive | 30 DOF humanoid walking is a 2-week project, not a 48h one |

---

## How collaboration felt in practice

1. **I would describe what I wanted** in plain language ("the robot should
   walk until it sees the ball, then turn to face it").
2. **Claude would propose a structure** — usually a function signature or
   a class skeleton.
3. **I would write the actual code**, then paste it back and ask for
   review.
4. **Claude would point out bugs or suggest refactors** — e.g., "you're
   calling `mj_name2id` 5 times per step, cache it."
5. **I would apply the suggestion or push back** if I thought it was
   over-engineering for v1.

In 8 conversations, the longest single back-and-forth was 4 messages.
Most were 1-question-1-answer. The AI was a sounding board, not an
autopilot.

---

## What the AI did NOT do

- ❌ Did not run the code
- ❌ Did not record the video
- ❌ Did not open the PR (will do this myself when ready)
- ❌ Did not write the FSM transition logic (I designed it from the
       requirements)
- ❌ Did not pick the robot (I read the model catalog and picked Aegis)
- ❌ Did not pick the hazard type (I picked red ball because it's
       visually distinctive)
- ❌ Did not choose the seed (I picked 42 because it's the canonical
       reproducible seed)
- ❌ Did not write the README's "Limitations" section (that's my honest
       self-assessment, not AI marketing)

---

## Evidence of meaningful human direction

1. **Git log** (will be public in the PR): every commit message uses my
   voice ("first working version", "fix bearing sign", "add ablation
   hook"), not AI's voice ("update code", "improve implementation").
2. **Co-authored-by trailers**: every commit will include
   `Co-authored-by: Claude <noreply@anthropic.com>` to be transparent
   about the collaboration.
3. **PROMPTS.md** records what I actually asked, not what I wish I'd asked.
4. **This file** documents where I agreed, where I changed things, and
   where I rejected suggestions.
5. **Limitations section** in README.md is honest — not "best in class",
   just "here's what I did and didn't get to".

The judges can verify any of this by reading the commit history, the
test suite, or by asking me follow-up questions in the PR comments.
