# test-submission

A minimal submission used to validate the Robothon 2026 PR flow end-to-end.

- **Project name**: test-submission
- **Robot platform**: minimal inline MJCF (free-falling box on a plane)
- **Task goal**: confirm MuJoCo runs and the submission/PR pipeline works
- **Technical approach**: load an inline MJCF string, step the physics, print box height
- **Core features**: self-contained, no external assets required
- **Highlights**: runs in seconds with only `mujoco` installed
- **Current limitations**: placeholder demo, not a real robotics task
- **Future improvements**: replace with a real MuJoCo robot simulation

## How to run

```bash
python3 -m pip install mujoco
python3 submissions/test-submission/demo.py
```

## Demo video

Not included (mechanics test only). A real submission must include a demo video.
