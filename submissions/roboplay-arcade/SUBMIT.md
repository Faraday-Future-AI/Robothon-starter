# How to submit RoboPlay Arcade to Robothon 2026

**This is already packaged the way the Robothon repo expects.** The folder you are in lives at
`submissions/roboplay-arcade/` inside a clone of
[`Faraday-Future-AI/Robothon-starter`](https://github.com/Faraday-Future-AI/Robothon-starter), on the
branch `submission/roboplay-arcade`. You only need to point it at **your** fork and push.

> `registration.json` is filled in: `participant_name` = **Forbes Team**, the contest `uuid`, and
> `project_name` = RoboPlay Arcade.

## Steps (from the repo root, `D:\MOI2`)

1. **Fork** the starter on GitHub: <https://github.com/Faraday-Future-AI/Robothon-starter/fork>

2. **Point this repo at your fork** (origin currently points at the upstream starter):

   ```bash
   git remote set-url origin https://github.com/<your-username>/Robothon-starter.git
   ```

3. **(Optional but recommended) refresh results and edit your name**, then re-commit:

   ```bash
   # edit submissions/roboplay-arcade/registration.json -> set participant_name
   cd submissions/roboplay-arcade
   python run.py                  # FULL 40-trial run, rewrites results/benchmark.{json,csv}
   python scripts/make_plots.py   # refresh results/scoreboard.png
   cd ../..
   git add submissions/roboplay-arcade
   git commit --amend --no-edit   # fold into the existing submission commit
   ```

4. **Push the branch** to your fork:

   ```bash
   git push -u origin submission/roboplay-arcade
   ```

5. **Open the Pull Request** against `Faraday-Future-AI/Robothon-starter` from your branch, and paste
   the contents of [`PR_DESCRIPTION.md`](PR_DESCRIPTION.md) into the PR body (it already contains the
   UUID + every required field). Tick the checklist.

That's it. `registration.json` and the PR description carry the same UUID, the demo video and all
benchmark/trajectory outputs are committed under `results/`, and `python run.py` reproduces the
documented numbers.

> Tip: run the **full** `python run.py` (not `--quick`/`--game`) as the last command before committing —
> it rewrites `results/benchmark.json` with the canonical 40-trial numbers the README cites.
