# Runbook

To run this submission, use the following commands from the `submissions/ev_battery_guardian/` directory:

```bash
pip install -r requirements.txt
python src/validate_submission.py
python src/run_demo.py --record --seed 42
python src/run_demo.py --stress --num-rollouts 10
```
