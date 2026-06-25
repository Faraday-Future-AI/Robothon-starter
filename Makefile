.PHONY: demo quick eval plots tune test

PYTHON ?= python3
SUBMISSION := submissions/micro_suture_lab

demo:
	$(PYTHON) $(SUBMISSION)/run_micro_suture_lab.py demo

quick:
	$(PYTHON) $(SUBMISSION)/run_micro_suture_lab.py --quick

eval:
	$(PYTHON) $(SUBMISSION)/run_micro_suture_lab.py eval

plots:
	$(PYTHON) $(SUBMISSION)/make_plots.py

tune:
	$(PYTHON) $(SUBMISSION)/tune_gains.py --seeds 6 --generations 12 --popsize 12

test:
	$(PYTHON) -m pytest tests/test_micro_suture_lab.py
