.PHONY: test bench judge calibrate neardup mitigations grounding precision numbers decide
test:
	python -m pytest -q -x
bench:
	python -m evals.run_bench
judge:
	python -m evals.run_judge
calibrate:
	python -m evals.calibrate
neardup:
	python -m evals.near_dup
mitigations:
	python -m evals.mitigations
grounding:
	python -m evals.grounding
precision:
	python -m evals.precision
numbers:
	python -m evals.number_bench
decide:
	python -m evals.decide_first
