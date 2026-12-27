.PHONY: test bench judge calibrate neardup mitigations grounding context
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
context:
	python -m evals.context_size
