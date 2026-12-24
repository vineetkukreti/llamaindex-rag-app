.PHONY: test bench judge neardup mitigations
test:
	python -m pytest -q -x
bench:
	python -m evals.run_bench
judge:
	python -m evals.run_judge
neardup:
	python -m evals.near_dup
mitigations:
	python -m evals.mitigations
