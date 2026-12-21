.PHONY: test bench judge
test:
	python -m pytest -q -x
bench:
	python -m evals.run_bench
judge:
	python -m evals.run_judge
