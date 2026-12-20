.PHONY: test bench
test:
	python -m pytest -q -x
bench:
	python -m evals.run_bench
