.PHONY: setup test benchmark run clean

setup:
	python3 -m venv .venv
	.venv/bin/pip install -r requirements.txt

test:
	.venv/bin/ruff check .
	.venv/bin/pytest -v

benchmark:
	.venv/bin/python -m benchmarks.evaluate

run:
	.venv/bin/python -m src.data_prep
	.venv/bin/python -m benchmarks.evaluate

clean:
	rm -rf .pytest_cache .ruff_cache __pycache__ data/
