.PHONY: install dev test lint format clean run colab-pretrain colab-sft

PYTHON ?= python3
PIP ?= pip3

install:
	$(PIP) install -e .

dev:
	$(PIP) install -e ".[dev,mlx,train,eval,rl-envs-core]"

test:
	python -m pytest tests/ -v --tb=short -x

test-cov:
	python -m pytest tests/ -v --cov=packages --cov=apps --cov-report=term-missing

test-unit:
	python -m pytest tests/unit/ -v --tb=short

test-integration:
	python -m pytest tests/integration/ -v --tb=short

test-e2e:
	python -m pytest tests/end_to_end/ -v --tb=short

test-regression:
	python -m pytest tests/regression/ -v --tb=short

lint:
	ruff check packages apps tests
	mypy packages apps --ignore-missing-imports

format:
	black packages apps tests
	ruff check --fix packages apps tests

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	rm -rf .pytest_cache .mypy_cache .ruff_cache
	rm -rf build dist *.egg-info

run:
	$(PYTHON) -m apps.cli.main

run-autoresearch:
	$(PYTHON) -m apps.cli.main autoresearch --config configs/training/autoresearch.yaml

colab-pretrain:
	$(PYTHON) scripts/colab_prepare.py --stage pretrain

colab-sft:
	$(PYTHON) scripts/colab_prepare.py --stage sft

install-rl-extended:
	$(PIP) install -e ".[rl-envs-core,rl-envs-extended]"

smoke:
	$(PYTHON) -m pytest tests/unit/core/ -v --tb=short -k "not slow"

tree:
	@find . -not -path '*/\.*' -not -path '*/__pycache__/*' -not -path '*/node_modules/*' | head -120
