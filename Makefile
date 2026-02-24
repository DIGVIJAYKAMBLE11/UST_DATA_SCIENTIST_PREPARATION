.PHONY: install test lint format clean train predict docker-build docker-run

# ─── Environment ────────────────────────────────────────────────────────────
install:
	pip install -e ".[dev,dl]"

install-prod:
	pip install -e "."

# ─── Quality Checks ──────────────────────────────────────────────────────────
lint:
	flake8 src/ tests/ --max-line-length=100 --ignore=E203,W503
	mypy src/ --ignore-missing-imports

format:
	black src/ tests/ --line-length 100
	isort src/ tests/ --profile black

format-check:
	black src/ tests/ --check --line-length 100
	isort src/ tests/ --check-only --profile black

# ─── Testing ─────────────────────────────────────────────────────────────────
test:
	pytest tests/ -v --cov=src --cov-report=term-missing --cov-report=html

test-fast:
	pytest tests/ -v -m "not slow"

test-unit:
	pytest tests/ -v -k "unit"

# ─── Pipeline ────────────────────────────────────────────────────────────────
train:
	python -m src.pipeline.training_pipeline --config configs/pipeline_config.yaml

predict:
	python -m src.pipeline.inference_pipeline --config configs/pipeline_config.yaml

# ─── Docker ──────────────────────────────────────────────────────────────────
docker-build:
	docker build -t ml-pipeline:latest -f deployment/Dockerfile .

docker-run:
	docker-compose -f deployment/docker-compose.yml up -d

docker-stop:
	docker-compose -f deployment/docker-compose.yml down

# ─── Cleanup ─────────────────────────────────────────────────────────────────
clean:
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	rm -rf .pytest_cache/ .mypy_cache/ htmlcov/ .coverage
	rm -rf build/ dist/
