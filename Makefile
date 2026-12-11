PYTHON ?= .venv/bin/python
PYTEST ?= .venv/bin/pytest
RUFF ?= .venv/bin/ruff
UVICORN ?= .venv/bin/uvicorn
FAST ?= --fast

.PHONY: setup data splits train eval robustness explain app frontend frontend-build docker-up test lint paper

setup:
	uv venv .venv
	uv pip install --python .venv/bin/python -e ".[dev]"

data:
	$(PYTHON) scripts/download_data.py medmnist --size 64
	$(PYTHON) scripts/download_data.py medmnist --check

splits:
	$(PYTHON) scripts/make_splits.py --dataset all --check

train:
	$(PYTHON) experiments/01_train_baselines.py $(FAST)

eval:
	$(PYTHON) experiments/02_eval_under_perturbation.py $(FAST)

robustness:
	$(PYTHON) experiments/03_explanation_consistency.py $(FAST)

explain:
	$(PYTHON) experiments/04_faithfulness_tests.py $(FAST)
	$(PYTHON) experiments/05_ablations.py $(FAST)

app:
	$(UVICORN) app.backend.main:app --host 0.0.0.0 --port 8000 --reload

frontend:
	cd app/frontend && npm run dev

frontend-build:
	cd app/frontend && npm run build

docker-up:
	docker compose up --build

paper:
	$(PYTHON) scripts/generate_paper_assets.py

test:
	$(PYTEST) tests/

lint:
	$(RUFF) check src/ scripts/ experiments/ app/backend/ tests/
	$(RUFF) format --check src/ scripts/ experiments/ app/backend/ tests/
