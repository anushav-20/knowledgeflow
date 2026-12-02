.PHONY: install install-models test lint format check eval eval-bge corpus serve ui docker

install:          ## core + dev dependencies
	pip install -e ".[dev,ui,tracking]"

install-models:   ## BGE embeddings + BGE cross-encoder (needs access to huggingface.co)
	pip install -e ".[models]"

test:
	pytest --cov=knowledgeflow --cov-report=term-missing

lint:
	ruff check . && ruff format --check .

format:
	ruff check --fix . && ruff format .

check: lint test  ## everything CI runs

corpus:           ## regenerate the sample corpus and evaluation set
	python scripts/build_sample_corpus.py && python scripts/build_eval_set.py

eval:             ## run all experiments with the configured backends (offline fallbacks if no models)
	knowledgeflow eval --mlflow

eval-bge:         ## the same experiments with BGE embeddings and the BGE cross-encoder
	knowledgeflow eval --embedding bge --reranker bge --out docs/results/bge --mlflow

serve:
	knowledgeflow serve --reload

ui:
	streamlit run src/knowledgeflow/ui/streamlit_app.py

docker:
	docker compose up --build
