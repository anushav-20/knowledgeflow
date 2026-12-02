# Contributing

## Workflow

1. Create a branch from `main`: `feat/query-decomposer`, `fix/pdf-headings`, `docs/readme`.
2. Make your change with tests.
3. Run `make check`. It runs exactly what CI runs (ruff lint and format, tests with an 80% coverage gate).
4. Open a pull request using the checklist below.

Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/): `feat: add LLM decomposer`, `fix: keep page numbers for split sections`.

## Where does my code go?

| You're adding… | Put it in |
| --- | --- |
| A new file format | `ingestion/loaders.py` (add to `_LOADERS`) |
| A chunking strategy | `chunking/` + a branch in `build_chunker` |
| An embedding or reranker backend | `embeddings/` or `retrieval/reranker.py` + the factory |
| An LLM provider | `generation/llm.py` (plain `httpx`, accept a `client` so tests can mock it) |
| A pipeline stage | `pipeline.py`, with a switch in `PipelineConfig` |
| An experiment | `evaluation/experiments.py` and a table in `evaluation/report.py` |

## Conventions

- Type hints everywhere; `from __future__ import annotations`.
- Every stage must work offline (add a fallback) and have a unit test that needs no network.
- Do not report a metric you did not measure. Experiments must state which backends produced them.

## Pull request checklist

- [ ] `make check` passes
- [ ] New logic has unit tests
- [ ] If retrieval behaviour changed, `knowledgeflow eval` was re-run and `docs/EXPERIMENTS.md` updated
- [ ] No secrets, no real documents in `data/`
- [ ] Docs updated if behaviour or architecture changed
