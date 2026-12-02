# KnowledgeFlow: Enterprise-Grade Adaptive RAG System

[![CI](https://github.com/anushav-20/knowledgeflow/actions/workflows/ci.yml/badge.svg)](https://github.com/anushav-20/knowledgeflow/actions/workflows/ci.yml)
![Tests](https://img.shields.io/badge/tests-116%20passing-brightgreen)
![Coverage](https://img.shields.io/badge/coverage-95%25-brightgreen)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Qdrant](https://img.shields.io/badge/Qdrant-DC244C?logo=qdrant&logoColor=white)
![LlamaIndex](https://img.shields.io/badge/LlamaIndex-semantic%20chunking-black)

KnowledgeFlow is a knowledge assistant that lets an organisation upload documents (PDF, DOCX, TXT, Markdown) and ask questions across them. Unlike a basic RAG chatbot, it **decides how to retrieve** based on how hard the question is, and it shows its work: every answer has citations, a faithfulness check and a full pipeline trace.

It has four parts:

1. **RAG pipeline:** ingestion, three chunking strategies, hybrid retrieval (Qdrant + BM25), reranking, query rewriting and decomposition, context compression, grounded generation, citations and hallucination checks.
2. **Backend API (`/api`):** FastAPI with upload, document management and query endpoints.
3. **Streamlit UI:** chat with sources, faithfulness and the pipeline trace.
4. **Evaluation harness:** Recall@K, MRR, NDCG, faithfulness, latency and token counts, with MLflow tracking and optional RAGAS.

> **Stack:** Python · LlamaIndex · Qdrant · BM25 · BGE embeddings and BGE reranker · FastAPI · Streamlit · MLflow · RAGAS · pytest · ruff · GitHub Actions · Docker

**Runs with or without models:**

| Mode | What runs | Use it for |
| --- | --- | --- |
| **Offline** (default fallback) | LSA embeddings, lexical reranker, extractive answerer. No downloads, no API key | Trying it, tests, CI |
| **Full** | BGE embeddings + BGE cross-encoder + an LLM (Claude, GPT or local Llama 3.1 through Ollama) | Real use |

`auto` backends use the real model when it loads and fall back with a warning otherwise.

> **About the numbers in this README.** The experiment results below were produced in the offline mode on a small synthetic corpus, because the sandbox that built this project could not download BGE or call an LLM. They are real measurements, but they are not BGE or LLM numbers. See [Results](#results) and [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) for exactly what was and was not measured.

---

## Contents

- [Why I built this](#why-i-built-this)
- [Screenshots](#screenshots)
- [Features](#features)
- [How it works (diagrams)](#how-it-works)
- [Quick start](#quick-start)
- [Using the API](#using-the-api)
- [Results](#results)
- [Scripts](#scripts)
- [Project structure](#project-structure)
- [Architecture](#architecture)
- [Testing](#testing)
- [Security](#security)
- [Deployment](#deployment)
- [Configuration](#configuration)
- [Extending the project](#extending-the-project)
- [Future improvements](#future-improvements)
- [Further documentation](#further-documentation)

---

## Why I built this

Most RAG demos embed chunks, take the top 5 and call an LLM. That works until the question is "What is the leave policy, and how does it differ for employees who have completed one year?" (two questions, two sections, two documents) or "What does `FLW-4290` mean?" (an exact identifier a dense model may miss). I wanted to build the parts a production system needs and measure whether each one helps:

- **Adaptive retrieval:** a query analyzer picks a plan, so simple lookups stay cheap and multi-part questions get decomposed.
- **Hybrid retrieval and reranking:** dense and keyword search fused with RRF, then a cross-encoder.
- **Grounding you can check:** every sentence carries a citation to a document, section and page, and a claim-level check flags unsupported statements.
- **Measured, not claimed:** an experiment suite compares retrieval modes, reranking, chunking, query transformation and compression, with confidence intervals. It also reports the results that did **not** show an improvement.

## Screenshots

| Home | Comparative answer with citations |
| --- | --- |
| ![Home](docs/screenshots/home.webp) | ![Answer](docs/screenshots/answer.webp) |

| Pipeline trace (strategy, compression, timings) |
| --- |
| ![Trace](docs/screenshots/trace.webp) |

The answer above comes from the offline extractive answerer. With an LLM the same pipeline writes a synthesised comparison instead of quoting sentences.

## Features

| Feature | What it does |
| --- | --- |
| **Intelligent ingestion** | PDF (per page), DOCX (heading styles and tables), TXT and Markdown into sections with heading and page; content-hash ids make re-uploads idempotent |
| **Semantic chunking** | `recursive` (section → sentence, with overlap), `semantic` (LlamaIndex `SemanticSplitterNodeParser` over any embedder) and a `fixed` baseline; chunks are embedded with their document and section name |
| **Hybrid retrieval** | Qdrant dense search + in-process BM25, fused with Reciprocal Rank Fusion or a weighted score |
| **Query transformation** | Filler removal, follow-up resolution from chat history, glossary expansion, optional LLM rewrite, rule-based decomposition of multi-part and comparative questions |
| **Reranking** | BGE cross-encoder (`BAAI/bge-reranker-base`), lexical fallback |
| **Adaptive RAG** | Query type and complexity choose the plan (see the table below); every choice lists its reasons |
| **Context compression** | Scores every sentence (idf coverage + embedding similarity), drops irrelevant sentences and chunks |
| **Citations** | `[n]` markers validated against real passages (invented ones removed), missing ones added, mapped to document, section and page |
| **Hallucination detection** | Claim-level support check with number matching, optional LLM judge, optional stripping of unsupported sentences |
| **Evaluation** | Recall@K, MRR, NDCG@K, precision, answer F1, faithfulness, latency percentiles, token counts, bootstrap confidence intervals, MLflow, RAGAS |

**Plan chosen by the adaptive planner**

| Query type | Example | Plan |
| --- | --- | --- |
| chitchat | "hello" | no retrieval |
| lookup | "What does FLW-4290 mean?" | hybrid, 10 candidates, BM25 weighted up for identifiers, no rerank, top 3 |
| standard | a single question needing context | hybrid, 20 candidates, rerank, top 5 |
| comparative / multi-part | "…and how does it differ for…" | decompose into sub-questions, hybrid and rerank for each, merge, top 8 |

## How it works

### 1. The pipeline

```mermaid
flowchart LR
    U([User query]) --> A[Query analyzer<br/>complexity + type]
    A --> P{Adaptive plan}
    P --> RW[Rewrite · expand · decompose]
    RW --> HY[Hybrid retriever<br/>Qdrant + BM25 + RRF]
    HY --> RR[Cross-encoder<br/>reranker]
    RR --> CC[Context<br/>compression]
    CC --> LLM[LLM or extractive<br/>generator]
    LLM --> CI[Citations]
    CI --> FC[Faithfulness check]
    FC --> OUT([Answer + sources + trace])
    D[(Documents<br/>PDF · DOCX · TXT · MD)] --> IN[Ingest · chunk · embed]
    IN --> HY
```

### 2. Ingestion

```mermaid
flowchart LR
    F[Uploaded file] --> L{Format}
    L -->|PDF| L1[pypdf: text per page]
    L -->|DOCX| L2[python-docx: headings, tables]
    L -->|TXT / MD| L3[heading rules]
    L1 & L2 & L3 --> S[Sections<br/>heading · text · page]
    S --> C[Chunker<br/>fixed · recursive · semantic]
    C --> E[Embed<br/>doc + section + text]
    E --> Q[(Qdrant)]
    C --> B[(BM25 index)]
```

### 3. A multi-part question

"What is the company's leave policy, and how does it differ for employees who have completed one year?"

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant AN as Analyzer
    participant RW as Rewriter
    participant RT as Retriever
    participant RK as Reranker
    participant GN as Generator
    User->>AN: question
    AN-->>RW: comparative, complexity 0.75
    RW->>RW: split into 2 sub-questions<br/>"it" becomes "the company's leave policy"
    RW->>RT: sub-question 1 + sub-question 2 + full question
    RT-->>RK: 20 candidates each (dense + BM25, RRF)
    RK-->>GN: top passages per query, merged with RRF
    GN-->>User: answer with [n] citations
    Note over GN,User: faithfulness check flags unsupported claims
```

## Quick start

Requires **Python 3.10+**.

### 1. Try it offline (no downloads, no API key)

```bash
pip install -e ".[dev,ui,tracking]"
knowledgeflow ingest data/sample_corpus
knowledgeflow ask "What is the company's leave policy, and how does it differ for employees who have completed one year?"
```

### 2. API and UI

```bash
knowledgeflow serve                      # http://localhost:8000/docs
streamlit run src/knowledgeflow/ui/streamlit_app.py   # http://localhost:8501
```

### 3. Use the real models

```bash
pip install -e ".[models]"               # BGE embeddings + BGE cross-encoder (needs access to huggingface.co)
export ANTHROPIC_API_KEY=...             # or OPENAI_API_KEY, or run Ollama with `ollama pull llama3.1`
knowledgeflow ingest data/sample_corpus
```

`KF_LLM_BACKEND=auto` picks Anthropic if its key is set, then OpenAI, then a reachable Ollama server, and otherwise uses the offline extractive answerer.

### 4. Everything in Docker (Qdrant + API + UI)

```bash
docker compose up --build                       # offline-capable image
WITH_MODELS=1 docker compose up --build         # bundles BGE embeddings and the BGE reranker
# UI → http://localhost:8501   API → http://localhost:8000/docs   Qdrant → http://localhost:6333/dashboard
```

## Using the API

```bash
curl -F "files=@data/sample_corpus/leave_management_policy.docx" localhost:8000/api/documents

curl -s localhost:8000/api/query -H 'content-type: application/json' \
  -d '{"question": "How many sick days are included each year?"}'
```

The response contains `answer`, `citations` (document, section, page, snippet), `strategy`, `analysis`, `rewritten`, `sub_queries`, `retrieved`, `compression`, `faithfulness`, `timings_ms` and `tokens`. See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md#7-api) for all endpoints.

## Results

Run `knowledgeflow eval` to reproduce everything below (about 10 seconds). Raw output: [`docs/results/experiments.json`](docs/results/experiments.json). Full tables with confidence intervals and per-question-type breakdowns: [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

**Setup:** 13 fictional documents (79 chunks), 46 hand-written questions (43 answerable, 3 not). Measured with the **offline** backends: LSA embeddings, lexical reranker, extractive answerer. **BGE and LLM numbers are not in this repo yet**; run `make eval-bge` to produce them.

| Experiment | Result |
| --- | --- |
| **Hybrid vs vector vs BM25** | MRR 0.916 (hybrid RRF) vs 0.904 for either alone. Intervals overlap, so no significant difference on this corpus |
| **Reranking** | The offline lexical reranker did **not** help (MRR 0.916 → 0.886; 0.863 without the first-stage blend). The BGE cross-encoder is unmeasured |
| **Chunking** | Fixed 40-word chunks are clearly worse (Recall@5 0.863 vs 0.977). Fixed 110, recursive and semantic are within noise of each other |
| **Query transformation** | No measurable retrieval gain (MRR 0.886 → 0.890) |
| **Context compression** | Context tokens **-49%** (147 → 75) and context precision 0.31 → 0.52, losing evidence on about 2 points of questions (0.953 → 0.930) |
| **Adaptive vs always-full** | 37 of 46 questions took the cheap lookup plan; 16% fewer context tokens (89 → 75) with the same evidence in context |
| **Faithfulness** | Not informative offline: the extractive answerer copies the context, so it cannot hallucinate |
| **RAGAS** | Implemented (`knowledgeflow eval --ragas`) but needs a judge LLM; **not run** |

Recall@5 is 0.95 to 0.98 for almost every configuration, so this benchmark is near its ceiling and cannot separate retrieval strategies well. It is useful for catching regressions and for showing the trade-offs (compression, chunk size), not as proof that one strategy beats another.

## Scripts

| Command | Description |
| --- | --- |
| `make install` | Install with dev, UI and tracking extras |
| `make install-models` | Add BGE embeddings and reranker (`sentence-transformers`) |
| `make test` | Tests with coverage (fails under 80%) |
| `make lint` / `make format` | ruff lint and format |
| `make check` | **Everything CI runs**: lint → format check → tests |
| `make eval` | All experiments with the configured backends, logged to MLflow |
| `make eval-bge` | The same with BGE embeddings and the BGE cross-encoder |
| `make corpus` | Regenerate the sample corpus and evaluation set |
| `knowledgeflow ingest / ask / eval / serve` | CLI |
| `mlflow ui --backend-store-uri sqlite:///mlflow.db` | Browse logged experiment runs |

## Project structure

```
src/knowledgeflow/
├── ingestion/      # PDF, DOCX, TXT, MD loaders → sections with heading and page
├── chunking/       # fixed, recursive, semantic (LlamaIndex)
├── embeddings/     # BGE, LSA (offline), hashing (tests)
├── retrieval/      # index (registry + BM25 + Qdrant), hybrid fusion, retriever, rerankers
├── query/          # analyzer, rewriter, decomposition
├── generation/     # LLM clients (Anthropic, OpenAI, Ollama), answerers, citations
├── verification/   # faithfulness check
├── evaluation/     # metrics, experiments, report, MLflow tracking, RAGAS
├── api/            # FastAPI app
├── ui/             # Streamlit app
├── adaptive.py     # query type → retrieval plan
├── compression.py  # context compression
├── pipeline.py     # KnowledgeFlow: the whole flow + trace
└── cli.py
data/sample_corpus/ # 13 fictional documents (TXT, MD, DOCX, PDF)
data/eval/qa.jsonl  # 46 questions with evidence sentences
scripts/            # builds the corpus and the evaluation set
tests/              # 116 tests
docs/               # ARCHITECTURE, DECISIONS, EXPERIMENTS, results, screenshots
```

## Architecture

Every stage sits behind a switch in `PipelineConfig`, which is how the experiments isolate one change at a time. Models are behind small interfaces (`Embedder`, `Reranker`, `LLM`, `Answerer`), each with an offline fallback.

The knowledge base is a chunk registry (JSONL), an in-process BM25 index and a Qdrant collection (embedded, file-backed or server), kept in sync by `KnowledgeIndex`. A deeper write-up with the query flow diagram, the planner table, decomposition rules and the faithfulness method is in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), and the reasoning behind the main choices is in [`docs/DECISIONS.md`](docs/DECISIONS.md).

## Testing

**116 tests, 95% line coverage** (CI gate: 80%). Nothing needs a network:

| Layer | Examples |
| --- | --- |
| **Ingestion** | All four formats, headings, PDF page numbers, empty and unsupported files, content-hash ids |
| **Chunking** | Overlap, sentence integrity, section boundaries, the LlamaIndex semantic splitter, and a test that every labelled evidence sentence survives chunking of the PDF and DOCX files |
| **Retrieval** | BM25 maths, RRF and weighted fusion, hybrid ranks, index add / remove / re-ingest / persist, reranker blending |
| **Query** | Complexity classification, every decomposition rule, glossary expansion, history, LLM rewrite fallback |
| **Generation** | Citation validation and enforcement, extractive answerer, Anthropic / OpenAI / Ollama request shapes with a mocked HTTP transport, retries |
| **Faithfulness** | Supported vs unsupported claims, wrong numbers, LLM judge override and outage |
| **Pipeline** | The headline comparative question, cross-document comparison, chitchat, abstention, empty index, config switches |
| **Evaluation** | Metrics checked by hand (NDCG against a worked example), dataset consistency, the whole experiment suite, MLflow logging |
| **API and CLI** | Upload / list / delete, validation, size limit, path stripping, API key, trace response |

```bash
make test
```

The LLM clients are tested against mocked responses only. They were **not** exercised against the live Anthropic, OpenAI or Ollama services while building this.

## Security

- **Uploads:** extension allow-list, size limit (`KF_MAX_UPLOAD_MB`), file names reduced to their base name, files parsed in memory and never written to disk under their original name, parse failures return a generic error.
- **API key:** if `KF_API_KEY` is set, every route except `/api/health` needs the `X-API-Key` header (constant-time comparison). There is no user system, so this is a shared secret, not multi-tenant access control.
- **Prompt injection:** the prompt confines the model to numbered passages and the citation validator removes markers that don't point at a real passage, but a malicious document can still try to steer the model. Treat uploaded documents as untrusted if users can upload anything.
- **Secrets:** read from the environment only. `.env` is git-ignored and `.env.example` is documented.
- **Container:** runs as a non-root user with `/data` as the only writable path.

## Deployment

| Target | How |
| --- | --- |
| **Docker Compose** | `docker compose up --build` runs Qdrant, the API and the UI |
| **AWS (ECS Fargate)** | Push the image to ECR, run `api` and `ui` as two Fargate services behind an Application Load Balancer, use an EFS volume mounted at `/data`, and either Qdrant Cloud or a Qdrant container with an EBS/EFS volume. Set `KF_QDRANT_URL`, the LLM key (from Secrets Manager) and `KF_API_KEY` as task environment variables. Use the `WITH_MODELS=1` image so BGE is baked in |
| **Single EC2 instance** | Install Docker, clone the repo and run `docker compose up -d`. Put a reverse proxy with TLS in front of ports 8000 and 8501 |

I have **not deployed this to AWS**; the steps above are the intended setup, not a tested one.

**CI** (`.github/workflows/ci.yml`) runs on every push and pull request: ruff lint and format check, tests with the coverage gate on Python 3.10 and 3.12, the full experiment suite (results uploaded as an artifact) and a Docker build with a health-check smoke test.

## Configuration

All settings are `KF_*` environment variables (see [`.env.example`](.env.example)):

| Variable | Default | Purpose |
| --- | --- | --- |
| `KF_EMBEDDING_BACKEND` | `auto` | `auto`, `bge`, `lsa`, `hashing` (`auto` falls back to `lsa` with a warning) |
| `KF_RERANKER_BACKEND` | `auto` | `auto`, `bge`, `lexical`, `none` |
| `KF_LLM_BACKEND` | `auto` | `auto`, `anthropic`, `openai`, `ollama`, `extractive` |
| `KF_QDRANT_URL` / `KF_QDRANT_PATH` | unset / `./storage/qdrant` | Qdrant server, or an embedded file-backed store |
| `KF_CHUNKING` | `recursive` | `fixed`, `recursive`, `semantic` |
| `KF_CHUNK_WORDS` / `KF_CHUNK_OVERLAP_WORDS` | `110` / `20` | Chunk size in words |
| `KF_TOP_K` | `5` | Passages passed to the generator |
| `KF_ABSTAIN_COVERAGE` | `0.05` | Off-topic guard threshold |
| `KF_API_KEY` | unset | Require `X-API-Key` on the API |

## Extending the project

- **New file format:** add a loader function to `_LOADERS` in `ingestion/loaders.py`.
- **New LLM provider:** subclass `LLM` in `generation/llm.py` and add it to `build_llm`.
- **Domain vocabulary:** pass your own glossary to `QueryRewriter(glossary=...)`.
- **New experiment:** add a block to `ExperimentRunner.run_all` and a table to `evaluation/report.py`.
- **Your own evaluation set:** write a JSONL file in the format of `data/eval/qa.jsonl` and run `knowledgeflow eval --corpus <dir> --qa <file>`.

## Future improvements

In priority order:

1. **Run the BGE and LLM experiments** and add them next to the offline ones, including RAGAS. The harness is ready; the numbers are missing.
2. **A harder benchmark:** a larger corpus with near-duplicate distractors, or a public set such as BEIR, because the current one is near its ceiling.
3. **LLM-based decomposition and query classification** for phrasings the rules miss.
4. **Qdrant sparse vectors** (for example SPLADE or BM42) so hybrid search runs inside Qdrant and the BM25 index is shared across replicas.
5. **Better abstention:** use the cross-encoder score as the evidence signal instead of lexical coverage.
6. **Access control:** per-user or per-team document permissions and authentication.
7. **Streaming answers** and OCR for scanned PDFs.

## Further documentation

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md): modules, query flow, planner, decomposition rules, faithfulness method, API
- [`docs/DECISIONS.md`](docs/DECISIONS.md): architecture decision records
- [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md): every experiment table, with caveats and interpretation
- [`CONTRIBUTING.md`](CONTRIBUTING.md): workflow, conventions and the pull request checklist
- [`CHANGELOG.md`](CHANGELOG.md)
