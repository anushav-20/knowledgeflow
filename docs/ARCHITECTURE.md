# Architecture

This is the deeper reference for someone about to change the code. The [README](../README.md) gives the overview.

## 1. Goals

1. **Every stage is swappable and measurable**: each pipeline stage has a switch, so an experiment can turn it on or off alone.
2. **Runs with no model downloads and no API key** (offline fallbacks), and uses the real models (BGE, an LLM) when they are available.
3. **Answers are grounded**: every sentence cites a passage, and a separate check flags unsupported claims.
4. **Explainable**: every response carries a trace of what was decided and how long each stage took.

## 2. Modules

```
src/knowledgeflow/
├── ingestion/     loaders.py       PDF, DOCX, TXT, MD -> Document(sections: heading, text, page)
├── chunking/      fixed, recursive, semantic (LlamaIndex SemanticSplitterNodeParser)
├── embeddings/    BGE (sentence-transformers), LSA (offline), hashing (tests)
├── retrieval/     index.py (registry + BM25 + Qdrant), bm25.py, hybrid.py (RRF, weighted),
│                  retriever.py, reranker.py (BGE cross-encoder, lexical fallback)
├── query/         analyzer.py (complexity), rewriter.py (rewrite, glossary expansion, decomposition)
├── adaptive.py    query type -> RetrievalPlan
├── compression.py sentence-level context compression
├── generation/    llm.py (Anthropic, OpenAI, Ollama), answerer.py (LLM or extractive), citations.py
├── verification/  faithfulness.py (claim-level support check)
├── pipeline.py    KnowledgeFlow: wires the stages together and records the trace
├── evaluation/    metrics, dataset, experiments, report, tracking (MLflow), ragas_eval
├── api/app.py     FastAPI service
└── ui/            Streamlit front end
```

Dependencies point downwards: `pipeline` uses everything, `evaluation` uses `pipeline`, and nothing imports `api`, `ui` or `evaluation` from below.

## 3. Index

`KnowledgeIndex` keeps three things in sync: a chunk registry (persisted as `registry.jsonl`), a BM25 index (rebuilt on every change, it is cheap) and a Qdrant collection (embedded, file-backed or a server).

- Chunks are embedded as `"<document> | <section>: <text>"` (contextual chunking), so headings and file names help retrieval.
- Pretrained embedders (BGE) upsert only new chunks. The LSA embedder learns from the corpus, so adding or removing a document refits it and re-embeds everything.
- Document ids are content hashes, so uploading the same file twice replaces it instead of duplicating it.

## 4. Query flow

```mermaid
flowchart TD
    Q[Question] --> A[QueryAnalyzer<br/>type + complexity + reasons]
    A --> P[AdaptivePlanner<br/>RetrievalPlan]
    P -->|chitchat| X[Canned reply, no retrieval]
    P --> R[QueryRewriter<br/>filler, history, glossary]
    R --> D{Decompose?}
    D -->|yes| S[Sub-questions]
    D -->|no| S1[One query]
    S --> H
    S1 --> H[Hybrid retrieval<br/>Qdrant + BM25 + RRF]
    H --> RR{Rerank?}
    RR -->|yes| C1[Cross-encoder per query]
    RR -->|no| C2[Top-k]
    C1 --> M[RRF merge across sub-queries]
    C2 --> M
    M --> G{Evidence coverage<br/>above floor?}
    G -->|no| N[Abstain]
    G -->|yes| K[Context compression]
    K --> L[Generator<br/>LLM or extractive]
    L --> CI[Citations: validate and enforce]
    CI --> F[Faithfulness check]
    F --> O[Answer + citations + trace]
```

### Plans chosen by the adaptive planner

| Query type | Detected by | Plan |
| --- | --- | --- |
| chitchat | greeting regex | no retrieval |
| lookup | identifier (`POL-HR-014`) or short single-fact question | hybrid, 10 candidates, BM25 weight 1.5 if an identifier is present, no rerank, top 3 |
| standard | everything else | hybrid, 20 candidates, rerank, top 5 |
| comparative | "differ", "compare", "between X and Y", "versus" | decompose, hybrid per sub-question, rerank, top 8 |
| multi_part | several questions joined by "and" | same as comparative |

### Decomposition rules

`decompose()` is rule-based so it is fast, free and testable: it splits on "and how/what/...", resolves a pronoun in the later clause using the first clause's subject, splits "between A and B" and "A versus B" into one query per side (copying a shared year), and splits "differ in X and Y" per aspect. If nothing matches the question is searched as is.

## 5. Evidence coverage guard

Before generating, the pipeline computes the idf-weighted share of the question's terms found in the top three chunks. Below `KF_ABSTAIN_COVERAGE` (default 0.05) it answers "I could not find this" without calling the LLM. It is only an off-topic guard: paraphrased questions have words absent from the documents, so a higher threshold rejects valid questions. With an LLM the prompt's refusal rule does the real work.

## 6. Faithfulness check

Each answer sentence (markers removed) is compared to every context sentence and every pair of adjacent sentences. Score = best fraction of the claim's content terms found; a figure in the claim that is not in the window halves the score. Below the threshold the claim is flagged. If an LLM is configured it also judges each claim, and a claim counts as supported only if both agree. `strip_unsupported` removes flagged sentences from the answer.

Limits: the lexical check cannot catch a paraphrased contradiction, which is what the LLM judge is for.

## 7. API

| Method and path | Purpose |
| --- | --- |
| `GET /api/health` | status, document and chunk counts, active embedder, reranker and LLM |
| `GET /api/documents` | list indexed documents |
| `POST /api/documents` | upload one or more files (multipart); returns `indexed` and per-file `errors` |
| `DELETE /api/documents/{id}` | remove a document |
| `POST /api/query` | ask a question; returns the answer, citations and the full trace |

Interactive docs are at `/docs`. If `KF_API_KEY` is set, every route except `/api/health` requires the `X-API-Key` header.

## 8. Deployment

`docker compose up --build` runs Qdrant, the API and the UI. See the README for AWS notes.
