# Architecture Decision Records

Short records of the significant technical choices: context, decision and consequences. New decisions are appended; old ones are superseded, not rewritten.

---

## ADR-001: Offline fallbacks for every model

**Context.** BGE models and LLMs need network access and keys. A reviewer, a CI job or a sandbox may have neither.

**Decision.** Each model-backed stage has a dependency-free fallback behind the same interface: LSA embeddings, a lexical reranker and an extractive answerer. `auto` backends use the real model if it loads and log a warning when they fall back.

**Consequences.** + The whole system, tests and experiments run anywhere. − Results from the fallbacks are not representative of the real models, so every report states which backends produced it.

---

## ADR-002: Evidence-sentence relevance labels

**Context.** Chunk-id labels break when the chunking strategy changes, which would make the chunking experiment impossible.

**Decision.** Each question lists evidence sentences. A chunk is relevant if it contains one verbatim (after normalising case and punctuation).

**Consequences.** + One label set works for every chunker and index size. − A strategy that splits an evidence sentence across two chunks is penalised, and larger chunks look better on the metric even though they send more text to the LLM.

---

## ADR-003: Qdrant for vectors, BM25 in process

**Context.** Qdrant can store sparse vectors for hybrid search, but that needs a sparse model or a Qdrant-specific tokenizer.

**Decision.** Dense search runs in Qdrant (embedded, file-backed or server). BM25 is a small in-process implementation, and rank fusion (RRF or weighted) happens in Python.

**Consequences.** + No extra dependency, easy to unit test, identical behaviour with embedded and server Qdrant. − The BM25 index is rebuilt in memory on every change and is not shared between API replicas.

---

## ADR-004: LlamaIndex only where it adds something

**Context.** LlamaIndex covers loading, splitting, indexing and querying, but using all of it would hide the stages the experiments need to toggle.

**Decision.** Use `SemanticSplitterNodeParser` for semantic chunking (through an adapter so any KnowledgeFlow embedder works) and write the rest directly.

**Consequences.** + Every stage is visible, testable and individually switchable. − It is not a LlamaIndex pipeline end to end.

---

## ADR-005: Rule-based query analysis and decomposition

**Context.** An LLM call to classify and split every query adds latency and cost, and cannot run offline.

**Decision.** Rules classify the query and decompose it, and each decision lists its reasons. An LLM is only used to rewrite follow-up questions.

**Consequences.** + Instant, free, deterministic and explainable. − Phrasings the rules do not cover are searched as a single query. An LLM decomposer is listed under future work.

---

## ADR-006: Blend the fallback reranker with the first-stage score

**Context.** The first lexical reranker used only query/passage features and lowered MRR from 0.916 to 0.863 because it ranks on noise when the query's key words are absent.

**Decision.** Blend its normalised score 50/50 with the first-stage score, and keep the pure version in the experiment as an ablation row.

**Consequences.** + Recovers part of the loss (0.886) and keeps the negative result visible. − Still does not beat plain hybrid retrieval on this benchmark. The blend weight was chosen after looking at failures on the evaluation questions, so it is not a held-out result.

---

## ADR-007: MLflow on SQLite

**Context.** MLflow's file store is deprecated and recent versions refuse it by default.

**Decision.** `--mlflow` logs to `sqlite:///mlflow.db`. Without MLflow, runs are appended to `runs/experiments.jsonl`.

**Consequences.** + Works with current MLflow. − Metric names containing `@` are logged as `_at_` (MLflow rejects `@`).
