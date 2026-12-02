# Changelog

All notable changes are documented here. Format based on [Keep a Changelog](https://keepachangelog.com/).

## [1.0.0] – 2026-12-02

### Added

- Ingestion of PDF, DOCX, TXT and Markdown into section-aware documents with page numbers
- Fixed, recursive (section + sentence) and semantic (LlamaIndex) chunking
- Dense retrieval in Qdrant, in-process BM25, and hybrid fusion (RRF or weighted)
- BGE embeddings and BGE cross-encoder reranking, with offline LSA and lexical fallbacks
- Query analyzer, rewriter with glossary expansion and follow-up resolution, rule-based decomposition
- Adaptive planner that picks a retrieval plan per query
- Sentence-level context compression
- Anthropic, OpenAI and Ollama (Llama 3.1) clients, plus an extractive offline answerer
- Citation validation and enforcement; claim-level faithfulness check
- FastAPI service, Streamlit UI, Docker Compose, CI
- Evaluation suite: Recall@K, MRR, NDCG, faithfulness, answer F1, latency and token counts; MLflow tracking; optional RAGAS
- Sample corpus and a 46-question evaluation set
