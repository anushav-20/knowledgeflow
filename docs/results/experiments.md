## Environment

| Setting | Value |
| --- | ---: |
| kf_version | `1.0.0` |
| python | `3.13.18` |
| embedder | `lsa` |
| reranker | `lexical` |
| answerer | `extractive (no LLM)` |
| documents | `13` |
| chunks_recursive | `79` |
| questions | `46` |
| answerable | `43` |
| unanswerable | `3` |

## E1. Retrieval mode

| Configuration | R@1 | R@3 | R@5 | R@10 | MRR | NDCG@10 | p50 ms | p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 only | 0.790 | 0.938 | 0.977 | 0.977 | 0.904 | 0.921 | 0.0 | 0.1 |
| Vector only (Qdrant) | 0.790 | 0.938 | 0.971 | 0.977 | 0.904 | 0.920 | 1.1 | 1.2 |
| Hybrid, RRF | 0.813 | 0.938 | 0.977 | 0.977 | 0.916 | 0.929 | 1.7 | 1.8 |
| Hybrid, weighted (alpha=0.5) | 0.813 | 0.938 | 0.977 | 0.977 | 0.916 | 0.930 | 1.4 | 1.7 |

| Configuration | Recall@5 (95% CI) | MRR (95% CI) | NDCG@10 (95% CI) |
| --- | ---: | ---: | ---: |
| BM25 only | 0.977 (0.93–1.00) | 0.904 (0.83–0.97) | 0.921 (0.85–0.98) |
| Vector only (Qdrant) | 0.971 (0.92–1.00) | 0.904 (0.82–0.97) | 0.920 (0.85–0.97) |
| Hybrid, RRF | 0.977 (0.93–1.00) | 0.916 (0.84–0.98) | 0.929 (0.86–0.98) |
| Hybrid, weighted (alpha=0.5) | 0.977 (0.93–1.00) | 0.916 (0.84–0.98) | 0.930 (0.86–0.98) |

MRR by question type:

| Configuration | comparative (n=5) | keyword (n=9) | multi_part (n=4) | paraphrase (n=25) |
| --- | ---: | ---: | ---: | ---: |
| BM25 only | 1.00 | 0.93 | 0.80 | 0.89 |
| Vector only (Qdrant) | 1.00 | 0.93 | 0.80 | 0.89 |
| Hybrid, RRF | 1.00 | 0.93 | 0.80 | 0.91 |
| Hybrid, weighted (alpha=0.5) | 1.00 | 0.93 | 0.80 | 0.91 |

## E2. Reranking

| Configuration | R@1 | R@3 | R@5 | R@10 | MRR | NDCG@10 | p50 ms | p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Hybrid, no reranking | 0.813 | 0.938 | 0.977 | 0.977 | 0.916 | 0.929 | 1.3 | 1.4 |
| + lexical reranker alone (ablation) | 0.743 | 0.892 | 0.953 | 0.953 | 0.863 | 0.883 | 1.9 | 2.4 |
| + reranker (lexical) | 0.766 | 0.915 | 0.977 | 0.977 | 0.886 | 0.908 | 2.0 | 3.9 |

| Configuration | Recall@5 (95% CI) | MRR (95% CI) | NDCG@10 (95% CI) |
| --- | ---: | ---: | ---: |
| Hybrid, no reranking | 0.977 (0.93–1.00) | 0.916 (0.84–0.98) | 0.929 (0.86–0.98) |
| + lexical reranker alone (ablation) | 0.953 (0.88–1.00) | 0.863 (0.77–0.95) | 0.883 (0.80–0.95) |
| + reranker (lexical) | 0.977 (0.93–1.00) | 0.886 (0.80–0.96) | 0.908 (0.84–0.97) |

## E3. Chunking strategy

| Configuration | R@1 | R@3 | R@5 | R@10 | MRR | NDCG@10 | p50 ms | p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed, 110 words | 0.812 | 0.953 | 0.977 | 1.000 | 0.923 | 0.940 | 2.8 | 7.3 |
| Fixed, 40 words | 0.651 | 0.812 | 0.863 | 0.867 | 0.812 | 0.836 | 2.7 | 3.0 |
| Recursive (section + sentence), 110 words | 0.766 | 0.915 | 0.977 | 0.977 | 0.886 | 0.908 | 2.0 | 5.3 |
| Semantic (LlamaIndex splitter) | 0.776 | 0.948 | 0.977 | 0.977 | 0.886 | 0.908 | 2.4 | 3.3 |

| Strategy | Chunks | Mean words | Max words |
| --- | ---: | ---: | ---: |
| Fixed, 110 words | 24 | 83 | 110 |
| Fixed, 40 words | 57 | 37 | 40 |
| Recursive (section + sentence), 110 words | 79 | 23 | 64 |
| Semantic (LlamaIndex splitter) | 39 | 46 | 170 |

## E4. Query transformation

| Configuration | R@1 | R@3 | R@5 | R@10 | MRR | NDCG@10 | p50 ms | p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw question | 0.766 | 0.915 | 0.977 | 0.977 | 0.886 | 0.908 | 2.7 | 3.0 |
| + rewrite and glossary expansion | 0.766 | 0.938 | 0.953 | 0.977 | 0.890 | 0.910 | 2.0 | 2.3 |
| + rewrite + decomposition | 0.766 | 0.929 | 0.944 | 0.977 | 0.890 | 0.907 | 2.1 | 6.5 |
| Adaptive (plan chosen per query) | 0.790 | 0.929 | 0.944 | 0.977 | 0.902 | 0.915 | 1.3 | 6.3 |

MRR by question type:

| Configuration | comparative (n=5) | keyword (n=9) | multi_part (n=4) | paraphrase (n=25) |
| --- | ---: | ---: | ---: | ---: |
| Raw question | 1.00 | 0.93 | 0.80 | 0.86 |
| + rewrite and glossary expansion | 1.00 | 0.93 | 0.78 | 0.87 |
| + rewrite + decomposition | 1.00 | 0.93 | 0.78 | 0.87 |
| Adaptive (plan chosen per query) | 1.00 | 0.93 | 0.78 | 0.89 |

## E5. Context compression

| Configuration | Evidence in context | Context precision | Answer F1 | Faithfulness | Relevancy (proxy) | False abstain | Context tokens | Input tokens | p50 ms | p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Without compression | 0.953 | 0.309 | 0.504 | 1.000 | 0.871 | 0.000 | 147 | 160 | 2.2 | 8.2 |
| With compression | 0.930 | 0.522 | 0.507 | 1.000 | 0.871 | 0.000 | 75 | 89 | 3.7 | 9.7 |

## E6. Adaptive vs always-full pipeline

| Configuration | Evidence in context | Context precision | Answer F1 | Faithfulness | Relevancy (proxy) | False abstain | Context tokens | Input tokens | p50 ms | p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Always full (hybrid + rerank + compress) | 0.930 | 0.461 | 0.489 | 1.000 | 0.879 | 0.000 | 89 | 102 | 4.6 | 6.4 |
| Adaptive | 0.930 | 0.522 | 0.507 | 1.000 | 0.871 | 0.000 | 75 | 89 | 3.8 | 10.4 |

Strategies chosen by the adaptive planner over all questions: `comparative`: 6, `lookup`: 37, `multi_part`: 2, `standard`: 1
