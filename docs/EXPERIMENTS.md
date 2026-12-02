# Experiments

Every number here is produced by `knowledgeflow eval` (see [`src/knowledgeflow/evaluation/experiments.py`](../src/knowledgeflow/evaluation/experiments.py)) and the raw output is in [`results/experiments.json`](results/experiments.json). Nothing was edited by hand.

## Read this first: what these results are and are not

- **Offline configuration.** They were produced in a sandbox with no access to Hugging Face, so the dense model was the **LSA embedder** (TF-IDF + SVD fitted on the corpus) and the reranker was the **lexical reranker** (a dependency-free stand-in), not BGE. The answerer was the **extractive** one, not an LLM. The pipeline code is identical; only the models differ. To measure the real BGE stack run `make eval-bge` (results go to `docs/results/bge/`).
- **Small, synthetic benchmark.** 13 fictional documents (79 chunks), 46 hand-written questions (43 answerable, 3 not). It is a fixture for comparing configurations, not a claim about performance on real enterprise data. Recall@5 is near the ceiling for every configuration, so most differences are inside the 95% bootstrap intervals shown. Treat a difference as real only if the intervals clearly separate.
- **Relevance labels** are evidence sentences: a chunk is relevant if it contains one verbatim, so labels are valid for every chunking strategy. A strategy that cuts an evidence sentence in two is penalised.
- **Glossary caveat (E4).** The query-expansion glossary was written after I had seen the questions. Treat any lift from it as optimistic, not held out.
- **Tokens** are estimated at about 4 characters per token (the extractive answerer reports no real usage). Latency is single-process wall time on a 4-core sandbox with everything local, so absolute milliseconds say little about a deployment with a real cross-encoder or LLM call.
- **RAGAS** needs a judge LLM and was not run here. `knowledgeflow eval --ragas` is implemented and its API calls are checked against ragas 0.4, but there are no RAGAS numbers in this repo. The "Relevancy (proxy)" column is the cosine between question and answer embeddings, which is not RAGAS answer relevancy.

## Findings

1. **Hybrid vs single retriever (E1).** Hybrid RRF has the best MRR (0.916 vs 0.904 for BM25 or vector alone) but the intervals overlap almost completely, so this benchmark cannot show hybrid is better. The LSA vector model only knows word relationships from this tiny corpus, so it behaves much like BM25 here. The expected dense-versus-sparse gap on paraphrases needs a pretrained model (BGE) and a larger corpus.
2. **Reranking (E2): a negative result.** The lexical reranker does not improve on plain hybrid retrieval (MRR 0.916 to 0.886). Used alone (ablation) it is worse (0.863), because when the query's key words are absent from every passage it ranks on noise. I added a blend with the first-stage score, which recovers part of the loss, but it still does not beat the baseline. This says nothing about the BGE cross-encoder, which was not measured.
3. **Chunking (E3).** Very small fixed windows are clearly worst (Fixed-40 Recall@5 0.863 vs 0.977, with non-overlapping intervals). Fixed-110 scores nominally highest (MRR 0.923) but its chunks average 83 words and often span several sections, which makes "contains the evidence" easier while sending more text to the LLM. Structure-aware chunks average 23 words with one section and one page each, which gives precise citations. The metric does not reward that precision, so the comparison is not apples to apples.
4. **Query transformation (E4).** Rewriting, expansion and decomposition gave no measurable retrieval gain (MRR 0.886 to 0.890). Their value shows in answers to multi-part questions (see the headline example in the README), which retrieval metrics at this ceiling do not capture.
5. **Context compression (E5).** The clearest effect: context tokens fall by 49% (147 to 75) and context precision rises from 0.31 to 0.52, at the cost of losing evidence on about 2 points of questions (0.953 to 0.930 evidence in context). Answer F1 is unchanged.
6. **Adaptive vs always-full (E6).** The planner labelled 37 of 46 questions as simple lookups. It used 16% fewer context tokens (89 to 75) and a slightly lower median latency (4.6 to 3.8 ms; single runs are noisy at this scale) with the same evidence in context. The offline reranker is cheap, so the latency saving is small here; with a cross-encoder or LLM in the loop skipping stages matters more, but that is unmeasured.
7. **Faithfulness and abstention.** The extractive answerer copies sentences from the context, so it cannot hallucinate and scores 1.000; that checks the plumbing, not LLM faithfulness. The off-topic guard (threshold 0.05) caused no false abstentions but also caught none of the 3 unanswerable questions: offline lexical coverage is too weak a signal. At the first threshold I tried (0.2) it wrongly refused 2 of 43 answerable questions while still catching none, so I lowered it. Do not rely on it to refuse unanswerable questions without an LLM.

---

### Environment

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

### E1. Retrieval mode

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

### E2. Reranking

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

### E3. Chunking strategy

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

### E4. Query transformation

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

### E5. Context compression

| Configuration | Evidence in context | Context precision | Answer F1 | Faithfulness | Relevancy (proxy) | False abstain | Context tokens | Input tokens | p50 ms | p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Without compression | 0.953 | 0.309 | 0.504 | 1.000 | 0.871 | 0.000 | 147 | 160 | 2.2 | 8.2 |
| With compression | 0.930 | 0.522 | 0.507 | 1.000 | 0.871 | 0.000 | 75 | 89 | 3.7 | 9.7 |

### E6. Adaptive vs always-full pipeline

| Configuration | Evidence in context | Context precision | Answer F1 | Faithfulness | Relevancy (proxy) | False abstain | Context tokens | Input tokens | p50 ms | p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Always full (hybrid + rerank + compress) | 0.930 | 0.461 | 0.489 | 1.000 | 0.879 | 0.000 | 89 | 102 | 4.6 | 6.4 |
| Adaptive | 0.930 | 0.522 | 0.507 | 1.000 | 0.871 | 0.000 | 75 | 89 | 3.8 | 10.4 |

Strategies chosen by the adaptive planner over all questions: `comparative`: 6, `lookup`: 37, `multi_part`: 2, `standard`: 1
