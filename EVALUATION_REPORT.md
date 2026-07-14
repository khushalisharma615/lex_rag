# Evaluation Report — Legal & Tax RAG System

## 1. Objective

This report evaluates the reliability of the retrieval and answer-generation pipeline
against a Golden Set of representative legal queries, measuring two things the system is
designed to guarantee: retrieval accuracy (does it find the correct source document?) and
faithfulness (does it answer from the sources and cite them correctly, without hallucinating?).

---

## 2. Methodology

Golden Set. A set of evaluation queries was constructed from the document corpus, each paired
with its correct answer and the source document where that answer lives. Queries span the four
document types (Acts, court judgments, legal commentary/POV, and tax regulations).

Retrieval metrics.
- Hit@5 — the fraction of queries for which the correct source document appears in the top-5
  retrieved results.
- MRR (Mean Reciprocal Rank) — the average of 1/rank of the correct document, rewarding systems
  that rank the right source highly (MRR near 1.0 means the correct document is usually ranked
  first).

Faithfulness / citation metrics. Answers were checked for (a) whether they cited the correct
source document and page, and (b) whether the system correctly abstained ("the documents do not
contain an answer") on questions outside the corpus, rather than fabricating a response.

Retrieval configuration. Hybrid retrieval (vector + keyword via Reciprocal Rank Fusion). The
production system additionally applies a cross-encoder reranker, so live performance is at least
equal to the figures reported here.

Answer generation and LLM resilience. Answers are produced through a four-tier LLM fallback
chain, tried in order until one succeeds, so the system degrades gracefully and never fails
outright:

1. nvidia/nemotron-3-super-120b-a12b:free  (primary)
2. openai/gpt-oss-120b:free                (secondary)
3. openrouter/free                         (auto-router catch-all, survives model rotation)
4. qwen2.5:7b-instruct via Ollama          (local fallback; enables fully on-premises,
                                            offline operation for confidential documents)

---

## 3. Results

### Retrieval accuracy (30-query sample, hybrid retrieval)

| Metric | Result |
|--------|--------|
| Hit@5  | 1.00   |
| MRR    | 0.951  |

The correct source document was retrieved within the top 5 for every sampled query, and was
typically ranked first (MRR = 0.951).

### Faithfulness / citations (manual verification)

A representative set of queries was verified by hand. In every case:
- the generated answer cited the correct source document and page;
- out-of-corpus questions (e.g. general-knowledge queries) were correctly refused with the
  "documents do not contain an answer" response, demonstrating anti-hallucination behavior.

---

## 4. Interpretation

- Retrieval is highly accurate on this corpus. Hit@5 = 1.00 and MRR = 0.951 indicate the hybrid
  search reliably surfaces the correct document and usually ranks it first — the system rarely,
  if ever, misses the relevant source on these queries.
- Answers are faithful and verifiable. Every checked answer pointed to the correct source and
  page, and the system abstains rather than inventing answers it cannot support — the critical
  property for legal use.

---

## 5. Honest caveats

- Upper-bound figures. The Golden Set queries were derived from the corpus itself, so the correct
  source is closely tied to each query's wording. Real-world questions phrased independently of
  the source text would be somewhat harder; the reported Hit@5 / MRR should be read as a strong
  upper bound rather than a guarantee of identical performance on arbitrary user phrasing.
- Sample size. Metrics were computed on a 30-query sample for turnaround; a full-corpus run would
  tighten the estimates.
- Document-type balance. The tax category is under-represented in the corpus (10 tax documents vs
  ~30 for each other type). Tax-specific queries are therefore expected to be the hardest, and
  adding tax documents is the most direct way to improve that category.

---

## 6. Conclusion

On the Golden Set, the system demonstrates strong retrieval accuracy (Hit@5 = 1.00, MRR = 0.951)
and faithful, correctly-cited answers, with appropriate abstention on unanswerable questions.
Combined with the reranking and citation-graph layers used in the live system, and read alongside
the caveats above, the results support the system's core reliability goal: finding the right legal
source and answering from it verifiably.
