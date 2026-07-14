# Legal & Tax RAG System — Approach & Architecture

## 1. Overview

This system lets legal professionals ask natural-language questions over a corpus of
100 US legal and tax documents (statutory Acts, court judgments, legal commentary/POV,
and IRS/tax regulations) and receive concise, **grounded answers with verifiable
citations** to the exact source document and page.

The design goal was maximum **retrieval accuracy** and **answer faithfulness** — a wrong
or unsupported answer in a legal setting is worse than no answer — so every layer of the
system is built to find the right source and to cite it verifiably, and to abstain rather
than hallucinate when the corpus does not contain an answer.

---

## 2. Pipeline at a glance

The system runs in five stages: **Ingestion → Indexing → Retrieval → Answer → Evaluation.**
(See the accompanying architecture diagram.)

```
100 PDFs → parse + chunk (text + tables, page-tagged) → OKF store
         → FAISS (vector) + BM25 (keyword) + citation graph
         → hybrid retrieval (RRF) → reranker → graph expansion
         → multi-tier LLM → cited answer + summary → Streamlit UI
         → evaluated against a Golden Set
```

---

## 3. Ingestion & pre-processing

Each PDF is parsed **page by page** with PyMuPDF so that every extracted piece of text
keeps its exact page number — this page number is the backbone of every later citation.
Tables (critical for tax schedules) are extracted separately with pdfplumber and converted
to Markdown so they survive as structured content. Government-PDF boilerplate (compilation
footers, running headers) is stripped to reduce noise.

Text is split into ~500-token chunks with 100-token overlap, snapping to sentence
boundaries. Every chunk carries its metadata — `doc_name`, `doc_type`, `page_number`,
`source_kind` — so a retrieved chunk always knows exactly where it came from. Chunks are
stored as JSONL and also exported to an **OKF (Open Knowledge Format) bundle** — Markdown
files with YAML frontmatter, cross-linked by citation — as the standardized knowledge
representation.

---

## 4. Search architecture (the core of the system)

Retrieval combines three complementary mechanisms:

**Vector search (FAISS + bge-large embeddings)** captures semantic meaning, so a question
phrased differently from the source text still matches.

**Keyword search (BM25, with light stemming)** captures exact legal terminology — section
numbers, statute names — that embeddings can blur. BM25 is the same ranking function used
inside Elasticsearch/ELK, implemented in-process for a dependency-free, reproducible system.

**Hybrid fusion (Reciprocal Rank Fusion)** merges the vector and keyword rankings so a query
is caught whether it uses precise legal terms or a paraphrase. A **cross-encoder reranker**
(bge-reranker) then re-scores the fused candidates and selects the best passages, which is
the single largest contributor to retrieval precision.

**Graph RAG (citation graph).** At ingestion, a document-relationship graph is built by
extracting statutory references (section numbers, public-law numbers) and linking each court
judgment / commentary to the Acts it cites. At query time, after hybrid retrieval, the graph
**expands** the result set: if a retrieved judgment cites a specific Act, the relevant pages
of that Act are pulled in as well. This lets multi-document questions ("how have courts
interpreted this statute?") be answered from the case *and* the statute together, with each
source cited separately — directly implementing the "which judgment cites which Act"
requirement.

---

## 5. Answer generation & the "legal must-haves"

The top retrieved passages (top-8, so the correct passage reaches the model even if it is
not ranked first) are formatted with explicit source labels — `[doc_name, p.X]` — and passed
to the LLM under a citation-enforcing prompt. The prompt requires the model to:

- answer **only** from the provided sources;
- cite the specific source document and page after every factual claim;
- reply "the provided documents do not contain an answer" rather than fabricate, when the
  sources are insufficient (**faithfulness / anti-hallucination**).

A separate **summarization** mode produces concise, cited summaries of long rulings.

LLM resilience. The model call runs through a four-tier fallback chain, tried in order
until one succeeds, so the system degrades gracefully and never fails outright:

1. nvidia/nemotron-3-super-120b-a12b:free  — primary
2. openai/gpt-oss-120b:free                — secondary
3. openrouter/free                         — auto-router catch-all, survives model rotation
4. qwen2.5:7b-instruct via Ollama          — local fallback

The auto-router (tier 3) keeps the system working even if individual free models are
retired, and the local Ollama tier (tier 4) lets the entire pipeline run fully on-premises
and offline — an important property for confidential legal documents that cannot leave the
premises.-premises for confidential documents, an enterprise/legal requirement.

---

## 6. User interface (working demo)

A Streamlit application provides the professional-facing experience:

- **Q&A interface** — natural-language question box.
- **Summarize** — an on-demand summary button under each answer.
- **Citations** — every answer displays `[doc_name, p.X]` references.
- **Verification** — an expandable source panel shows the exact retrieved passage and page,
  and opens the actual source PDF at the cited page, so a professional can confirm the
  answer against the original text. Sources pulled in via the citation graph are badged as
  such. Out-of-corpus questions produce a clean "no relevant documents" state with no
  spurious sources — a deliberately handled edge case.
- **Deployment** - The application is built with Streamlit and runs locally via `streamlit run
- **Deployment** - The application is built with Streamlit and runs locally via `streamlit run
app.py`. Because the retrieval stack loads local embedding and reranker models (~4 GB),
it is suited to a machine or host with sufficient memory; for a hosted demo, a platform
such as Hugging Face Spaces (which provides adequate RAM for the models) is appropriate.
The system reads its API key from environment configuration and requires no other
infrastructure, so it is fully reproducible from the repository.
---

## 7. Evaluation (reliability)

The system is measured against a **Golden Set** of representative queries with known
correct answers and source documents. Metrics:

- **Retrieval accuracy** — Hit@5 and MRR (did the correct document appear, and how highly
  ranked).
- **Faithfulness / citation correctness** — did the answer cite the correct source and
  abstain appropriately on unanswerable questions.
- **Ablation study** — keyword-only vs vector-only vs hybrid vs hybrid+rerank, demonstrating
  quantitatively that each architectural layer adds accuracy.
- **Per-document-type breakdown** — reported honestly, including the lower performance on
  the tax category, which is consistent with its smaller share of the corpus.

---

## 8. Key design decisions & trade-offs

- **BM25 in place of a standalone ELK server** — identical ranking algorithm, zero
  infrastructure, fully reproducible; retrieval output is equivalent while the demo cannot
  fail on a server outage.
- **Fixed-size overlapping chunks** — robust across four heterogeneous document types and
  preserves page-level citation metadata; section-aware chunking was considered but is
  fragile across inconsistent PDF formatting.
- **Retrieve broad (top-8), let the LLM judge** — retrieval provides a strong shortlist; the
  LLM performs the final semantic selection, which is more reliable than trusting a single
  top-ranked chunk.
- **Abstention over fabrication** — the system is tuned to say "not found" rather than guess,
  the correct posture for legal work.

---

## 9. Known limitations & future work

- Tax-category retrieval is weaker, attributable to corpus sparsity (10 tax documents vs 30
  each for other types); adding tax documents would close the gap.
- The reranker occasionally ranks a precisely-phrased passage below a keyword-dense one;
  mitigated by passing the top-8 to the LLM.
- Inline PDF preview is disabled for very large documents (opened via link instead) to avoid
  browser rendering limits.
- Future work: parent-child chunk retrieval for finer citation precision, and an agentic
  layer for multi-step legal research.
