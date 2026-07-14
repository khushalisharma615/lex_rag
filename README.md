# Legal & Tax RAG System

A retrieval-augmented question-answering system for US legal and tax documents. It lets legal
professionals ask natural-language questions over a corpus of 100 documents (Acts, court
judgments, legal commentary, and tax regulations) and returns concise, grounded answers with
verifiable citations to the exact source document and page.

Built with hybrid search (vector + keyword), a cross-encoder reranker, a document citation
graph (Graph RAG), and a citation-enforcing answer layer with a four-tier LLM fallback.

---

## Features

- Q&A interface — natural-language questions over the document corpus.
- Hybrid retrieval — FAISS vector search + BM25 keyword search fused with Reciprocal Rank
  Fusion, followed by a cross-encoder reranker.
- Graph RAG — maps which court judgments cite which Acts, and expands retrieval to pull in
  cited statutes so multi-document questions are answered from all relevant sources.
- Citations and verification — every answer cites [doc_name, p.X]; the UI shows the exact
  source passage and opens the source PDF at the cited page.
- Summarization — concise, cited summaries of long rulings.
- Faithfulness — the system answers only from retrieved sources and abstains ("the documents
  do not contain an answer") rather than hallucinating.
- Resilient LLM chain — four-tier fallback (two cloud models, an auto-router, and a local
  Ollama model), so it never fails outright and can run fully on-premises.
- OKF export — the corpus is also exported to an Open Knowledge Format bundle (Markdown +
  YAML frontmatter, cross-linked by citation).

---

## Project structure

```
Shorthills_project/
├── pdfs/                     input documents, in type subfolders:
│   ├── act/                  (30) statutory Acts
│   ├── court_case/           (30) court judgments
│   ├── pov/                  (30) legal commentary
│   └── tax/                  (10) tax regulations
├── data/                     generated indexes (created by the build scripts)
│   ├── chunks.jsonl          all chunks with citation metadata
│   ├── faiss.index           vector index
│   ├── bm25.pkl              keyword index
│   ├── chunks.pkl            aligned chunk store
│   └── graph.json            citation graph
├── okf_bundle/               OKF standardized knowledge export
├── ingest.py                 PDF -> text + tables -> chunks (with page metadata)
├── build_index.py            chunks -> FAISS + BM25
├── build_graph.py            chunks -> citation graph + OKF bundle
├── retriever.py              hybrid retrieval + reranker + graph expansion
├── answer.py                 citation-enforcing answer layer + LLM fallback chain
├── app.py                    Streamlit UI (the working demo)
├── evaluate.py               Golden Set evaluation (retrieval + faithfulness)
├── make_golden_set.py        Golden Set generator
├── golden_set.csv            evaluation queries with ground-truth sources
├── requirements.txt          dependencies
└── .env                      OPENROUTER_API_KEY (not committed)
```

---

## Setup

1. Create and activate a virtual environment (Python 3.12), then install dependencies:

```bash
pip install -r requirements.txt
```

2. Create a `.env` file in the project root with an OpenRouter API key:

```
OPENROUTER_API_KEY=sk-or-v1-your-key-here
```

3. (Optional) For the local LLM fallback, install Ollama (https://ollama.com) and pull the
   model:

```bash
ollama pull qwen2.5:7b-instruct
```

---

## Build the indexes (one time)

Place the PDFs in `pdfs/` (in the act / court_case / pov / tax subfolders), then run, in order:

```bash
python ingest.py --input ./pdfs --output ./data/chunks.jsonl
python build_index.py --chunks ./data/chunks.jsonl
python build_graph.py --chunks ./data/chunks.jsonl
```

This creates the vector index, keyword index, citation graph, and OKF bundle.

---

## Run the app (the demo)

```bash
streamlit run app.py
```

Open the local URL, type a legal question, and view the grounded answer, its citations, and
the source passages / PDFs. Use the Summarize button for a concise summary.

Command-line testing is also available:

```bash
python answer.py --query "Does the ADEA validly abrogate state sovereign immunity?"
python answer.py --query "Summarize the holding in Kimel" --summarize
```

---

## Evaluation

Run the system against the Golden Set:

```bash
python evaluate.py --golden golden_set.csv --skip-answers   # retrieval metrics (fast)
python evaluate.py --golden golden_set.csv                  # full (retrieval + citations)
```

See EVALUATION_REPORT.md for results and interpretation.

---

## Models used

- Embeddings: BAAI/bge-large-en-v1.5
- Reranker: BAAI/bge-reranker-v2-m3
- LLM fallback chain (in order): nvidia/nemotron-3-super-120b-a12b:free,
  openai/gpt-oss-120b:free, openrouter/free, and qwen2.5:7b-instruct via Ollama (local).

---

## Notes

- The keyword search uses BM25, the same ranking function used inside Elasticsearch/ELK,
  implemented in-process so the system is dependency-free and reproducible.
- The system is tuned to abstain rather than fabricate when the corpus does not contain an
  answer — the correct posture for legal use.
- See APPROACH_AND_ARCHITECTURE.md for the full design and the architecture diagram.
