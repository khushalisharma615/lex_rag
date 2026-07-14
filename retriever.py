import argparse
import pickle
import re
from pathlib import Path
import faiss
import numpy as np
from rank_bm25 import BM25Okapi  # noqa: F401  (needed for unpickling)
from sentence_transformers import SentenceTransformer

EMBED_MODEL = "BAAI/bge-large-en-v1.5"     # MUST match build_index.py
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"

# CANDIDATES_PER_METHOD = 20   # how many each of FAISS/BM25 contributes before fusion
CANDIDATES_PER_METHOD = 40   # how many each of FAISS/BM25 contributes before fusion
RRF_K = 60                   # standard RRF constant

def tokenize_for_bm25(text: str):
    tokens = re.findall(r"[a-z0-9]+(?:\([a-z0-9]+\))?", text.lower())
    # light stemming: strip common suffixes so fail/failure/failing all match
    stemmed = []
    for t in tokens:
        for suf in ("ations", "ation", "ing", "ures", "ure", "es", "s"):
            if t.endswith(suf) and len(t) - len(suf) >= 3:
                t = t[: -len(suf)]
                break
        stemmed.append(t)
    return stemmed

class HybridRetriever:
    def __init__(self, data_dir="./data", use_reranker=True, use_graph=True):
        data_dir = Path(data_dir)
        self.index = faiss.read_index(str(data_dir / "faiss.index"))
        with open(data_dir / "bm25.pkl", "rb") as f:
            self.bm25 = pickle.load(f)
        with open(data_dir / "chunks.pkl", "rb") as f:
            self.chunks = pickle.load(f)

        # citation graph (built by build_graph.py). Optional: absent -> no expansion.
        self.cites = {}          # doc_name -> [cited doc_names]
        graph_path = data_dir / "graph.json"
        if use_graph and graph_path.exists():
            import json
            g = json.loads(graph_path.read_text(encoding="utf-8"))
            for e in g.get("edges", []):
                self.cites.setdefault(e["source"], []).append(e["target"])

        # doc_name -> chunk ids, for graph expansion lookups
        self._doc_chunk_ids = {}
        for i, c in enumerate(self.chunks):
            self._doc_chunk_ids.setdefault(c["doc_name"], []).append(i)

        self.embedder = SentenceTransformer(EMBED_MODEL)
        self.use_reranker = use_reranker
        self._reranker = None  # lazy-loaded on first use

    #  pieces
    def _vector_search(self, query: str, k: int):
        q = self.embedder.encode([query], normalize_embeddings=True).astype(np.float32)
        scores, ids = self.index.search(q, k)
        return [int(i) for i in ids[0] if i != -1]

    def _keyword_search(self, query: str, k: int):
        scores = self.bm25.get_scores(tokenize_for_bm25(query))
        order = np.argsort(scores)[::-1][:k]
        return [int(i) for i in order if scores[i] > 0]

    @staticmethod
    def _rrf(rankings, k=RRF_K):
        """Reciprocal Rank Fusion: score(d) = sum over lists of 1/(k + rank)."""
        fused = {}
        for ranking in rankings:
            for rank, doc_id in enumerate(ranking):
                fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
        return sorted(fused, key=fused.get, reverse=True)

    def _rerank(self, query: str, candidate_ids, top_k: int):
        if self._reranker is None:
            from sentence_transformers import CrossEncoder
            print(f"[retriever] loading reranker {RERANK_MODEL} (first use)...")
            self._reranker = CrossEncoder(RERANK_MODEL)
        pairs = [(query, self.chunks[i]["text"]) for i in candidate_ids]
        scores = self._reranker.predict(pairs)
        order = np.argsort(scores)[::-1][:top_k]
        return [(candidate_ids[i], float(scores[i])) for i in order]

    def _graph_expand(self, query: str, result_ids, extra: int = 2):
        """Graph RAG step: for each retrieved doc, pull the best chunks from the
        documents it CITES (e.g. a judgment's underlying Act), scored against the
        query with BM25 so we add the most relevant pages of the cited doc."""
        have_docs = {self.chunks[i]["doc_name"] for i in result_ids}
        added = []
        q_tokens = tokenize_for_bm25(query)
        for doc in list(have_docs):
            for cited in self.cites.get(doc, []):
                if cited in have_docs:
                    continue  # already represented
                cand = self._doc_chunk_ids.get(cited, [])
                if not cand:
                    continue
                # rank the cited doc's chunks against the query, keep the best `extra`
                scores = self.bm25.get_scores(q_tokens)
                best = sorted(cand, key=lambda i: -scores[i])[:extra]
                added.extend(best)
                have_docs.add(cited)
        return added

    #  search
    def search(self, query: str, top_k: int = 5, mode: str = "hybrid",
               graph_expand: bool = True):
        """mode: 'hybrid' | 'vector' | 'keyword'   (modes exist for your ablation study)
        graph_expand: pull in chunks from documents cited by the retrieved docs."""
        if mode == "vector":
            fused = self._vector_search(query, CANDIDATES_PER_METHOD)
        elif mode == "keyword":
            fused = self._keyword_search(query, CANDIDATES_PER_METHOD)
        else:
            v = self._vector_search(query, CANDIDATES_PER_METHOD)
            kw = self._keyword_search(query, CANDIDATES_PER_METHOD)
            fused = self._rrf([v, kw])

        if self.use_reranker and len(fused) > 0:
            scored = self._rerank(query, fused[: 2 * CANDIDATES_PER_METHOD], top_k)
        else:
            scored = [(i, 0.0) for i in fused[:top_k]]

        if graph_expand and self.cites:
            # for gid in self._graph_expand(query, [i for i, _ in scored]):
            added = self._graph_expand(query, [i for i, _ in scored])[:3]  # hard cap: max 3 extra
            for gid in added:
                if gid not in [i for i, _ in scored]:
                    scored.append((gid, -1.0))  # -1 marks "added via citation graph"

        results = []
        for doc_id, score in scored:
            c = self.chunks[doc_id]
            results.append({
                "score": round(score, 4),
                "chunk_id": c["chunk_id"],
                "doc_name": c["doc_name"],
                "doc_type": c["doc_type"],
                "page_number": c["page_number"],
                "source_kind": c["source_kind"],
                "via_graph": score == -1.0,   # True if added by citation-graph expansion
                "text": c["text"],
            })
        return results


# CLI
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--query", required=True)
    ap.add_argument("--data", default="./data")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--mode", choices=["hybrid", "vector", "keyword"], default="hybrid")
    ap.add_argument("--no-rerank", action="store_true")
    args = ap.parse_args()

    r = HybridRetriever(args.data, use_reranker=not args.no_rerank)
    hits = r.search(args.query, top_k=args.top_k, mode=args.mode)

    print(f"\nQuery: {args.query}   (mode={args.mode}, rerank={not args.no_rerank})")
    print("=" * 70)
    for i, h in enumerate(hits, 1):
        print(f"{i}. [{h['doc_name']}, p.{h['page_number']}]  "
              f"type={h['doc_type']}  kind={h['source_kind']}  score={h['score']}")
        print(f"   {h['text'][:180]}...\n")
