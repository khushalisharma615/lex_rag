import argparse
import json
import pickle
import re
import time
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

EMBED_MODEL = "BAAI/bge-large-en-v1.5"   # strong general/legal embedder, runs locally

BATCH_SIZE = 64

def tokenize_for_bm25(text: str):
    """Lowercase word tokenizer with light stemming (example: fail/failure/failing all match)"""
    tokens = re.findall(r"[a-z0-9]+(?:\([a-z0-9]+\))?", text.lower())
    stemmed = []
    for t in tokens:
        for suf in ("ations", "ation", "ing", "ures", "ure", "es", "s"):
            if t.endswith(suf) and len(t) - len(suf) >= 3:
                t = t[: -len(suf)]
                break
        stemmed.append(t)
    return stemmed

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", default="./data/chunks.jsonl")
    ap.add_argument("--outdir", default="./data")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # load
    chunks = []
    with open(args.chunks, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    print(f"Loaded {len(chunks)} chunks from {args.chunks}")
    texts = [c["text"] for c in chunks]

    # BM25
    t0 = time.time()
    tokenized = [tokenize_for_bm25(t) for t in texts]
    bm25 = BM25Okapi(tokenized)
    with open(outdir / "bm25.pkl", "wb") as f:
        pickle.dump(bm25, f)
    print(f"BM25 index built in {time.time()-t0:.1f}s -> {outdir/'bm25.pkl'}")

    #  FAISS
    print(f"Loading embedding model {EMBED_MODEL} (first run downloads it)...")
    model = SentenceTransformer(EMBED_MODEL)

    t0 = time.time()
    emb = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,   # normalized -> inner product == cosine similarity
    ).astype(np.float32)
    print(f"Embedded {len(texts)} chunks in {time.time()-t0:.1f}s, dim={emb.shape[1]}")

    index = faiss.IndexFlatIP(emb.shape[1])  # exact search: optimal at this scale
    index.add(emb)
    faiss.write_index(index, str(outdir / "faiss.index"))
    print(f"FAISS index ({index.ntotal} vectors) -> {outdir/'faiss.index'}")

    #  chunk store
    with open(outdir / "chunks.pkl", "wb") as f:
        pickle.dump(chunks, f)
    print(f"Chunk store -> {outdir/'chunks.pkl'}")

    print("\nDONE. FAISS id i == BM25 doc i == chunks[i]  (alignment preserved)")


if __name__ == "__main__":
    main()
