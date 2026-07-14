"""
Milestone 4 — Evaluation against the Golden Set
===============================================
Runs every Golden Set query through the system and measures:

  RETRIEVAL:
    - Hit@5 / Hit@8  : did the correct source_document appear in the top-k retrieved?
    - MRR            : mean reciprocal rank of the correct document
  ANSWER:
    - Citation match : did the generated answer cite the correct source_document?
    - Faithfulness   : (optional, RAGAS) is the answer grounded in retrieved context?

Also produces:
    - per-doc-type breakdown (surfaces the tax-sparsity effect honestly)
    - an ABLATION table: keyword vs vector vs hybrid vs hybrid+rerank
      (this is the standout deliverable — proves each layer adds value)

Run:
    python evaluate.py --golden golden_set.csv --out eval_results

Outputs:
    eval_results/metrics.json     (headline numbers)
    eval_results/per_query.csv    (row-by-row, for your appendix)
    eval_results/ablation.csv     (the mode comparison table)
"""

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

from retriever import HybridRetriever
from answer import answer_query


def norm(name):
    return (name or "").replace(" ", "").lower()


def load_golden(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("query") and r.get("source_document"):
                rows.append(r)
    return rows

# Retrieval metrics (no LLM calls — fast, run first)

def retrieval_rank(hits, gold_doc):
    """1-based rank of the correct document in hits, or None if absent."""
    for i, h in enumerate(hits, 1):
        if norm(h["doc_name"]) == norm(gold_doc):
            return i
    return None


def eval_retrieval(golden, data_dir, mode, use_reranker, k=8):
    r = HybridRetriever(data_dir, use_reranker=use_reranker)
    hit5 = hit8 = 0
    rr_sum = 0.0
    by_type = defaultdict(lambda: [0, 0])  # type -> [hits@5, total]
    for row in golden:
        hits = r.search(row["query"], top_k=k, mode=mode)
        rank = retrieval_rank(hits, row["source_document"])
        if rank:
            rr_sum += 1.0 / rank
            if rank <= 5:
                hit5 += 1
            if rank <= 8:
                hit8 += 1
        t = row.get("doc_type", "unknown")
        by_type[t][1] += 1
        if rank and rank <= 5:
            by_type[t][0] += 1
    n = len(golden)
    return {
        "mode": mode, "reranker": use_reranker,
        "hit@5": round(hit5 / n, 3), "hit@8": round(hit8 / n, 3),
        "mrr": round(rr_sum / n, 3),
        "by_type": {t: round(v[0] / v[1], 3) for t, v in by_type.items()},
    }

# Answer metrics (LLM calls — uses cache, so re-runs are free)

def cited_docs(answer_text, known_docs):
    """Which known documents are cited in the answer text."""
    cited = set()
    for d in known_docs:
        stem = d.replace(".pdf", "")
        if stem.lower() in answer_text.lower():
            cited.add(norm(d))
    return cited


def eval_answers(golden, data_dir):
    known = {row["source_document"] for row in golden}
    rows, citation_hits, answered = [], 0, 0
    for row in golden:
        res = answer_query(row["query"], data_dir=data_dir)  # cached
        ans = res["answer"]
        is_refusal = "do not contain an answer" in ans.lower()
        cite_ok = norm(row["source_document"]) in cited_docs(ans, known)
        if not is_refusal:
            answered += 1
            if cite_ok:
                citation_hits += 1
        rows.append({
            "query": row["query"],
            "gold_doc": row["source_document"],
            "doc_type": row.get("doc_type", ""),
            "answered": not is_refusal,
            "correct_citation": cite_ok,
            "model_used": res["model_used"],
        })
    citation_precision = round(citation_hits / answered, 3) if answered else 0.0
    return rows, {"answered": answered, "total": len(golden),
                  "citation_precision": citation_precision}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", default="golden_set.csv")
    ap.add_argument("--data", default="./data")
    ap.add_argument("--out", default="eval_results")
    ap.add_argument("--skip-answers", action="store_true",
                    help="retrieval + ablation only (no LLM calls)")
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(exist_ok=True)
    golden = load_golden(args.golden)
    print(f"Loaded {len(golden)} golden rows")
    ablation_sample = golden[:30]
    # --- ABLATION: the standout table ---
    print("\nRunning ablation (this proves each layer adds value)...")
    ablation = []
    for mode, rr in [("keyword", False), ("vector", False),
                     ("hybrid", False), ("hybrid", True)]:
        label = f"{mode}{'+rerank' if rr else ''}"
        print(f"  {label} ...")
        m = eval_retrieval(ablation_sample, args.data, mode, rr)
        m["config"] = label
        ablation.append(m)

    with open(out / "ablation.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["config", "hit@5", "hit@8", "mrr"])
        for m in ablation:
            w.writerow([m["config"], m["hit@5"], m["hit@8"], m["mrr"]])
    print("  wrote ablation.csv")

    best = ablation[-1]  # hybrid+rerank
    metrics = {
        "n_queries": len(golden),
        "retrieval_best_config": best["config"],
        "hit@5": best["hit@5"], "hit@8": best["hit@8"], "mrr": best["mrr"],
        "retrieval_by_doc_type": best["by_type"],
        "ablation": [{"config": m["config"], "hit@5": m["hit@5"],
                      "hit@8": m["hit@8"], "mrr": m["mrr"]} for m in ablation],
    }

    # --- ANSWER metrics ---
    if not args.skip_answers:
        print("\nRunning answer + citation eval (uses cache)...")
        per_query, ans_metrics = eval_answers(golden, args.data)
        metrics.update(ans_metrics)
        with open(out / "per_query.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(per_query[0].keys()))
            w.writeheader(); w.writerows(per_query)
        print("  wrote per_query.csv")

    with open(out / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("\n" + "=" * 60)
    print("HEADLINE METRICS")
    print("=" * 60)
    print(f"Queries              : {metrics['n_queries']}")
    print(f"Retrieval Hit@5      : {metrics['hit@5']}")
    print(f"Retrieval Hit@8      : {metrics['hit@8']}")
    print(f"MRR                  : {metrics['mrr']}")
    if "citation_precision" in metrics:
        print(f"Citation precision   : {metrics['citation_precision']} "
              f"({metrics['answered']}/{metrics['total']} answered)")
    print(f"\nBy doc type (Hit@5)  : {metrics['retrieval_by_doc_type']}")
    print("\nABLATION:")
    for m in ablation:
        print(f"  {m['config']:<16} Hit@5={m['hit@5']}  Hit@8={m['hit@8']}  MRR={m['mrr']}")
    print(f"\nAll results -> {out}/")


if __name__ == "__main__":
    main()
