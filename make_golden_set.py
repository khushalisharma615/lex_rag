"""
Golden Set generator
=====================
Builds a Golden Set CSV from YOUR real chunks (data/chunks.jsonl) so every
question is grounded in actual document text and every source is correct.

For each sampled chunk it asks the LLM to write ONE natural question that the
chunk answers, plus the concise answer. The source_document is taken directly
from the chunk metadata (guaranteed correct, not guessed).

Output columns: query, ground_truth_answer, source_document, source_page, doc_type

Run:
    python make_golden_set.py --n 100 --out golden_set.csv

Then OPEN the csv and delete/fix any weak rows (5-min human verification pass).

Notes:
  - Samples proportionally across doc types so tax/act/case/pov are all covered.
  - Skips near-blank and pure-boilerplate chunks.
  - Uses your existing answer.py LLM chain (needs OPENROUTER_API_KEY in .env).
  - Caches nothing here; each row is one LLM call, so 100 rows ~= 100 calls.
    Free tier is ~200/day, so 100 rows is fine in one run.
"""

import argparse
import csv
import json
import random
import re
import time
from collections import defaultdict
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

from answer import generate  # reuse the same LLM fallback chain

MIN_CHARS = 200          # skip short/near-blank chunks
random.seed(42)


def load_chunks(path):
    chunks = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    return chunks


def is_usable(c):
    t = c["text"].strip()
    if len(t) < MIN_CHARS:
        return False
    # skip chunks that are mostly a table of contents or boilerplate
    if t.lower().count("sec.") > 15:   # dense ToC page
        return False
    return True


def sample_by_type(chunks, n):
    """Proportional sample across doc types so all categories are represented."""
    by_type = defaultdict(list)
    for c in chunks:
        if is_usable(c):
            by_type[c["doc_type"]].append(c)
    picked = []
    types = list(by_type.keys())
    total = sum(len(v) for v in by_type.values())
    for t in types:
        share = max(1, round(n * len(by_type[t]) / total))
        random.shuffle(by_type[t])
        picked.extend(by_type[t][:share])
    random.shuffle(picked)
    return picked[:n]


GEN_SYSTEM = (
    "You create evaluation data for a legal document search system. "
    "Given a passage from a legal document, write ONE clear, natural question "
    "that a legal professional might ask, which this passage directly answers, "
    "and then the concise correct answer based ONLY on the passage. "
    "The question must be answerable from the passage alone and must not "
    "reference 'the passage' or 'this text'. "
    "Respond in strict JSON: {\"query\": \"...\", \"answer\": \"...\"}. "
    "No markdown, no extra text."
)


def make_qa(chunk):
    msgs = [
        {"role": "system", "content": GEN_SYSTEM},
        {"role": "user", "content": f"Passage:\n{chunk['text'][:1800]}"},
    ]
    text, _ = generate(msgs, max_tokens=400)
    # be forgiving about formatting
    text = text.strip()
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        q, a = obj.get("query", "").strip(), obj.get("answer", "").strip()
        if q and a:
            return q, a
    except json.JSONDecodeError:
        return None
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", default="./data/chunks.jsonl")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--out", default="golden_set.csv")
    args = ap.parse_args()

    chunks = load_chunks(args.chunks)
    print(f"Loaded {len(chunks)} chunks")
    sample = sample_by_type(chunks, args.n)
    print(f"Sampled {len(sample)} usable chunks across doc types")

    rows = []
    for i, c in enumerate(sample, 1):
        try:
            qa = make_qa(c)
        except Exception as e:
            print(f"  [{i}] skipped ({e})")
            continue
        if qa:
            q, a = qa
            rows.append({
                "query": q,
                "ground_truth_answer": a,
                "source_document": c["doc_name"],
                "source_page": c["page_number"],
                "doc_type": c["doc_type"],
            })
            print(f"  [{i}/{len(sample)}] {c['doc_type']:<11} {c['doc_name'][:30]} OK")
        else:
            print(f"  [{i}/{len(sample)}] parse failed, skipped")
        time.sleep(0.3)  # gentle on the rate limit

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[
            "query", "ground_truth_answer", "source_document",
            "source_page", "doc_type"])
        w.writeheader()
        w.writerows(rows)

    print(f"\nWrote {len(rows)} rows -> {args.out}")
    print("NEXT: open the CSV, skim it, delete/fix any weak rows before evaluating.")


if __name__ == "__main__":
    main()
