import argparse
import hashlib
import json
import os
import time
from pathlib import Path

from retriever import HybridRetriever


# MODEL CHAIN — edited here to test. Prioritized top to bottom until one succeeds.
# The last entry (openrouter/free) is the auto-router: survives model rotation.
# To test a single model in isolation, commented out the others.

MODEL_CHAIN = [
    "nvidia/nemotron-3-super-120b-a12b:free",
    "openai/gpt-oss-120b:free",
    "openrouter/free",                       # auto-router catch-all
]
# local tier via Ollama (only used if Ollama is running). Set to None to disable.
LOCAL_OLLAMA_MODEL = "qwen2.5:7b-instruct"

TOP_K = 8
CACHE_DIR = Path("./data/answer_cache")
OPENROUTER_URL = "https://openrouter.ai/api/v1"

# Prompt construction

def build_context(hits):
    """Format retrieved chunks as labelled sources the LLM can cite verbatim."""
    blocks = []
    for i, h in enumerate(hits, 1):
        tag = " (via citation graph)" if h.get("via_graph") else ""
        kind = "TABLE" if h.get("source_kind") == "table" else "TEXT"
        blocks.append(
            f"[{h['doc_name']}, p.{h['page_number']}] ({h['doc_type']}, {kind}){tag}\n"
            f"{h['text']}"
        )
    return "\n\n".join(blocks)

QA_SYSTEM = (
    "You are a legal research assistant. Answer ONLY using the provided sources. "
    "Rules:\n"
    "1. After every factual claim, cite the source as [doc_name, p.X] using the "
    "exact doc_name and page shown in the source label.\n"
    "2. If the sources do not contain the answer, say exactly: "
    "\"The provided documents do not contain an answer to this question.\" "
    "Do not use outside knowledge.\n"
    "3. Be precise and concise. Quote statutory/holding language sparingly and briefly.\n"
    "4. If multiple documents are relevant (e.g. a case and the act it cites), "
    "cite each one separately."
    "5. Answer the specific question asked. Lead with the direct answer, then "
    "explain supporting doctrines only insofar as they justify that answer."
    "6. Output ONLY your final answer. Do NOT show your reasoning, do not "
    "narrate which sources you checked, do not write 'Source 1: ...'. "
    "Begin directly with the answer."
)

SUMMARIZE_SYSTEM = (
    "You are a legal research assistant. Produce a concise, faithful summary of the "
    "provided sources for a legal professional. Rules:\n"
    "1. Summarize ONLY what the sources say; do not add outside knowledge.\n"
    "2. Attribute key points with [doc_name, p.X] citations from the source labels.\n"
    "3. Cover: the issue, the holding/rule, and the reasoning, where present.\n"
    "4. If sources are insufficient to summarize, say so.\n"
    "5. Keep the summary under 150 words (or up to 5 short bullet points)."
    "Prioritize the issue, holding, and rule over procedural detail."
)

def build_messages(query, hits, summarize=False):
    context = build_context(hits)
    system = SUMMARIZE_SYSTEM if summarize else QA_SYSTEM
    task = (
        f"Summarize the following sources"
        if summarize else f"Question: {query}"
    )
    user = f"{task}\n\n=== SOURCES ===\n{context}\n=== END SOURCES ==="
    return [{"role": "system", "content": system},
            {"role": "user", "content": user}]

# LLM callers

def _call_openrouter(model, messages, api_key, timeout=60, max_tokens=1024 ):
    from openai import OpenAI
    extra_body = {"reasoning": {"exclude": True}}
    client = OpenAI(base_url=OPENROUTER_URL, api_key=api_key, timeout=timeout)
    resp = client.chat.completions.create(
        model=model, messages=messages, temperature=0.1, max_tokens=max_tokens)
    return resp.choices[0].message.content


def _call_ollama(model, messages, timeout=120):
    import requests
    # Ollama's OpenAI-compatible endpoint
    r = requests.post(
        "http://localhost:11434/v1/chat/completions",
        json={"model": model, "messages": messages, "temperature": 0.1, "options": {"num_ctx": 8192}},
        timeout=timeout,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def generate(messages, max_tokens=1024):
    """Try each tier in order; return (answer_text, model_used). Raises if all fail."""
    api_key = os.getenv("OPENROUTER_API_KEY")
    errors = []

    if api_key:
        for model in MODEL_CHAIN:
            try:
                return _call_openrouter(model, messages, api_key, max_tokens=max_tokens), model
            except Exception as e:
                errors.append(f"{model}: {e}")
                continue
    else:
        errors.append("No OPENROUTER_API_KEY in environment; skipping cloud tiers.")

    # local fallback
    if LOCAL_OLLAMA_MODEL:
        try:
            return _call_ollama(LOCAL_OLLAMA_MODEL, messages), f"local:{LOCAL_OLLAMA_MODEL}"
        except Exception as e:
            errors.append(f"ollama: {e}")

    raise RuntimeError("All LLM tiers failed:\n" + "\n".join(errors))

# Top-level answer function (with caching)

_retriever = None  # module-level singleton so the model loads once


def get_retriever(data_dir="./data"):
    global _retriever
    if _retriever is None:
        _retriever = HybridRetriever(data_dir)
    return _retriever


def answer_query(query, summarize=False, data_dir="./data", use_cache=True):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_key = hashlib.md5(
        f"{query}|{summarize}|{MODEL_CHAIN}".encode()).hexdigest()
    cache_file = CACHE_DIR / f"{cache_key}.json"

    if use_cache and cache_file.exists():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        cached["from_cache"] = True
        return cached

    r = get_retriever(data_dir)
    hits = r.search(query, top_k=TOP_K)
    # dedupe near-identical sources (same normalized doc + page, or same text)
    seen, deduped = set(), []
    for h in hits:
        key = (h["doc_name"].replace(" ", "").lower(), h["page_number"], h["text"][:100])
        if key in seen:
            continue
        seen.add(key)
        deduped.append(h)
    hits = deduped
    messages = build_messages(query, hits, summarize=summarize)

    t0 = time.time()
    text, model_used = generate(messages, max_tokens=1536 if summarize else 1024)
    elapsed = round(time.time() - t0, 2)

    result = {
        "query": query,
        "answer": text,
        "model_used": model_used,
        "elapsed_sec": elapsed,
        "sources": [
            {"doc_name": h["doc_name"], "page_number": h["page_number"],
             "doc_type": h["doc_type"], "source_kind": h["source_kind"],
             "via_graph": h.get("via_graph", False), "text": h["text"]}
            for h in hits
        ],
        "from_cache": False,
    }
    if use_cache:
        cache_file.write_text(json.dumps(result, ensure_ascii=False, indent=2),
                              encoding="utf-8")
    return result

# CLI

if __name__ == "__main__":
    from dotenv import load_dotenv
    load_dotenv()

    ap = argparse.ArgumentParser()
    ap.add_argument("--query", required=True)
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--data", default="./data")
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()

    res = answer_query(args.query, summarize=args.summarize,
                       data_dir=args.data, use_cache=not args.no_cache)

    print("\n" + "=" * 70)
    print(f"MODEL: {res['model_used']}   ({res['elapsed_sec']}s"
          f"{', cached' if res['from_cache'] else ''})")
    print("=" * 70)
    print(res["answer"])
    print("\n" + "-" * 70)
    print("SOURCES USED:")
    for s in res["sources"]:
        g = " [graph]" if s["via_graph"] else ""
        print(f"  - {s['doc_name']}, p.{s['page_number']} ({s['doc_type']}){g}")
