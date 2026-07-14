import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

# reference patterns found in US legal text
SECTION_PAT = re.compile(
    r"\b(?:section|sec\.?)\s+(\d{3,}[A-Za-z]?(?:\([a-z0-9]+\))*)", re.IGNORECASE)
    # r"\b(?:section|sec\.?)\s+(\d+[A-Za-z]?(?:\([a-z0-9]+\))*)", re.IGNORECASE)
USC_PAT = re.compile(r"\b(\d+)\s+U\.?S\.?C\.?\s+§*\s*(\d+[A-Za-z]?)", re.IGNORECASE)
PUBLAW_PAT = re.compile(r"\b(?:Public Law|P\.?L\.?)\s+(\d+)[–\-](\d+)", re.IGNORECASE)


def extract_refs(text: str):
    """Return the set of normalized statute references appearing in text."""
    refs = set()
    for m in SECTION_PAT.finditer(text):
        refs.add(("sec", m.group(1).lower()))
    for m in USC_PAT.finditer(text):
        refs.add(("usc", f"{m.group(1)}-{m.group(2).lower()}"))
    for m in PUBLAW_PAT.finditer(text):
        refs.add(("pl", f"{m.group(1)}-{m.group(2)}"))
    return refs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", default="./data/chunks.jsonl")
    ap.add_argument("--graph-out", default="./data/graph.json")
    ap.add_argument("--okf-out", default="./okf_bundle")
    ap.add_argument("--min-shared", type=int, default=2,
                    help="min shared section refs to create an edge (noise filter)")
    args = ap.parse_args()

    chunks = []
    with open(args.chunks, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                chunks.append(json.loads(line))

    #  collect refs per doc
    doc_type = {}
    doc_refs = defaultdict(set)      # refs *mentioned* by each doc
    doc_pages = defaultdict(set)
    for c in chunks:
        d = c["doc_name"]
        doc_type[d] = c["doc_type"]
        doc_refs[d] |= extract_refs(c["text"])
        doc_pages[d].add(c["page_number"])

    acts = [d for d, t in doc_type.items() if t == "act"]
    others = [d for d, t in doc_type.items() if t != "act"]

    # An act "contains" the sections it mentions (acts enumerate their own sections).
    act_contains = {a: doc_refs[a] for a in acts}

    # build edges
    edges = []
    for d in others:
        for a in acts:
            shared = doc_refs[d] & act_contains[a]
            # Public-law refs are near-unique identifiers: 1 shared PL ref = strong link
            pl_shared = {r for r in shared if r[0] == "pl"}
            if pl_shared or len({r for r in shared if r[0] == "sec"}) >= 3:
            # if pl_shared or len(shared) >= args.min_shared:
                edges.append({
                    "source": d,
                    "source_type": doc_type[d],
                    "relation": "cites",
                    "target": a,
                    "evidence": sorted(f"{k}:{v}" for k, v in list(shared)[:8]),
                    "strength": len(shared),
                })

    graph = {
        "nodes": [{"doc_name": d, "doc_type": t, "pages": len(doc_pages[d])}
                  for d, t in sorted(doc_type.items())],
        "edges": sorted(edges, key=lambda e: -e["strength"]),
    }
    out = Path(args.graph_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(graph, indent=2), encoding="utf-8")
    print(f"Graph: {len(graph['nodes'])} nodes, {len(edges)} cites-edges -> {out}")

    # OKF bundle
    okf = Path(args.okf_out)
    okf.mkdir(parents=True, exist_ok=True)

    def slug(name):
        return re.sub(r"[^a-z0-9]+", "-", name.lower().removesuffix(".pdf")).strip("-")

    cites_by_doc = defaultdict(list)
    for e in edges:
        cites_by_doc[e["source"]].append(e["target"])

    for d, t in doc_type.items():
        links = "\n".join(
            f"- cites: [{tgt}]({slug(tgt)}.md)" for tgt in cites_by_doc.get(d, []))
        body = links if links else "_No outgoing citation links detected._"
        md = (
            "---\n"
            f"type: legal_document\n"
            f"title: \"{d}\"\n"
            f"doc_type: {t}\n"
            f"source_file: {d}\n"
            f"pages: {len(doc_pages[d])}\n"
            f"tags: [{t}]\n"
            "---\n\n"
            f"# {d}\n\n"
            f"Document type: **{t}** — {len(doc_pages[d])} pages ingested.\n\n"
            "## Relationships\n\n"
            f"{body}\n"
        )
        (okf / f"{slug(d)}.md").write_text(md, encoding="utf-8")

    index_lines = ["---", "type: index", "title: \"Legal corpus OKF bundle\"", "---",
                   "", "# Legal corpus index", ""]
    for t in ("act", "court_case", "pov", "tax", "unknown"):
        docs = [d for d, ty in sorted(doc_type.items()) if ty == t]
        if docs:
            index_lines.append(f"## {t} ({len(docs)})")
            index_lines += [f"- [{d}]({slug(d)}.md)" for d in docs]
            index_lines.append("")
    (okf / "index.md").write_text("\n".join(index_lines), encoding="utf-8")
    print(f"OKF bundle: {len(doc_type)+1} markdown files -> {okf}/")


if __name__ == "__main__":
    main()
