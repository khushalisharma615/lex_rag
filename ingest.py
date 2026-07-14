import argparse
import json
import re
import sys
from pathlib import Path

import fitz  # PyMuPDF
import pdfplumber

# Config

CHUNK_TOKENS = 500        # target chunk size in *approx* tokens
CHUNK_OVERLAP = 100       # overlap between consecutive chunks in *approx* tokens
CHARS_PER_TOKEN = 4       # rough heuristic: 1 token ~ 4 chars of English legal text

CHUNK_CHARS = CHUNK_TOKENS * CHARS_PER_TOKEN       # ~2000 chars
OVERLAP_CHARS = CHUNK_OVERLAP * CHARS_PER_TOKEN    # ~400 chars

# Map a folder name or filename keyword to a canonical doc_type.
TYPE_KEYWORDS = {
    "act": "act",
    "acts": "act",
    "statute": "act",
    "court": "court_case",
    "court_case": "court_case",
    "case": "court_case",
    "judgment": "court_case",
    "judgement": "court_case",
    "pov": "pov",
    "commentary": "pov",
    "analysis": "pov",
    "tax": "tax",
    "irs": "tax",
    "regulation": "tax",
}


# Helpers
def infer_doc_type(pdf_path: Path, input_root: Path) -> str:
    """Guess the legal document type from the parent folder first, then filename."""
    # 1) parent folder name (preferred, if you used the recommended layout)
    parent = pdf_path.parent.name.lower()
    if parent in TYPE_KEYWORDS:
        return TYPE_KEYWORDS[parent]

    # 2) any keyword appearing in the relative path / filename
    hay = str(pdf_path.relative_to(input_root)).lower()
    for kw, canonical in TYPE_KEYWORDS.items():
        if kw in hay:
            return canonical

    return "unknown"

BOILERPLATE_PATTERNS = [
    # govinfo compilation footers like:
    # "VerDate Nov 24 2008 17:37 Jun 22, 2026 Jkt 000000 PO 00000 Frm 00001 Fmt 9001 Sfmt 6611 G:\COMP\..."
    re.compile(r"VerDate.*?(?=\n|$)", re.IGNORECASE),
    re.compile(r"As Amended Through P\.L\..*?(?=\n|$)", re.IGNORECASE),
    re.compile(r"G:\\COMP\\[^\s]*", re.IGNORECASE),
    # bare page-number-only lines
    re.compile(r"^\s*\d{1,4}\s*$", re.MULTILINE),
]

def strip_boilerplate(text: str) -> str:
    """Remove repeating government-PDF footer/header junk before chunking."""
    for pat in BOILERPLATE_PATTERNS:
        text = pat.sub(" ", text)
    return text

def clean_text(text: str) -> str:
    """Fix the two most common legal-PDF text artifacts: hyphenation + junk whitespace."""
    if not text:
        return ""
    text = strip_boilerplate(text)
    if not text:
        return ""
    # join words split across a line break:  "informa-\ntion" -> "information"
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    # collapse remaining newlines/whitespace into single spaces
    text = re.sub(r"\s*\n\s*", " ", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()

def table_to_markdown(table: list) -> str:
    """Convert a pdfplumber table (list of rows) into a Markdown table string."""
    # drop fully-empty rows
    rows = [[(c if c is not None else "").strip() for c in row]
            for row in table if any(c for c in row)]
    if not rows:
        return ""

    header = rows[0]
    ncols = len(header)
    lines = []
    lines.append("| " + " | ".join(header) + " |")
    lines.append("| " + " | ".join(["---"] * ncols) + " |")
    for row in rows[1:]:
        # pad/truncate ragged rows so the markdown stays valid
        cells = (row + [""] * ncols)[:ncols]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def chunk_text(text: str, chunk_chars: int, overlap_chars: int):
    """Sliding-window chunker that tries to break on sentence boundaries."""
    # text = text.strip()
    text = (text or "").strip()
    if not text:
        return []
    if len(text) <= chunk_chars:
        return [text]

    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_chars, n)
        # try to end on a sentence boundary within the last 200 chars of the window
        if end < n:
            window = text[end - 200:end]
            m = list(re.finditer(r"[.!?]\s", window))
            if m:
                end = (end - 200) + m[-1].end()
        chunks.append(text[start:end].strip())
        if end >= n:
            break
        start = end - overlap_chars  # step back to create overlap
    return [c for c in chunks if c]

# Core: process one PDF into a list of chunk records

def process_pdf(pdf_path: Path, input_root: Path):
    doc_name = pdf_path.name
    doc_type = infer_doc_type(pdf_path, input_root)
    records = []

    # --- pass 1: page-level text with PyMuPDF ---
    page_texts = {}
    try:
        with fitz.open(pdf_path) as doc:
            for pno in range(len(doc)):
                page_texts[pno + 1] = doc[pno].get_text("text")  # 1-indexed pages
    except Exception as e:
        print(f"  [WARN] PyMuPDF failed on {doc_name}: {e}", file=sys.stderr)

    # --- pass 2: tables with pdfplumber ---
    page_tables = {}
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for i, page in enumerate(pdf.pages):
                page_no = i + 1
                extracted = page.extract_tables() or []
                mds = []
                for t in extracted:
                    md = table_to_markdown(t)
                    if md:
                        mds.append(md)
                if mds:
                    page_tables[page_no] = mds
    except Exception as e:
        print(f"  [WARN] pdfplumber failed on {doc_name}: {e}", file=sys.stderr)

    # --- build chunk records ---
    chunk_counter = 0

    # text chunks
    for page_no, raw in page_texts.items():
        cleaned = clean_text(raw)
        for piece in chunk_text(cleaned, CHUNK_CHARS, OVERLAP_CHARS):
            chunk_counter += 1
            records.append({
                "chunk_id": f"{doc_name}::p{page_no}::c{chunk_counter}",
                "doc_name": doc_name,
                "doc_type": doc_type,
                "page_number": page_no,
                "source_kind": "text",
                "text": piece,
            })

    # table chunks (one chunk per table, kept whole so rows stay together)
    for page_no, mds in page_tables.items():
        for j, md in enumerate(mds):
            chunk_counter += 1
            records.append({
                "chunk_id": f"{doc_name}::p{page_no}::table{j+1}",
                "doc_name": doc_name,
                "doc_type": doc_type,
                "page_number": page_no,
                "source_kind": "table",
                "text": md,
            })

    return records, doc_type

# Main
def main():
    ap = argparse.ArgumentParser(description="Day 1 legal PDF ingestion")
    ap.add_argument("--input", default="./pdfs", help="folder containing the PDFs")
    ap.add_argument("--output", default="./data/chunks.jsonl", help="output JSONL path")
    args = ap.parse_args()

    input_root = Path(args.input).resolve()
    output_path = Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not input_root.exists():
        print(f"[ERROR] input folder not found: {input_root}", file=sys.stderr)
        sys.exit(1)

    pdf_files = sorted(input_root.rglob("*.pdf"))
    if not pdf_files:
        print(f"[ERROR] no PDFs found under {input_root}", file=sys.stderr)
        sys.exit(1)

    print(f"Found {len(pdf_files)} PDFs under {input_root}")

    total_chunks = 0
    type_counts = {}
    kind_counts = {"text": 0, "table": 0}

    with open(output_path, "w", encoding="utf-8") as out:
        for idx, pdf_path in enumerate(pdf_files, 1):
            records, doc_type = process_pdf(pdf_path, input_root)
            for r in records:
                out.write(json.dumps(r, ensure_ascii=False) + "\n")
                kind_counts[r["source_kind"]] += 1
            total_chunks += len(records)
            type_counts[doc_type] = type_counts.get(doc_type, 0) + 1
            print(f"  [{idx:>3}/{len(pdf_files)}] {pdf_path.name:<40} "
                  f"type={doc_type:<11} chunks={len(records)}")

    # summary
    print("\n" + "=" * 60)
    print(f"DONE. Wrote {total_chunks} chunks -> {output_path}")
    print(f"Documents per type : {type_counts}")
    print(f"Chunks per kind    : {kind_counts}")
    if "unknown" in type_counts:
        print("\n[NOTE] Some docs were typed 'unknown'. Put PDFs into "
              "act/ court_case/ pov/ tax/ subfolders, or rename them to "
              "include a keyword, so doc_type is set correctly.")
    print("=" * 60)


if __name__ == "__main__":
    main()