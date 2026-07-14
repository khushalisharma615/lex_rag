import base64
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from answer import answer_query, get_retriever  # noqa: E402

st.set_page_config(page_title="LexRAG — Legal Research Assistant",
                   page_icon="⚖️", layout="wide")

PDF_ROOT = Path("./pdfs")


# Styling — dark grayish theme

st.markdown("""
<style>
  .stApp { background-color: #1e2126; }
  .block-container { padding-top: 2.2rem; max-width: 1100px; }
  h1, h2, h3 { color: #e8eaed; letter-spacing: -0.01em; }
  .lex-header {
    border-bottom: 1px solid #3c4048; padding-bottom: 0.8rem; margin-bottom: 1.2rem;
  }
  .lex-sub { color: #9aa0a6; font-size: 0.9rem; }
  .answer-card {
    background: #23272e; border: 1px solid #3c4048; border-radius: 10px;
    padding: 1.1rem 1.3rem; margin: 0.6rem 0; color: #e8eaed; line-height: 1.6;
  }
  .src-badge {
    display:inline-block; background:#2d333b; border:1px solid #444b54;
    color:#8ab4f8; border-radius:6px; padding:1px 8px; font-size:0.75rem; margin-left:6px;
  }
  .graph-badge {
    display:inline-block; background:#3a2d1f; border:1px solid #6b5330;
    color:#f0b866; border-radius:6px; padding:1px 8px; font-size:0.72rem; margin-left:6px;
  }
  .meta { color:#9aa0a6; font-size:0.8rem; }
  .stButton>button {
    background:#2d333b; color:#e8eaed; border:1px solid #444b54; border-radius:8px;
  }
  .stButton>button:hover { border-color:#8ab4f8; color:#8ab4f8; }
</style>
""", unsafe_allow_html=True)

# Startup self-check — fail loudly if indexes are missing

@st.cache_resource
def load_engine():
    r = get_retriever("./data")
    assert r.bm25 is not None, "BM25 index missing — run build_index.py"
    assert r.index.ntotal > 0, "FAISS index empty — run build_index.py"
    return r


def pdf_path_for(doc_name):
    """Find the actual PDF file under ./pdfs (searches subfolders)."""
    matches = list(PDF_ROOT.rglob(doc_name))
    return matches[0] if matches else None
def show_pdf(doc_name, page):
    """Show PDF inline via base64 data URI, with a download button as fallback."""
    p = pdf_path_for(doc_name)
    if not p:
        st.warning(f"PDF file not found on disk: {doc_name}")
        return

    pdf_bytes = p.read_bytes()
    size_mb = len(pdf_bytes) / 1_000_000

    data = base64.b64encode(pdf_bytes).decode("utf-8")
    src = f"data:application/pdf;base64,{data}#page={page}"

    st.markdown(
        f'<iframe src="{src}" width="100%" height="600" '
        f'style="border:1px solid #3c4048; border-radius:8px;"></iframe>',
        unsafe_allow_html=True,
    )
    st.caption(f"{doc_name} · {size_mb:.2f} MB · opened at page {page}")
    st.download_button(
        "⧉ Download / open in external viewer",
        data=pdf_bytes,
        file_name=doc_name,
        mime="application/pdf",
        key=f"dl_{doc_name}_{page}",
    )

# Header

st.markdown('<div class="lex-header"><h1>⚖️ LexRAG</h1>'
            '<div class="lex-sub">Hybrid + Graph retrieval over US tax &amp; legal documents '
            '· grounded answers with verifiable citations</div></div>',
            unsafe_allow_html=True)

engine = load_engine()

if "history" not in st.session_state:
    st.session_state.history = []   # list of result dicts

# Query input

def is_no_answer(text):
    t = (text or "").lower()
    markers = [
        "do not contain an answer",
        "does not contain an answer",
        "no relevant", "not found in", "cannot find",
        "no information", "insufficient", "unable to answer",
    ]
    return any(m in t for m in markers)

with st.form("ask", clear_on_submit=False):
    q = st.text_input("Ask a legal question",
                      placeholder="e.g. Does the ADEA validly abrogate state sovereign immunity?")
    c1, c2 = st.columns([1, 5])
    submitted = c1.form_submit_button("Ask")

if submitted and q.strip():
    with st.spinner("Retrieving and reasoning over sources…"):
        res = answer_query(q.strip(), summarize=False)
    st.session_state.history.insert(0, res)

# Render history (newest first)

for idx, res in enumerate(st.session_state.history):
    st.markdown(f"**Q:** {res['query']}")
    st.markdown(f'<div class="answer-card">{res["answer"]}</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="meta">Model: {res["model_used"]} · {res["elapsed_sec"]}s'
        f'{" · cached" if res.get("from_cache") else ""}</div>',
        unsafe_allow_html=True)

    if is_no_answer(res["answer"]):
        st.caption("No relevant documents were found for this question. "
                   "No sources or summary are available.")
    else:
        b1, b2 = st.columns([1, 6])
        if b1.button("↳ Summarize", key=f"sum_{idx}"):
            with st.spinner("Summarizing…"):
                sres = answer_query(res["query"], summarize=True)
            st.markdown('<div class="answer-card"><b>Summary</b><br>'
                        f'{sres["answer"]}</div>', unsafe_allow_html=True)
        with st.expander(f"📎 Sources & verification ({len(res['sources'])})"):
            for j, s in enumerate(res["sources"]):
                graph = '<span class="graph-badge">via citation graph</span>' if s["via_graph"] else ""
                kind = '<span class="src-badge">TABLE</span>' if s["source_kind"] == "table" else ""
                st.markdown(
                    f'**{s["doc_name"]}**, p.{s["page_number"]} '
                    f'<span class="src-badge">{s["doc_type"]}</span>{kind}{graph}',
                    unsafe_allow_html=True)
                st.markdown(f'<div class="meta">{s["text"][:600]}…</div>',
                            unsafe_allow_html=True)
                if st.button("Open source PDF at this page", key=f"pdf_{idx}_{j}"):
                    show_pdf(s["doc_name"], s["page_number"])
                st.divider()

if not st.session_state.history:
    st.info("Ask a question above to see grounded, cited answers with openable source PDFs.")