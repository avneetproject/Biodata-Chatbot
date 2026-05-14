"""
Streamlit UI — Biological Knowledge Discovery Chatbot
Run with:  streamlit run app.py
"""

import os
import json
import time

os.chdir(os.path.dirname(os.path.abspath(__file__)))

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

import streamlit as st

try:
    import faiss
    import anthropic
    from sentence_transformers import SentenceTransformer
except ImportError as exc:
    st.error(f"Missing dependency: {exc}")
    st.stop()

from rag_answer_claude import (
    build_bm25_index,
    hybrid_retrieve,
    generate_answer,
    INDEX_FILE,
    META_FILE,
    EMBEDDING_MODEL,
    CLAUDE_MODEL,
)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Biological Knowledge Discovery Chatbot",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    "<style>div.block-container{padding-top:1.5rem;padding-bottom:1rem}</style>",
    unsafe_allow_html=True,
)

_EXAMPLE_QUERIES = [
    "Which protein is responsible for oxygen transport in blood?",
    "What does HBA1 do?",
    "Tell me about P69905.",
    "What does TP53 do?",
]

_CONFIDENCE_STYLE = {
    "high":   ("#1a7f3c", "#d4f0dc", "High"),
    "medium": ("#a05a00", "#fff3cd", "Medium"),
    "low":    ("#922b21", "#fde8e7", "Low"),
}

_QUERY_TYPE_STYLE = {
    "natural":   ("#1a4fa0", "#dce8fb", "Semantic Search"),
    "gene":      ("#5a1a8a", "#ede0f5", "Gene Symbol"),
    "accession": ("#8a4a00", "#fff0d9", "Accession ID"),
}


# ─────────────────────────────────────────────────────────────────────────────
# CACHED LOADERS
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading knowledge base…")
def _load_index():
    index = faiss.read_index(INDEX_FILE)
    with open(META_FILE, encoding="utf-8") as fh:
        metadata = json.load(fh)
    return index, metadata


@st.cache_resource(show_spinner="Building BM25 index…")
def _load_bm25(_metadata):
    return build_bm25_index(_metadata)


@st.cache_resource(show_spinner="Loading embedding model…")
def _load_embedder():
    return SentenceTransformer(EMBEDDING_MODEL)


@st.cache_resource
def _load_client():
    key = os.environ.get("ANTHROPIC_API_KEY")
    return anthropic.Anthropic(api_key=key) if key else None


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def _badge(text, fg, bg):
    return (
        f'<span style="background:{bg};color:{fg};padding:2px 10px;'
        f'border-radius:20px;font-size:0.78em;font-weight:700">{text}</span>'
    )

def _confidence_badge(level):
    fg, bg, label = _CONFIDENCE_STYLE.get(level, ("#333", "#eee", "Unknown"))
    return _badge(f"Confidence: {label}", fg, bg)

def _query_type_badge(qtype):
    fg, bg, label = _QUERY_TYPE_STYLE.get(qtype, ("#333", "#eee", qtype.title()))
    return _badge(label, fg, bg)


def _run_pipeline(query: str):
    """Execute retrieval + generation; store result in session state."""
    with st.spinner("Retrieving protein records and generating answer…"):
        t0 = time.time()
        try:
            query_type, chunks = hybrid_retrieve(
                query, embed_model, faiss_index, bm25, metadata
            )
            answer_data = generate_answer(client, query, chunks)
            st.session_state.result = {
                "query":      query,
                "query_type": query_type,
                "chunks":     chunks,
                "answer":     answer_data,
                "elapsed_ms": (time.time() - t0) * 1000,
            }
        except anthropic.APIError as exc:
            st.error(f"Claude API error: {exc}")
        except Exception as exc:
            st.error(f"Error: {exc}")


# ─────────────────────────────────────────────────────────────────────────────
# LOAD RESOURCES
# ─────────────────────────────────────────────────────────────────────────────
try:
    faiss_index, metadata = _load_index()
except Exception as exc:
    st.error(f"Could not load knowledge base: {exc}")
    st.stop()

bm25        = _load_bm25(metadata)
embed_model = _load_embedder()
client      = _load_client()


# ─────────────────────────────────────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────────────────────────────────────
if "result"        not in st.session_state: st.session_state.result        = None
if "pending_query" not in st.session_state: st.session_state.pending_query = None
if "input_ver"     not in st.session_state: st.session_state.input_ver     = 0


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🧬 BDFP")
    st.markdown("**Biological Data Foundation Project**")
    st.divider()
    st.markdown(
        "Hybrid RAG pipeline over **20,434 UniProt human proteins**. "
        "Combines FAISS semantic search + BM25 keyword search, "
        "then generates a grounded answer with Anthropic Claude."
    )
    st.divider()
    st.markdown("**Pipeline**")
    st.markdown("- FAISS semantic vector search")
    st.markdown("- BM25 keyword search")
    st.markdown("- Query-aware hybrid fusion (RRF)")
    st.markdown("- Claude structured answer generation")
    st.divider()
    st.caption(f"Model: {CLAUDE_MODEL}")
    st.caption(f"Embedder: {EMBEDDING_MODEL}")
    st.caption(f"{len(metadata):,} chunks indexed")
    if not client:
        st.warning("ANTHROPIC_API_KEY not set — add it to your .env file.")


# ─────────────────────────────────────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("## Biological Knowledge Discovery Chatbot")
st.caption("Ask about a human protein, gene name, or UniProt accession ID.")


# ─────────────────────────────────────────────────────────────────────────────
# EXAMPLE PROMPTS
# Example buttons set pending_query + bump input_ver so the text input
# gets a fresh key (forcing value= to actually apply), then rerun.
# The pipeline fires automatically when pending_query is detected below.
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("**Example prompts:**")
ex_cols = st.columns(len(_EXAMPLE_QUERIES))
for col, q in zip(ex_cols, _EXAMPLE_QUERIES):
    if col.button(q, key=f"ex_{hash(q)}", use_container_width=True):
        st.session_state.pending_query = q
        st.session_state.input_ver    += 1
        st.session_state.result        = None
        st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
# INPUT FORM
# ─────────────────────────────────────────────────────────────────────────────
with st.form("query_form", clear_on_submit=False):
    col_input, col_btn = st.columns([6, 1])
    with col_input:
        # Changing key forces a fresh widget so value= from pending_query applies
        query_input = st.text_input(
            "Question",
            value=st.session_state.pending_query or "",
            key=f"qi_{st.session_state.input_ver}",
            placeholder="e.g. Which protein is responsible for oxygen transport in blood?",
            label_visibility="collapsed",
        )
    with col_btn:
        submitted = st.form_submit_button("Submit", type="primary", use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# RUN PIPELINE
# pending_query  → triggered by example button click
# submitted      → triggered by the form Submit button
# ─────────────────────────────────────────────────────────────────────────────
if not client:
    if submitted or st.session_state.pending_query:
        st.error("ANTHROPIC_API_KEY is not set — add it to your .env file and restart.")
    st.session_state.pending_query = None
else:
    if st.session_state.pending_query:
        _run_pipeline(st.session_state.pending_query)
        st.session_state.pending_query = None
    elif submitted and query_input.strip():
        _run_pipeline(query_input)


# ─────────────────────────────────────────────────────────────────────────────
# RESULTS
# ─────────────────────────────────────────────────────────────────────────────
res = st.session_state.result
if not res:
    st.stop()

answer     = res["answer"]
confidence = answer.get("confidence", "low")
chunks     = res["chunks"]
query_type = res["query_type"]

st.divider()

# ── 1. Answer ─────────────────────────────────────────────────────────────────
st.markdown(
    f"**Answer** &nbsp; {_confidence_badge(confidence)} &nbsp; "
    f"{_query_type_badge(query_type)} &nbsp; "
    f"<span style='color:#888;font-size:0.8em'>{res['elapsed_ms']:.0f} ms · {len(chunks)} chunks</span>",
    unsafe_allow_html=True,
)

answer_text = answer.get("answer", "_No answer returned._")
st.markdown(
    f"""
    <div style="
        font-size: 1.15em;
        line-height: 1.75;
        padding: 1rem 1.25rem;
        margin: 0.5rem 0 1rem 0;
        background: #f0f4ff;
        border-left: 5px solid #4e8df5;
        border-radius: 6px;
        color: #1a1a2e;
    ">{answer_text}</div>
    """,
    unsafe_allow_html=True,
)

# ── 2 & 3. Primary + Supporting Proteins (side by side) ──────────────────────
pp      = answer.get("primary_protein") or {}
sp_list = answer.get("supporting_proteins") or []

if pp or sp_list:
    n_sp   = len(sp_list)
    widths = [2] + [1] * n_sp
    cols   = st.columns(widths)

    with cols[0]:
        st.markdown("**Primary Protein**")
        with st.container(border=True):
            st.markdown(f"**{pp.get('protein_name') or '—'}**")
            st.markdown(
                f"Gene &nbsp;&nbsp;&nbsp;&nbsp;&nbsp; `{pp.get('gene_name') or '—'}`  \n"
                f"Accession `{pp.get('accession') or '—'}`"
            )
            if pp.get("function"):
                st.caption(pp["function"])

    for col, sp in zip(cols[1:], sp_list):
        with col:
            st.markdown("**Supporting**")
            with st.container(border=True):
                st.markdown(f"**{sp.get('protein_name') or '—'}**")
                st.markdown(
                    f"Gene &nbsp;&nbsp;&nbsp;&nbsp;&nbsp; `{sp.get('gene_name') or '—'}`  \n"
                    f"Accession `{sp.get('accession') or '—'}`"
                )

# ── 4. Top Retrieved Protein Cards ───────────────────────────────────────────
st.markdown("**Top Retrieved Proteins**")
for i, chunk in enumerate(chunks, 1):
    gene = chunk.get("gene_name") or "—"
    with st.container(border=True):
        c_rank, c_info, c_score = st.columns([1, 8, 2])
        c_rank.markdown(f"**#{i}**")
        c_info.markdown(
            f"**{chunk['protein_name']}** &nbsp;·&nbsp; "
            f"Gene: `{gene}` &nbsp;·&nbsp; Accession: `{chunk['accession']}`"
        )
        c_score.markdown(
            f"<div style='text-align:right;color:#555;font-size:0.82em'>"
            f"RRF<br><code>{chunk['rrf_score']:.5f}</code></div>",
            unsafe_allow_html=True,
        )

# ── 5. Query Type and Retrieval Score ────────────────────────────────────────
with st.container(border=True):
    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown("**Query Type**")
        st.markdown(_query_type_badge(query_type), unsafe_allow_html=True)
    m2.metric("Chunks Retrieved", len(chunks))
    m3.metric("Total Latency",    f"{res['elapsed_ms']:.0f} ms")

# ── 6. Raw Retrieved Context (expander) ──────────────────────────────────────
with st.expander("Raw Retrieved Context", expanded=False):
    for i, chunk in enumerate(chunks, 1):
        gene = chunk.get("gene_name") or "—"
        st.markdown(
            f"**Record {i} — {chunk['protein_name']}** &nbsp;·&nbsp; "
            f"Gene: `{gene}` &nbsp;·&nbsp; "
            f"Accession: `{chunk['accession']}` &nbsp;·&nbsp; "
            f"RRF: `{chunk['rrf_score']:.5f}`"
        )
        text = chunk.get("text", "")
        st.text_area(
            label="ctx",
            value=text[:600] + "…" if len(text) > 600 else text,
            height=110,
            disabled=True,
            label_visibility="collapsed",
            key=f"ctx_{i}_{hash(chunk['accession'])}",
        )
        if i < len(chunks):
            st.divider()
