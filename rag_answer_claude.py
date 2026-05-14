"""
=============================================================
  RAG Pipeline: Answer Generation via Anthropic Claude
  Project: Biological Knowledge Discovery Using RAG & AWS
  Stage:   5 of 5  (final stage)
=============================================================

WHAT THIS SCRIPT DOES:
  1. Loads the FAISS index, BM25 index, and chunk metadata
  2. Takes a user query, runs hybrid retrieval (top-5 chunks)
  3. Builds a grounded prompt with retrieved chunks as context
  4. Calls Claude with native structured-output mode (guaranteed JSON)
  5. Validates the JSON shape and displays the result

WHY CLAUDE?
  - Stronger at grounded RAG tasks than 8B local models
  - Native structured outputs (released Nov 2025) → schema-guaranteed JSON
  - Better at "I don't know" honesty than most open models, reducing hallucination

PREREQUISITES:
  pip install anthropic faiss-cpu numpy sentence-transformers rank-bm25
  Set your API key as an environment variable:
    Windows (cmd):     set ANTHROPIC_API_KEY=sk-ant-...
    Windows (PS):      $env:ANTHROPIC_API_KEY="sk-ant-..."
    Linux/Mac:         export ANTHROPIC_API_KEY=sk-ant-...
  (Or use a .env file with python-dotenv.)

USAGE:
  python rag_answer_claude.py
    → runs three demo queries
  python rag_answer_claude.py "your custom query here"
    → answers a single query
=============================================================
"""

import os
import sys
import json
import time
import re
import numpy as np
import faiss
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

# Load ANTHROPIC_API_KEY from .env file in the project directory.
# Keeps the key out of source code and out of shell history.
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    print("WARNING: python-dotenv not installed. Falling back to system env vars.")
    print("         Run: pip install python-dotenv")

try:
    import anthropic
except ImportError:
    print("ERROR: 'anthropic' package not installed. Run: pip install anthropic")
    sys.exit(1)


# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
INDEX_FILE       = "bio_index.faiss"
META_FILE        = "bio_index_meta.json"
EMBEDDING_MODEL  = "all-MiniLM-L6-v2"

# Claude config
# Claude Haiku 4.5 is the cheap+fast pick, good enough for grounded RAG.
# If you want best quality, swap to "claude-sonnet-4-5" or "claude-opus-4-5".
CLAUDE_MODEL     = "claude-haiku-4-5"
LLM_TEMPERATURE  = 0.1                # low → more grounded, less creative
LLM_MAX_TOKENS   = 1024
TOP_K_CHUNKS     = 5

# Retrieval config (mirrors hybrid_retrieval_v2.py)
TOP_K_PER_SYSTEM    = 20
RRF_K               = 60
RRF_FLOOR_N         = 10
ID_FIELD_BOOST      = 3
BM25_RELATIVE_FLOOR = 0.55
W_FAISS_DEFAULT     = 1.0
W_BM25_NATURAL      = 1.0
W_BM25_GENE         = 2.0
W_BM25_ACCESSION    = 3.0

STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "can",
    "could", "did", "do", "does", "doing", "for", "from", "had", "has",
    "have", "having", "he", "her", "here", "hers", "him", "his", "how",
    "i", "if", "in", "into", "is", "it", "its", "itself", "let", "me",
    "my", "of", "on", "or", "our", "ours", "out", "over", "own", "should",
    "so", "some", "such", "than", "that", "the", "their", "them", "then",
    "there", "these", "they", "this", "those", "through", "to", "too",
    "under", "until", "up", "very", "was", "we", "were", "what", "when",
    "where", "which", "while", "who", "whom", "why", "will", "with",
    "would", "you", "your", "yours", "tell", "about", "show",
})

ACCESSION_RE = re.compile(r"\b[A-Z][A-Z0-9]{5,9}\b")
GENE_RE      = re.compile(r"\b[A-Z][A-Z0-9]{1,7}\b")
NOT_GENES    = {
    "DNA", "RNA", "PCR", "ATP", "ADP", "GTP", "GDP", "NAD", "NADP", "ROS",
    "MRNA", "TRNA", "RRNA", "SNRNA", "MIRNA", "LNCRNA",
    "CSV", "JSON", "API", "AWS", "GPU", "CPU", "RAM",
    "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X",
}


# ─────────────────────────────────────────────
# JSON SCHEMA FOR LLM OUTPUT
# ─────────────────────────────────────────────
# Anthropic's native structured outputs require additionalProperties: false
# and all properties listed in `required`. The model is constrained at
# decode time via grammar compilation, so the JSON shape is guaranteed.
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {
            "type": "string",
            "description": "Concise natural-language answer to the user's question, grounded in the retrieved protein records. 2-5 sentences."
        },
        "primary_protein": {
            "type": "object",
            "description": "The single protein that best answers the query.",
            "properties": {
                "protein_name": {"type": "string"},
                "gene_name":    {"type": "string"},
                "accession":    {"type": "string"},
                "function":     {"type": "string", "description": "Brief paraphrase of the protein's function."}
            },
            "required": ["protein_name", "gene_name", "accession", "function"],
            "additionalProperties": False
        },
        "supporting_proteins": {
            "type": "array",
            "description": "Up to 3 other relevant proteins from the retrieved set. Empty array if none apply.",
            "items": {
                "type": "object",
                "properties": {
                    "protein_name": {"type": "string"},
                    "gene_name":    {"type": "string"},
                    "accession":    {"type": "string"}
                },
                "required": ["protein_name", "gene_name", "accession"],
                "additionalProperties": False
            }
        },
        "confidence": {
            "type": "string",
            "enum": ["high", "medium", "low"],
            "description": "How well the retrieved chunks address the query. Low if the chunks don't really answer it."
        }
    },
    "required": ["answer", "primary_protein", "supporting_proteins", "confidence"],
    "additionalProperties": False
}


# ─────────────────────────────────────────────
# UTILITIES (carried over from v2)
# ─────────────────────────────────────────────
def _safe_str(v) -> str:
    if v is None:
        return ""
    s = str(v).strip()
    return "" if s.lower() == "nan" else s


def tokenize(text: str) -> list[str]:
    text = text.lower()
    return [t for t in re.findall(r"[a-z0-9]+", text) if t and t not in STOPWORDS]


def classify_query(query: str) -> tuple[str, float]:
    for token in ACCESSION_RE.findall(query):
        if any(c.isdigit() for c in token):
            return "accession", W_BM25_ACCESSION
    for token in GENE_RE.findall(query):
        if token not in NOT_GENES:
            return "gene", W_BM25_GENE
    return "natural", W_BM25_NATURAL


# ─────────────────────────────────────────────
# RETRIEVAL
# ─────────────────────────────────────────────
def build_bm25_index(metadata):
    tokenized_corpus = []
    for chunk in metadata:
        boosted_ids = " ".join([
            _safe_str(chunk["accession"]),
            _safe_str(chunk["gene_name"]),
        ] * ID_FIELD_BOOST)
        doc = boosted_ids + " " + _safe_str(chunk["text"])
        tokenized_corpus.append(tokenize(doc))
    return BM25Okapi(tokenized_corpus)


def faiss_search(query, model, index, top_k):
    qv = model.encode([query], convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(qv)
    scores, indices = index.search(qv, top_k)
    return list(zip(indices[0].tolist(), scores[0].tolist()))


def bm25_search(query, bm25, top_k):
    tokens = tokenize(query)
    if not tokens:
        return []
    scores = bm25.get_scores(tokens)
    top_indices = np.argsort(scores)[::-1][:top_k]
    hits = [(int(i), float(scores[i])) for i in top_indices if scores[i] > 0]
    if not hits:
        return []
    threshold = hits[0][1] * BM25_RELATIVE_FLOOR
    return [(i, s) for i, s in hits if s >= threshold]


def weighted_rrf(faiss_hits, bm25_hits, w_faiss, w_bm25, k=RRF_K, floor_n=RRF_FLOOR_N):
    scores = {}
    for rank, (idx, _) in enumerate(faiss_hits, start=1):
        if rank <= floor_n:
            scores[idx] = scores.get(idx, 0.0) + w_faiss * (1.0 / (k + rank))
    for rank, (idx, _) in enumerate(bm25_hits, start=1):
        if rank <= floor_n:
            scores[idx] = scores.get(idx, 0.0) + w_bm25 * (1.0 / (k + rank))
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def hybrid_retrieve(query, model, index, bm25, metadata, top_k=TOP_K_CHUNKS):
    """Returns (query_type, list_of_chunks_with_scores)."""
    query_type, w_bm25 = classify_query(query)
    faiss_hits = faiss_search(query, model, index, TOP_K_PER_SYSTEM)
    bm25_hits  = bm25_search(query, bm25, TOP_K_PER_SYSTEM)
    fused      = weighted_rrf(faiss_hits, bm25_hits, W_FAISS_DEFAULT, w_bm25)
    
    seen = set()
    results = []
    for idx, score in fused:
        c = metadata[idx]
        if c["accession"] in seen:
            continue
        seen.add(c["accession"])
        results.append({**c, "rrf_score": score})
        if len(results) >= top_k:
            break
    return query_type, results


# ─────────────────────────────────────────────
# PROMPT BUILDING
# ─────────────────────────────────────────────
SYSTEM_PROMPT = """You are a biological research assistant that answers questions about human proteins using ONLY the provided protein records. You must:

- Ground every claim in the retrieved records. Do NOT use prior knowledge or invent details.
- If the records do not contain a satisfying answer, say so honestly via low confidence — do not stretch a weak match into a strong claim.
- Be concise and precise. Use scientific terminology accurately.
- Identify ONE primary protein that best answers the question.
- List up to 3 supporting proteins if other records are also relevant; empty array if none.
- The retrieved records may include irrelevant proteins; pick only what genuinely answers the query."""


def build_user_prompt(query: str, chunks: list[dict]) -> str:
    """Format query + retrieved chunks as numbered records."""
    lines = [f"USER QUERY: {query}", "", "RETRIEVED PROTEIN RECORDS:"]
    for i, chunk in enumerate(chunks, 1):
        lines.append(f"\n--- Record {i} ---")
        lines.append(f"Accession:    {chunk['accession']}")
        lines.append(f"Protein Name: {chunk['protein_name']}")
        lines.append(f"Gene Name:    {_safe_str(chunk['gene_name']) or '[not annotated]'}")
        text = chunk["text"]
        if "Function: " in text:
            func = text.split("Function: ", 1)[1].strip()
        else:
            func = text
        if len(func) > 800:
            func = func[:800] + "..."
        lines.append(f"Function:     {func}")
    
    lines.append("\nReturn JSON matching the schema. Confidence guidance:")
    lines.append("  • 'high'   — a record clearly and directly answers the query")
    lines.append("  • 'medium' — a record probably answers but isn't a perfect match")
    lines.append("  • 'low'    — no record really matches the query")
    return "\n".join(lines)


# ─────────────────────────────────────────────
# CLAUDE API CALL
# ─────────────────────────────────────────────
def generate_answer(client, query: str, chunks: list[dict]) -> dict:
    """
    Call Claude with native structured-output mode.
    
    SDK version note: In anthropic SDK 0.75, structured outputs live under
    client.beta.messages.create() with output_format + betas=[...]. Newer
    SDKs unify this under client.messages.create(output_config=...). We use
    the beta namespace here for compatibility with 0.75.
    
    The schema is enforced via constrained decoding — the model literally
    cannot emit tokens that would violate the schema. Schema conformance
    is guaranteed; factual correctness is not (that's on grounding).
    """
    user_prompt = build_user_prompt(query, chunks)
    
    response = client.beta.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=LLM_MAX_TOKENS,
        temperature=LLM_TEMPERATURE,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_prompt}],
        betas=["structured-outputs-2025-11-13"],
        output_format={
            "type": "json_schema",
            "schema": ANSWER_SCHEMA,
        },
    )
    
    raw = response.content[0].text
    return json.loads(raw)


# ─────────────────────────────────────────────
# DISPLAY
# ─────────────────────────────────────────────
def render_answer(query: str, query_type: str, chunks: list[dict],
                  answer: dict, latency_ms: float):
    print(f"\n{'='*72}")
    print(f" QUERY: {query}")
    print(f" Type:  {query_type}    Latency: {latency_ms:.0f} ms")
    print(f"{'='*72}")
    
    print(f"\n RETRIEVED CHUNKS (top {len(chunks)}):")
    for i, c in enumerate(chunks, 1):
        print(f"   {i}. [{c['accession']:12s}] {c['protein_name'][:55]:55s} (rrf={c['rrf_score']:.4f})")
    
    print(f"\n CLAUDE ANSWER  (confidence: {answer.get('confidence', '?').upper()}):")
    print(f"   {answer.get('answer', '[no answer]')}")
    
    pp = answer.get("primary_protein", {})
    print(f"\n PRIMARY PROTEIN:")
    print(f"   {pp.get('protein_name', '?')}  ({pp.get('gene_name', '?')})  —  {pp.get('accession', '?')}")
    print(f"   Function: {pp.get('function', '?')[:240]}")
    
    sp = answer.get("supporting_proteins", []) or []
    if sp:
        print(f"\n SUPPORTING PROTEINS:")
        for s in sp:
            print(f"   • {s.get('protein_name', '?')} ({s.get('gene_name', '?')}) — {s.get('accession', '?')}")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    print("\n" + "="*72)
    print("  RAG Answer Generation — Biological Chatbot (Claude)")
    print("="*72)
    
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("\nERROR: ANTHROPIC_API_KEY environment variable not set.")
        print("  Windows (cmd):   set ANTHROPIC_API_KEY=sk-ant-...")
        print("  Windows (PS):    $env:ANTHROPIC_API_KEY=\"sk-ant-...\"")
        print("  Linux/Mac:       export ANTHROPIC_API_KEY=sk-ant-...")
        sys.exit(1)
    
    print(f"\n[setup] Loading FAISS + metadata...")
    index = faiss.read_index(INDEX_FILE)
    with open(META_FILE) as f:
        metadata = json.load(f)
    print(f"        ✓ {index.ntotal:,} vectors loaded")
    
    print(f"[setup] Building BM25 index...")
    bm25 = build_bm25_index(metadata)
    print(f"        ✓ BM25 ready")
    
    print(f"[setup] Loading embedding model: {EMBEDDING_MODEL}...")
    embed_model = SentenceTransformer(EMBEDDING_MODEL)
    print(f"        ✓ Embedder ready")
    
    print(f"[setup] Initializing Claude client (model: {CLAUDE_MODEL})...")
    client = anthropic.Anthropic()
    print(f"        ✓ Client ready")
    
    if len(sys.argv) > 1:
        queries = [" ".join(sys.argv[1:])]
    else:
        queries = [
            "Which protein is responsible for oxygen transport in blood?",
            "What does the gene HBA1 do?",
            "Tell me about A0A0C5B5G6",
        ]
    
    for query in queries:
        t0 = time.time()
        try:
            query_type, chunks = hybrid_retrieve(query, embed_model, index, bm25, metadata)
            answer = generate_answer(client, query, chunks)
            elapsed = (time.time() - t0) * 1000
            render_answer(query, query_type, chunks, answer, elapsed)
        except anthropic.APIError as e:
            print(f"\n  Claude API error on query '{query}': {e}")
        except json.JSONDecodeError as e:
            print(f"\n  JSON decode error on query '{query}': {e}")
    
    print(f"\n{'='*72}\n")


if __name__ == "__main__":
    main()
