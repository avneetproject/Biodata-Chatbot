"""
=============================================================
  RAG Pipeline: Hybrid Retrieval v2 (Query-Aware Fusion)
  Project: Biological Knowledge Discovery Using RAG & AWS
  Stage:   4 of 5
=============================================================

WHAT'S NEW vs v1:
  v1 used vanilla RRF (Reciprocal Rank Fusion) which weights both
  retrievers equally. Empirically that hurt us:
    - Query "HBA1" → BM25 found HBA1 at rank 1, FAISS found HBP1
      at rank 1, RRF tied them at 0.0164, HBP1 won the tiebreak.
    - Same problem for the accession query (MOTS-c was tied with
      a wrong answer and lost).

  v2 detects the query type and weights the retrievers accordingly:
    - Accession-like query  → BM25 weight 3.0  (lexical is king)
    - Gene-symbol-like query → BM25 weight 2.0  (lexical strongly preferred)
    - Natural language query → BM25 weight 1.0  (equal — semantic shines)

  This mirrors what Elasticsearch/OpenSearch do via per-field boosts,
  but at the fusion layer where we have full control.

SETUP:
  pip install rank-bm25 faiss-cpu numpy sentence-transformers
=============================================================
"""

import json
import re
import time
import numpy as np
import faiss
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
INDEX_FILE       = "bio_index.faiss"
META_FILE        = "bio_index_meta.json"
EMBEDDING_MODEL  = "all-MiniLM-L6-v2"

TOP_K_PER_SYSTEM = 20
TOP_K_FINAL      = 5
RRF_K            = 60
ID_FIELD_BOOST   = 3       # how many times ID fields are repeated in BM25 docs

# Top-N filter: a doc only earns RRF score from a system if it's in the
# top N of that system. Prevents "mediocre in both lists wins overall" bug.
RRF_FLOOR_N      = 10

# BM25 score-gap filter: BM25 hits with score < TOP_HIT * BM25_RELATIVE_FLOOR
# don't earn RRF score. Cuts off the long tail of weak filler-word matches
# that pollute results when only 1-2 docs are truly relevant.
BM25_RELATIVE_FLOOR = 0.55

# Standard English stopwords. Critical for BM25 — without this, common
# words from natural-language queries ("what does the gene") match
# "Does not deaminate..." style function text via shared filler.
# Keep biology terms OUT of this list (gene, protein, cell, etc.).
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

# Query-aware fusion weights
W_FAISS_DEFAULT  = 1.0
W_BM25_NATURAL   = 1.0     # natural language query
W_BM25_GENE      = 2.0     # query contains a gene-symbol-like token
W_BM25_ACCESSION = 3.0     # query contains an accession-like token

# Toggle this once to confirm hypothesis, then leave it False
RUN_DIAGNOSTIC   = True


# ─────────────────────────────────────────────
# QUERY TYPE DETECTION
# ─────────────────────────────────────────────
# UniProt accession pattern (official spec):
#   [O,P,Q] [0-9] [A-Z,0-9]{3} [0-9]
#   OR [A-N,R-Z] [0-9] ([A-Z][A-Z,0-9]{2}) {1,2} [0-9]
# We use a simpler superset: 6–10 char alphanumeric token starting with a
# letter, containing at least one digit. Catches A0A0C5B5G6, P02144, Q8NDX9.
ACCESSION_RE = re.compile(r"\b[A-Z][A-Z0-9]{5,9}\b")

# Gene-symbol heuristic: short ALL-CAPS token, may contain digits, length 2-8.
# Examples: HBA1, MT-RNR1, BLTP3B, HBB, MB. Excludes common English words.
# We require it to NOT be a real word by checking it's not in a stoplist.
GENE_RE = re.compile(r"\b[A-Z][A-Z0-9]{1,7}\b")

# Words that match GENE_RE but aren't gene symbols
NOT_GENES = {
    "DNA", "RNA", "PCR", "ATP", "ADP", "GTP", "GDP", "NAD", "NADP", "ROS",
    "MRNA", "TRNA", "RRNA", "SNRNA", "MIRNA", "LNCRNA",
    "CSV", "JSON", "API", "AWS", "GPU", "CPU", "RAM",
    "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X",
}


def classify_query(query: str) -> tuple[str, float]:
    """
    Returns (query_type, bm25_weight).
    query_type is one of: 'accession', 'gene', 'natural'
    """
    # Check for accession first (most specific)
    for token in ACCESSION_RE.findall(query):
        # Must contain at least one digit to be an accession
        if any(c.isdigit() for c in token):
            return "accession", W_BM25_ACCESSION
    
    # Then check for gene symbols
    for token in GENE_RE.findall(query):
        if token not in NOT_GENES:
            # Real gene symbols often have a digit (HBA1, BLTP3B) or are
            # short uppercase clusters (MB, HBB). Ones without digits and
            # length >= 4 are riskier — could be acronyms. We accept anyway
            # because BM25 will handle false positives gracefully (no match
            # = zero contribution to score).
            return "gene", W_BM25_GENE
    
    return "natural", W_BM25_NATURAL


# ─────────────────────────────────────────────
# UTILITIES (unchanged from v1)
# ─────────────────────────────────────────────
def _safe_str(v) -> str:
    if v is None:
        return ""
    s = str(v).strip()
    return "" if s.lower() == "nan" else s


def tokenize(text: str) -> list[str]:
    """
    Lowercase + split on non-alphanumeric, preserving accession-like tokens.
    Drops English stopwords so BM25 doesn't match on filler words like
    'does', 'about', 'what'. Keeps domain terms (protein, gene, cell, etc.).
    """
    text = text.lower()
    return [
        t for t in re.findall(r"[a-z0-9]+", text)
        if t and t not in STOPWORDS
    ]


# ─────────────────────────────────────────────
# LOADING & INDEX BUILDING
# ─────────────────────────────────────────────
def load_artifacts():
    print(f"\n[1/4] Loading FAISS index + metadata...")
    index = faiss.read_index(INDEX_FILE)
    with open(META_FILE) as f:
        metadata = json.load(f)
    print(f"      ✓ {index.ntotal:,} vectors  |  {len(metadata):,} metadata entries")
    return index, metadata


def build_bm25_index(metadata: list[dict]) -> BM25Okapi:
    print(f"\n[2/4] Building BM25 index ({len(metadata):,} chunks)...")
    
    tokenized_corpus = []
    for chunk in metadata:
        # Only boost true identifiers (accession + gene), NOT protein name.
        # Protein names contain filler words ("alpha chain", "histocompatibility")
        # that, when boosted, cause unrelated proteins with similar filler to
        # rank artificially high. The protein name still appears once in the
        # full text below — it just doesn't get repeated.
        boosted_ids = " ".join([
            _safe_str(chunk["accession"]),
            _safe_str(chunk["gene_name"]),
        ] * ID_FIELD_BOOST)
        doc = boosted_ids + " " + _safe_str(chunk["text"])
        tokenized_corpus.append(tokenize(doc))
    
    bm25 = BM25Okapi(tokenized_corpus)
    print(f"      ✓ BM25 index built ({np.mean([len(d) for d in tokenized_corpus]):.0f} avg tokens/doc)")
    return bm25


# ─────────────────────────────────────────────
# RETRIEVAL
# ─────────────────────────────────────────────
def faiss_search(query, model, index, top_k):
    qv = model.encode([query], convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(qv)
    scores, indices = index.search(qv, top_k)
    return list(zip(indices[0].tolist(), scores[0].tolist()))


def bm25_search(query, bm25, top_k, relative_floor=BM25_RELATIVE_FLOOR):
    """
    Returns BM25 hits, but filters out the long tail of weak matches.
    
    A hit is kept only if its score is at least relative_floor * top_score.
    This stops weak filler-word matches from polluting results when
    only 1-2 docs are truly relevant (e.g. an accession query where
    only the actual MOTS-c chunks should win).
    """
    tokens = tokenize(query)
    if not tokens:
        return []
    
    scores = bm25.get_scores(tokens)
    top_indices = np.argsort(scores)[::-1][:top_k]
    
    hits = [(int(i), float(scores[i])) for i in top_indices if scores[i] > 0]
    if not hits:
        return []
    
    # Apply relative-floor cutoff: drop hits weaker than X% of top hit
    top_score = hits[0][1]
    threshold = top_score * relative_floor
    return [(i, s) for i, s in hits if s >= threshold]


def weighted_rrf(faiss_hits, bm25_hits, w_faiss, w_bm25, k=RRF_K, floor_n=RRF_FLOOR_N):
    """
    Weighted Reciprocal Rank Fusion with a top-N floor.
    
    For each doc:  score = w_faiss * 1/(k + faiss_rank) + w_bm25 * 1/(k + bm25_rank)
    
    A doc only earns score from a system if it's in the top `floor_n` of that
    system. This prevents the "mediocre in both lists wins" pathology we saw
    in v1 (e.g. AMBP at FAISS rank 16 + BM25 rank 18 beating Myoglobin at
    FAISS rank 1 just because it appeared in both).
    
    Higher weights mean that system's ranking matters more.
    """
    scores = {}
    debug = {}
    
    for rank, (idx, s) in enumerate(faiss_hits, start=1):
        debug.setdefault(idx, {}).update({"faiss_rank": rank, "faiss_score": s})
        if rank <= floor_n:
            scores[idx] = scores.get(idx, 0.0) + w_faiss * (1.0 / (k + rank))
    
    for rank, (idx, s) in enumerate(bm25_hits, start=1):
        debug.setdefault(idx, {}).update({"bm25_rank": rank, "bm25_score": s})
        if rank <= floor_n:
            scores[idx] = scores.get(idx, 0.0) + w_bm25 * (1.0 / (k + rank))
    
    fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [(idx, score, debug[idx]) for idx, score in fused]


def hybrid_search(query, model, index, bm25, metadata, top_k=TOP_K_FINAL, dedupe=True):
    query_type, w_bm25 = classify_query(query)
    
    faiss_hits = faiss_search(query, model, index, TOP_K_PER_SYSTEM)
    bm25_hits  = bm25_search(query, bm25, TOP_K_PER_SYSTEM)
    fused      = weighted_rrf(faiss_hits, bm25_hits, W_FAISS_DEFAULT, w_bm25)
    
    # Dedupe by accession: keep only the highest-ranked chunk per protein.
    # A user asking "tell me about X" wants protein X once, not 3 chunks of it.
    # The LLM can still get all chunks of that protein later if needed.
    seen_accessions = set()
    results = []
    for idx, rrf_score, dbg in fused:
        c = metadata[idx]
        acc = c["accession"]
        if dedupe and acc in seen_accessions:
            continue
        seen_accessions.add(acc)
        results.append({
            "rrf_score":    rrf_score,
            "faiss_rank":   dbg.get("faiss_rank", "—"),
            "bm25_rank":    dbg.get("bm25_rank", "—"),
            "accession":    c["accession"],
            "protein_name": c["protein_name"],
            "gene_name":    c["gene_name"],
            "preview":      c["text"][:180],
        })
        if len(results) >= top_k:
            break
    return query_type, w_bm25, results


# ─────────────────────────────────────────────
# DIAGNOSTIC: shows all top-20 from each system
# ─────────────────────────────────────────────
def diagnostic(query, model, index, bm25, metadata):
    """Run once to verify why certain docs aren't co-occurring in both lists."""
    print(f"\n  --- DIAGNOSTIC for: '{query}' ---")
    faiss_hits = faiss_search(query, model, index, TOP_K_PER_SYSTEM)
    bm25_hits  = bm25_search(query, bm25, TOP_K_PER_SYSTEM)
    
    print(f"  Top 20 FAISS:")
    for r, (idx, s) in enumerate(faiss_hits, 1):
        c = metadata[idx]
        print(f"    {r:2d}. [{c['accession']}] {c['protein_name'][:50]} ({c['gene_name']})  cos={s:.3f}")
    
    print(f"  Top 20 BM25:")
    for r, (idx, s) in enumerate(bm25_hits, 1):
        c = metadata[idx]
        print(f"    {r:2d}. [{c['accession']}] {c['protein_name'][:50]} ({c['gene_name']})  bm25={s:.2f}")


# ─────────────────────────────────────────────
# DEMO
# ─────────────────────────────────────────────
def demo(index, bm25, metadata, model_name):
    print(f"\n[3/4] Loading embedding model...")
    model = SentenceTransformer(model_name)
    
    test_queries = [
        ("SEMANTIC",   "Which protein is responsible for oxygen transport in blood?"),
        ("GENE NAME",  "What does the gene HBA1 do?"),
        ("ACCESSION",  "Tell me about A0A0C5B5G6"),
    ]
    
    print(f"\n[4/4] Running query-aware hybrid retrieval...")
    for label, query in test_queries:
        print(f"\n{'='*72}")
        print(f" [{label}] Query: {query}")
        print(f"{'='*72}")
        
        if RUN_DIAGNOSTIC:
            diagnostic(query, model, index, bm25, metadata)
        
        t0 = time.time()
        qtype, w_bm25, results = hybrid_search(query, model, index, bm25, metadata, top_k=3)
        elapsed = (time.time() - t0) * 1000
        
        print(f"\n  Detected query type: '{qtype}'  →  BM25 weight = {w_bm25}")
        print(f"  Latency: {elapsed:.1f} ms")
        
        for rank, r in enumerate(results, 1):
            print(f"\n  Rank {rank} | RRF: {r['rrf_score']:.5f}   "
                  f"(FAISS rank: {r['faiss_rank']}, BM25 rank: {r['bm25_rank']})")
            print(f"  {r['protein_name']} ({r['gene_name']}) — {r['accession']}")
            print(f"  {r['preview']}...")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "="*72)
    print("  Hybrid Retrieval v2 — Query-Aware Fusion")
    print("="*72)
    
    index, metadata = load_artifacts()
    bm25            = build_bm25_index(metadata)
    
    demo(index, bm25, metadata, EMBEDDING_MODEL)
    
    print(f"\n{'='*72}")
    print(" EXPECTED OUTCOME:")
    print("   • Semantic query  → 'natural', myoglobin/hemoglobin at top")
    print("   • HBA1 query      → 'gene', HBA1 at rank 1")
    print("   • Accession query → 'accession', MOTS-c at rank 1")
    print(f"{'='*72}\n")
