"""
=============================================================
  RAG Pipeline: Chunking + Embeddings
  Project: Biological Knowledge Discovery Using RAG & AWS
  Dataset: UniProt Human Proteins (20,434 entries)
=============================================================

WHAT THIS SCRIPT DOES:
  1. Loads rag_documents.csv (already has rag_text column)
  2. Applies chunking strategies to the rag_text
  3. Generates embeddings using sentence-transformers (free, local)
  4. Saves chunks + embeddings ready for vector store ingestion
  5. Shows a similarity search demo

SETUP:
  pip install pandas sentence-transformers numpy scikit-learn tqdm

TEAM HANDOFF:
  Output file: bio_chunks_with_embeddings.json
  → Feed into OpenSearch / FAISS / Pinecone in next step
=============================================================
"""

import json
import re
import numpy as np
import pandas as pd
from tqdm import tqdm

# ─────────────────────────────────────────────
# CONFIG  (tweak these for your experiments)
# ─────────────────────────────────────────────
CHUNK_STRATEGY  = "sentence"   # options: "whole_doc" | "sentence" | "fixed_overlap"
CHUNK_SIZE      = 300          # tokens/chars per chunk (for fixed_overlap)
CHUNK_OVERLAP   = 50           # overlap between chunks  (for fixed_overlap)
EMBEDDING_MODEL = "all-MiniLM-L6-v2"   # fast, 384-dim, bio-specific model
MAX_ROWS        = None          # set to None for full 20k dataset
INPUT_FILE      = "rag_documents.csv"
OUTPUT_FILE     = "bio_chunks_with_embeddings.json"


# ─────────────────────────────────────────────
# STEP 1: LOAD DATA
# ─────────────────────────────────────────────
def load_data(path: str, max_rows=None) -> pd.DataFrame:
    print(f"\n[1/4] Loading data from {path}...")
    df = pd.read_csv(path, nrows=max_rows)
    df = df.dropna(subset=["rag_text"])
    print(f"      Loaded {len(df):,} proteins")
    print(f"      Columns: {list(df.columns)}")
    print(f"      Avg rag_text length: {df['rag_text'].str.len().mean():.0f} chars")
    return df


# ─────────────────────────────────────────────
# STEP 2: CHUNKING STRATEGIES
# ─────────────────────────────────────────────

def chunk_whole_doc(row: dict) -> list[dict]:
    """
    Strategy A: 1 chunk per protein (entire rag_text as-is).
    Good when:  proteins have short function descriptions.
    Bad when:   long descriptions get truncated by embedding models.
    Max safe:   ~512 tokens ≈ ~380 words for most models.
    """
    return [{
        "chunk_id":    f"{row['accession']}_0",
        "accession":   row["accession"],
        "protein_name": row["protein_name"],
        "gene_name":   row["gene_name"],
        "chunk_index": 0,
        "strategy":    "whole_doc",
        "text":        row["rag_text"].strip(),
    }]


def chunk_by_sentence(row: dict, max_sentences: int = 3) -> list[dict]:
    """
    Strategy B: Split function text into sentence groups.
    Each chunk = header (protein metadata) + N sentences of function.
    Good for: long function descriptions with many biological claims.
    """
    # Build header (always included for context)
    header = (
        f"Protein Name: {row['protein_name']}\n"
        f"Gene Name: {row['gene_name']}\n"
        f"Accession: {row['accession']}\n"
        f"Organism: {row['organism']}\n"
    )

    function_text = str(row.get("function", "")).strip()
    if not function_text:
        function_text = row["rag_text"]

    # Split on sentence boundaries
    sentences = re.split(r'(?<=[.!?])\s+', function_text)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 10]

    chunks = []
    for i in range(0, max(1, len(sentences)), max_sentences):
        batch = sentences[i: i + max_sentences]
        chunk_text = header + "Function: " + " ".join(batch)
        chunks.append({
            "chunk_id":     f"{row['accession']}_{i // max_sentences}",
            "accession":    row["accession"],
            "protein_name": row["protein_name"],
            "gene_name":    row["gene_name"],
            "chunk_index":  i // max_sentences,
            "strategy":     "sentence",
            "text":         chunk_text,
        })

    return chunks if chunks else chunk_whole_doc(row)


def chunk_fixed_overlap(row: dict, size: int = 300, overlap: int = 50) -> list[dict]:
    """
    Strategy C: Fixed-size character windows with overlap.
    Classic sliding window — simple and predictable.
    Good for: very long texts (sequences + functions combined).
    Overlap ensures context isn't lost at chunk boundaries.
    """
    text = row["rag_text"].strip()
    chunks = []
    start = 0
    idx = 0

    while start < len(text):
        end = start + size
        chunk_text = text[start:end]
        chunks.append({
            "chunk_id":     f"{row['accession']}_{idx}",
            "accession":    row["accession"],
            "protein_name": row["protein_name"],
            "gene_name":    row["gene_name"],
            "chunk_index":  idx,
            "strategy":     "fixed_overlap",
            "text":         chunk_text,
        })
        start += size - overlap
        idx += 1

    return chunks


STRATEGIES = {
    "whole_doc":     chunk_whole_doc,
    "sentence":      chunk_by_sentence,
    "fixed_overlap": chunk_fixed_overlap,
}


def apply_chunking(df: pd.DataFrame, strategy: str) -> list[dict]:
    print(f"\n[2/4] Chunking with strategy='{strategy}'...")
    chunk_fn = STRATEGIES[strategy]
    all_chunks = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Chunking"):
        all_chunks.extend(chunk_fn(row.to_dict()))
    total = len(all_chunks)
    avg = total / len(df)
    print(f"      Created {total:,} chunks ({avg:.1f} avg per protein)")
    return all_chunks


# ─────────────────────────────────────────────
# STEP 3: GENERATE EMBEDDINGS
# ─────────────────────────────────────────────

def generate_embeddings(chunks: list[dict], model_name: str) -> list[dict]:
    """
    Converts each chunk's text into a dense vector (embedding).
    
    WHY EMBEDDINGS?
    - Transform text → numbers that capture semantic meaning
    - "oxygen transport" and "carries O2 in blood" will be CLOSE in vector space
    - Enable similarity search: given a query, find the most relevant chunks
    
    MODEL CHOICES:
    - all-MiniLM-L6-v2  → 384 dims, fast, great for English bio text  ← we use this
    - all-mpnet-base-v2 → 768 dims, slower, slightly more accurate
    - BioBERT variants  → fine-tuned on biomedical text (best for this project!)
    - OpenAI text-embedding-3-small → cloud-based, costs $, higher quality
    """
    print(f"\n[3/4] Generating embeddings with '{model_name}'...")
    print(f"      Loading model (first run downloads ~90MB)...")

    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        print("      ⚠ sentence-transformers not installed.")
        print("      Run: pip install sentence-transformers")
        print("      Skipping embeddings — saving chunks only.")
        return chunks

    model = SentenceTransformer(model_name)
    texts = [c["text"] for c in chunks]

    print(f"      Encoding {len(texts):,} chunks...")
    embeddings = model.encode(
        texts,
        batch_size=64,
        show_progress_bar=True,
        convert_to_numpy=True,
    )

    for chunk, emb in zip(chunks, embeddings):
        chunk["embedding"] = emb.tolist()   # list[float], dims = 384

    print(f"      Embedding shape: {embeddings.shape}")
    print(f"      Each vector: {embeddings.shape[1]} dimensions")
    return chunks


# ─────────────────────────────────────────────
# STEP 4: DEMO — SIMILARITY SEARCH
# ─────────────────────────────────────────────

def cosine_similarity(a, b):
    a, b = np.array(a), np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def demo_search(chunks: list[dict], model_name: str, query: str, top_k: int = 5):
    """
    Show RAG retrieval working end-to-end.
    This is what OpenSearch / FAISS will do at scale.
    """
    if "embedding" not in chunks[0]:
        print("\n[Demo] No embeddings available — skipping search demo.")
        return

    print(f"\n{'='*60}")
    print(f" DEMO: Similarity Search")
    print(f" Query: \"{query}\"")
    print(f"{'='*60}")

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name)
    query_emb = model.encode([query])[0]

    scored = [
        (cosine_similarity(query_emb, c["embedding"]), c)
        for c in chunks
    ]
    scored.sort(key=lambda x: x[0], reverse=True)

    for rank, (score, chunk) in enumerate(scored[:top_k], 1):
        print(f"\n  Rank {rank} | Score: {score:.4f}")
        print(f"  Protein: {chunk['protein_name']} ({chunk['gene_name']})")
        print(f"  Chunk:   {chunk['text'][:200]}...")


# ─────────────────────────────────────────────
# STEP 5: SAVE OUTPUT
# ─────────────────────────────────────────────

def save_output(chunks: list[dict], path: str):
    print(f"\n[4/4] Saving {len(chunks):,} chunks to {path}...")
    
    # Remove embeddings from preview (too large for JSON pretty-print)
    preview = []
    for c in chunks[:3]:
        c_copy = c.copy()
        if "embedding" in c_copy:
            c_copy["embedding"] = f"[{len(c_copy['embedding'])} floats]"
        preview.append(c_copy)

    output = {
        "metadata": {
            "total_chunks": len(chunks),
            "strategy": chunks[0].get("strategy"),
            "embedding_model": EMBEDDING_MODEL,
            "embedding_dims": len(chunks[0]["embedding"]) if "embedding" in chunks[0] else 0,
            "has_embeddings": "embedding" in chunks[0],
        },
        "preview_3_chunks": preview,
        "chunks": chunks,
    }

    with open(path, "w") as f:
        json.dump(output, f, indent=2)

    print(f"      ✓ Saved to {path}")
    print(f"\n  METADATA SUMMARY:")
    for k, v in output["metadata"].items():
        print(f"    {k}: {v}")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("\n" + "="*60)
    print("  RAG Pipeline: Chunking + Embeddings")
    print("  Biological Knowledge Discovery Project")
    print("="*60)

    # Load
    df = load_data(INPUT_FILE, max_rows=MAX_ROWS)

    # Chunk
    chunks = apply_chunking(df, CHUNK_STRATEGY)

    # Embed
    chunks = generate_embeddings(chunks, EMBEDDING_MODEL)

    # Demo search
    demo_search(
        chunks,
        EMBEDDING_MODEL,
        query="Which protein is responsible for oxygen transport in blood?",
    )

    # Save
    save_output(chunks, OUTPUT_FILE)

# ── Generate strategy_comparison.json ──
import statistics

strategies_to_compare = ["whole_doc", "sentence", "fixed_overlap"]
comparison = {}

for strategy_name in strategies_to_compare:
    all_chunks = []
    for _, row in df.iterrows():
        if strategy_name == "whole_doc":
            all_chunks.extend(chunk_whole_doc(row.to_dict()))
        elif strategy_name == "sentence":
            all_chunks.extend(chunk_by_sentence(row.to_dict()))
        elif strategy_name == "fixed_overlap":
            all_chunks.extend(chunk_fixed_overlap(row.to_dict()))
    
    lengths = [len(c["text"]) for c in all_chunks]
    comparison[strategy_name] = {
        "total_chunks": len(all_chunks),
        "avg_length_chars": round(statistics.mean(lengths)),
        "min_length": min(lengths),
        "max_length": max(lengths),
        "fits_512_token_limit": round(statistics.mean(lengths)) < 384,
        "source_proteins": len(df),
    }

with open("strategy_comparison.json", "w") as f:
    json.dump(comparison, f, indent=2)

print("✓ strategy_comparison.json saved!")