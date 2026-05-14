"""
=============================================================
  RAG Pipeline: FAISS Index Builder
  Project: Biological Knowledge Discovery Using RAG & AWS
  Stage:   3 of 5  (after chunking + embeddings)
=============================================================

WHAT THIS SCRIPT DOES:
  1. Loads bio_chunks_with_embeddings.json (output of chunking_embeddings_pipeline.py)
  2. Builds a FAISS IndexFlatIP (exact cosine similarity via normalized vectors)
  3. Saves the index + a parallel metadata file for chunk lookups
  4. Demos retrieval on three query types: function, gene name, accession ID
     → shows WHY we need BM25 next (semantic alone fails on the last two)

DEPLOYMENT NOTE (AWS path):
  After running locally:
    aws s3 cp bio_index.faiss     s3://your-bucket/rag/
    aws s3 cp bio_index_meta.json s3://your-bucket/rag/
  Then on EC2: download both files, load with faiss.read_index(), serve queries.

SETUP:
  pip install faiss-cpu numpy sentence-transformers
=============================================================
"""

import json
import time
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
INPUT_FILE       = "bio_chunks_with_embeddings.json"
INDEX_FILE       = "bio_index.faiss"
META_FILE        = "bio_index_meta.json"
EMBEDDING_MODEL  = "all-MiniLM-L6-v2"   # must match the chunker's model
EMBEDDING_DIMS   = 384                   # MiniLM-L6-v2 output size

# ─────────────────────────────────────────────
# STEP 1: LOAD EMBEDDED CHUNKS
# ─────────────────────────────────────────────
def load_chunks(path: str) -> list[dict]:
    print(f"\n[1/4] Loading embedded chunks from {path}...")
    with open(path, "r") as f:
        data = json.load(f)
    chunks = data["chunks"]
    if "embedding" not in chunks[0]:
        raise ValueError("Chunks have no 'embedding' field. Run chunking_embeddings_pipeline.py first.")
    print(f"      Loaded {len(chunks):,} chunks")
    print(f"      Strategy: {data['metadata'].get('strategy')}")
    print(f"      Dims:     {data['metadata'].get('embedding_dims')}")
    return chunks


# ─────────────────────────────────────────────
# STEP 2: BUILD FAISS INDEX
# ─────────────────────────────────────────────
def build_index(chunks: list[dict]) -> faiss.IndexFlatIP:
    """
    IndexFlatIP = exact inner-product search.
    With L2-normalized vectors, inner product == cosine similarity.
    
    For 33K vectors at 384 dims:
      - Memory: ~50 MB
      - Query latency: <1 ms
      - Recall: 100% (exact, not approximate)
    """
    print(f"\n[2/4] Building FAISS IndexFlatIP...")
    
    # Stack embeddings into a single (N, 384) float32 matrix
    vectors = np.array([c["embedding"] for c in chunks], dtype="float32")
    print(f"      Vector matrix shape: {vectors.shape}")
    
    # CRITICAL: Normalize vectors so inner product = cosine similarity
    # FAISS does NOT do this automatically.
    faiss.normalize_L2(vectors)
    
    index = faiss.IndexFlatIP(EMBEDDING_DIMS)
    index.add(vectors)
    
    print(f"      Index built: {index.ntotal:,} vectors indexed")
    print(f"      Memory:      ~{(vectors.nbytes / 1024 / 1024):.1f} MB")
    return index


# ─────────────────────────────────────────────
# STEP 3: SAVE INDEX + METADATA
# ─────────────────────────────────────────────
def save_artifacts(index, chunks: list[dict], index_path: str, meta_path: str):
    """
    FAISS only stores vectors + IDs (row numbers).
    We save chunk metadata separately, indexed by row position.
    At query time:  faiss returns row IDs  →  we look them up in metadata
    """
    print(f"\n[3/4] Saving artifacts...")
    
    # Save the FAISS index (binary format)
    faiss.write_index(index, index_path)
    print(f"      ✓ {index_path}")
    
    # Save metadata WITHOUT embeddings (those live in the FAISS index)
    metadata = []
    for c in chunks:
        metadata.append({
            "chunk_id":     c["chunk_id"],
            "accession":    c["accession"],
            "protein_name": c["protein_name"],
            "gene_name":    c["gene_name"],
            "chunk_index":  c["chunk_index"],
            "text":         c["text"],
        })
    
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"      ✓ {meta_path}  ({len(metadata):,} entries)")


# ─────────────────────────────────────────────
# STEP 4: QUERY DEMO
# ─────────────────────────────────────────────
def search(query: str, model, index, metadata: list[dict], top_k: int = 5):
    """One query against the FAISS index, returning top-k chunks."""
    # Encode and normalize the query exactly as we did the corpus
    query_vec = model.encode([query], convert_to_numpy=True).astype("float32")
    faiss.normalize_L2(query_vec)
    
    scores, indices = index.search(query_vec, top_k)
    
    results = []
    for score, idx in zip(scores[0], indices[0]):
        chunk = metadata[idx]
        results.append({
            "score":        float(score),
            "accession":    chunk["accession"],
            "protein_name": chunk["protein_name"],
            "gene_name":    chunk["gene_name"],
            "preview":      chunk["text"][:200],
        })
    return results


def demo_queries(index, metadata, model_name: str):
    """
    Three query types that reveal WHY hybrid retrieval matters:
      1. Semantic query  → embeddings should win
      2. Gene name query → embeddings often miss; BM25 nails it
      3. Accession query → embeddings basically random; BM25 nails it
    """
    print(f"\n[4/4] Loading model for query demos...")
    model = SentenceTransformer(model_name)
    
    test_queries = [
        ("SEMANTIC",   "Which protein is responsible for oxygen transport in blood?"),
        ("GENE NAME",  "What does the gene HBA1 do?"),
        ("ACCESSION",  "Tell me about A0A0C5B5G6"),
    ]
    
    for label, query in test_queries:
        print(f"\n{'='*70}")
        print(f" [{label}] Query: {query}")
        print(f"{'='*70}")
        
        t0 = time.time()
        results = search(query, model, index, metadata, top_k=3)
        elapsed = (time.time() - t0) * 1000
        
        print(f" Latency: {elapsed:.1f} ms")
        for rank, r in enumerate(results, 1):
            print(f"\n  Rank {rank} | Score: {r['score']:.4f}")
            print(f"  {r['protein_name']} ({r['gene_name']}) — {r['accession']}")
            print(f"  {r['preview'][:150]}...")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "="*70)
    print("  FAISS Index Builder — Biological RAG Pipeline")
    print("="*70)
    
    chunks   = load_chunks(INPUT_FILE)
    index    = build_index(chunks)
    save_artifacts(index, chunks, INDEX_FILE, META_FILE)
    
    # Reload from disk to confirm everything works end-to-end
    print(f"\n[verify] Reloading index from disk to confirm persistence...")
    index = faiss.read_index(INDEX_FILE)
    with open(META_FILE) as f:
        metadata = json.load(f)
    print(f"         ✓ {index.ntotal:,} vectors loaded back from {INDEX_FILE}")
    
    demo_queries(index, metadata, EMBEDDING_MODEL)
    
    print(f"\n{'='*70}")
    print(" NEXT STEPS:")
    print("  1. Compare the three demo queries above.")
    print("     Semantic query → should return hemoglobin / oxygen carriers.")
    print("     Gene/accession queries → likely return random-looking results.")
    print("     This is exactly why we add BM25 next.")
    print("  2. Upload to S3:")
    print(f"       aws s3 cp {INDEX_FILE} s3://your-bucket/rag/")
    print(f"       aws s3 cp {META_FILE}  s3://your-bucket/rag/")
    print(f"{'='*70}\n")
