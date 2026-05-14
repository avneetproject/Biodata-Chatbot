# Biological Knowledge Discovery Chatbot
### BDFP — Biological Data Foundation Project

A Retrieval-Augmented Generation (RAG) system for exploring human protein biology.  
Ask any question about a protein, gene, or UniProt accession ID — the pipeline retrieves the most relevant records from **20,434 UniProt human proteins** and generates a grounded, evidence-based answer using **Anthropic Claude**.

---

## What It Does

| | |
|---|---|
| **Input** | Natural language question, gene symbol (e.g. `HBA1`), or UniProt accession ID (e.g. `P69905`) |
| **Retrieval** | Hybrid FAISS semantic search + BM25 keyword search, fused with query-aware Reciprocal Rank Fusion |
| **Generation** | Anthropic Claude (`claude-haiku-4-5`) with schema-enforced structured JSON output |
| **Interface** | Streamlit web app — runs locally or on an EC2 instance |

---

## Architecture

```
User Query
    │
    ▼
┌─────────────────────────────────────────────────────────┐
│                  Query Classification                    │
│   "HBA1" → gene  │  "P69905" → accession  │  else → NL │
└─────────────────────────────────────────────────────────┘
    │
    ├──────────────────────┬──────────────────────┐
    ▼                      ▼                      │
FAISS Search           BM25 Search               │
(semantic /            (keyword /                │
 vector)               exact match)              │
    │                      │                      │
    └──────────┬───────────┘                      │
               ▼                                  │
   Weighted RRF Fusion                            │
   (w_bm25 = 1.0 / 2.0 / 3.0                     │
    depending on query type)                      │
               │                                  │
               ▼                                  │
      Top-5 Protein Chunks ◄────────────────────-─┘
               │
               ▼
   Prompt Builder
   (system prompt + retrieved records)
               │
               ▼
   Anthropic Claude API
   (structured JSON output)
               │
               ▼
┌──────────────────────────────┐
│  Structured Answer           │
│  ├─ answer (2–5 sentences)   │
│  ├─ primary_protein          │
│  ├─ supporting_proteins      │
│  └─ confidence (high/med/low)│
└──────────────────────────────┘
               │
               ▼
      Streamlit Web UI
```

---

## File Structure

```
BDFP/
├── app.py                          # Streamlit web interface
├── rag_answer_claude.py            # Stage 5 — RAG answer generation via Claude
├── hybrid_retrieval_v2.py          # Stage 4 — Query-aware hybrid retrieval
├── build_faiss_index.py            # Stage 3 — Build FAISS vector index
├── chunking_embeddings_pipeline.py # Stage 2 — Chunk proteins & generate embeddings
├── check_s3.py                     # Utility — verify S3 connectivity
├── download_s3.py                  # Utility — download dataset & index from S3
├── requirements.txt
├── .env.example                    # Template for environment variables
└── .gitignore

# The following files are NOT in git (stored in S3):
#   rag_documents.csv               (44.8 MB)  — source UniProt data
#   bio_chunks_with_embeddings.json (399.1 MB) — chunked proteins + embeddings
#   bio_index.faiss                 (48.8 MB)  — FAISS vector index
#   bio_index_meta.json             (19.2 MB)  — chunk metadata
```

---

## How to Run on Your Machine

### Prerequisites

- Python 3.11 or 3.12 (3.14 is **not** supported by PyTorch yet)
- AWS account with access to the S3 bucket containing the dataset
- Anthropic API key — get one at [console.anthropic.com](https://console.anthropic.com/)
- On Windows: [Microsoft Visual C++ Redistributable 2022](https://aka.ms/vs/17/release/vc_redist.x64.exe) (required by PyTorch)

---

### Step 1 — Clone the repo

```bash
git clone https://github.com/<your-username>/BDFP.git
cd BDFP
```

### Step 2 — Install dependencies

```bash
pip install -r requirements.txt
```

### Step 3 — Set up environment variables

```bash
cp .env.example .env
# Open .env and fill in your ANTHROPIC_API_KEY and AWS credentials
```

### Step 4 — Download the dataset and index files from S3

```bash
python download_s3.py
```

This downloads four files from the project S3 bucket (~512 MB total):

| File | Size | Description |
|------|------|-------------|
| `rag_documents.csv` | 44.8 MB | Source UniProt protein records |
| `bio_chunks_with_embeddings.json` | 399.1 MB | Pre-computed chunks + embeddings |
| `bio_index.faiss` | 48.8 MB | FAISS vector index |
| `bio_index_meta.json` | 19.2 MB | Chunk metadata |

> **Note:** If you want to rebuild the index from scratch instead of downloading:
> ```bash
> python chunking_embeddings_pipeline.py   # ~5–10 min
> python build_faiss_index.py              # ~1 min
> ```

### Step 5 — Run the app

```bash
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

---

### Running on AWS EC2

```bash
# Install deps on the instance, then:
streamlit run app.py --server.port 8501 --server.address 0.0.0.0
```

Open `http://<EC2_PUBLIC_IP>:8501` — make sure port **8501** is open in your EC2 security group (inbound TCP rule).

To keep it running after you close SSH:

```bash
nohup streamlit run app.py --server.port 8501 --server.address 0.0.0.0 &
```

---

## Pipeline Stages

| Stage | Script | Input | Output |
|-------|--------|-------|--------|
| 2 | `chunking_embeddings_pipeline.py` | `rag_documents.csv` | `bio_chunks_with_embeddings.json` |
| 3 | `build_faiss_index.py` | `bio_chunks_with_embeddings.json` | `bio_index.faiss`, `bio_index_meta.json` |
| 4 | `hybrid_retrieval_v2.py` | FAISS index + BM25 | Retrieved chunks |
| 5 | `rag_answer_claude.py` | Retrieved chunks + query | Structured JSON answer |
| UI | `app.py` | All of the above | Streamlit web interface |

---

## Key Design Decisions

**Why hybrid retrieval?**  
FAISS alone fails on gene symbols (`HBA1`) and accession IDs (`P69905`) — BM25 alone misses semantic relevance. The hybrid system detects the query type and weights retrievers accordingly (BM25 weight 3× for accessions, 2× for gene names, equal for natural language).

**Why Claude Haiku?**  
Fast and cost-efficient for grounded RAG. Native structured outputs (schema-enforced JSON via constrained decoding) guarantee the response matches the expected shape — no JSON parsing errors.

**Why FAISS IndexFlatIP?**  
Exact cosine similarity search. At 33K vectors × 384 dimensions, it fits in ~50 MB and returns results in under 1 ms — no need for approximate indices.

---

## Environment Variables

| Variable | Description |
|----------|-------------|
| `ANTHROPIC_API_KEY` | Claude API key (required for answer generation) |
| `AWS_ACCESS_KEY_ID` | AWS access key (required to download from S3) |
| `AWS_SECRET_ACCESS_KEY` | AWS secret key |
| `AWS_DEFAULT_REGION` | AWS region (e.g. `us-east-1`) |
