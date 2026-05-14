import os, sys, boto3
from dotenv import load_dotenv

BASE = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE, ".env"))

BUCKET = "bdfp-rag-2026"
FILES  = [
    "rag_documents.csv",
    "bio_chunks_with_embeddings.json",
    "bio_index.faiss",
    "bio_index_meta.json",
]

s3 = boto3.client("s3")

for fname in FILES:
    dest = os.path.join(BASE, fname)
    if os.path.exists(dest):
        print(f"SKIP  {fname}  (already exists)")
        continue
    print(f"\nDownloading  {fname} ...", flush=True)
    try:
        meta   = s3.head_object(Bucket=BUCKET, Key=fname)
        total  = meta["ContentLength"]
        done   = [0]
        def _cb(n, _total=total):
            done[0] += n
            pct = done[0] / _total * 100
            mb_done = done[0] / 1_048_576
            mb_total = _total / 1_048_576
            print(f"  {pct:5.1f}%  {mb_done:7.1f} / {mb_total:.1f} MB\r", end="", flush=True)
        s3.download_file(BUCKET, fname, dest, Callback=_cb)
        print(f"\n  Saved -> {dest}")
    except Exception as e:
        print(f"\n  ERROR: {e}")
        sys.exit(1)

print("\nAll files downloaded.")
