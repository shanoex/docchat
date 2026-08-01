"""
Quick diagnostic: run Docling ingestion directly on a PDF, bypassing
FastAPI/Streamlit entirely, so we can see exactly what gets extracted.

Usage (from your `doc/` folder, with your venv active):
    python test_ingest.py /path/to/tanny_resume.pdf
"""
import sys
from rag.ingest import load_and_chunk_with_docling

if len(sys.argv) < 2:
    print("Usage: python test_ingest.py /path/to/file.pdf")
    sys.exit(1)

file_path = sys.argv[1]

print(f"Parsing {file_path} with Docling...")
docs = load_and_chunk_with_docling(file_path)

print(f"\n=== Got {len(docs)} chunks ===\n")
for i, d in enumerate(docs):
    print(f"--- Chunk {i} (page {d.metadata.get('page')}) ---")
    print(d.page_content[:300])
    print()