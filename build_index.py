"""
Build (or rebuild) the search index from the PIB PDF.

    python build_index.py

Creates data/chunks.json and data/faiss.index. The app also does this
automatically on first run if the index is missing.
"""
from src.rag_pipeline import build_index

store = build_index()
print(f"Indexed {len(store.chunks)} chunks ({store.index.d}-dim vectors) -> data/faiss.index")
for c in store.chunks:
    print(f"  [Chunk {c['chunk_id']:>2}] {c['words']:>3} words | {c['title'][:90]}")
