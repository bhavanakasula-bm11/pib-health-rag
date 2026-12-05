"""FAISS vector store. IndexFlatIP on normalised vectors = cosine similarity search."""
import json
from pathlib import Path

import faiss
import numpy as np


class VectorStore:
    def __init__(self, dimension: int):
        self.index = faiss.IndexFlatIP(dimension)
        self.chunks: list[dict] = []   # metadata, same order as the vectors in the index

    def add_chunks(self, chunks: list[dict], embeddings) -> None:
        self.index.add(np.asarray(embeddings, dtype="float32"))
        self.chunks.extend(chunks)

    def search(self, query_embedding, top_k: int = 4) -> list[dict]:
        if self.index.ntotal == 0:
            return []
        top_k = min(top_k, self.index.ntotal)
        scores, ids = self.index.search(np.asarray([query_embedding], dtype="float32"), top_k)
        return [{**self.chunks[i], "score": float(s)} for s, i in zip(scores[0], ids[0]) if i != -1]

    # ---- save / load so we don't re-embed every time
    def save(self, folder: str) -> None:
        folder = Path(folder)
        folder.mkdir(exist_ok=True)
        faiss.write_index(self.index, str(folder / "faiss.index"))
        (folder / "chunks.json").write_text(json.dumps(self.chunks, indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, folder: str) -> "VectorStore":
        folder = Path(folder)
        index = faiss.read_index(str(folder / "faiss.index"))
        store = cls(index.d)
        store.index = index
        store.chunks = json.loads((folder / "chunks.json").read_text(encoding="utf-8"))
        return store
