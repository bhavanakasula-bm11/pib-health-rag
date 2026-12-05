"""Run: pytest -q"""
import numpy as np

from src.vector_store import VectorStore


def test_search_returns_most_similar_first(tmp_path):
    vecs = np.eye(3, dtype="float32")             # three orthogonal unit vectors
    chunks = [{"chunk_id": i + 1, "title": f"t{i}", "text": f"x{i}"} for i in range(3)]
    store = VectorStore(3)
    store.add_chunks(chunks, vecs)

    hits = store.search(np.array([0.1, 0.9, 0.0], dtype="float32"), top_k=2)
    assert hits[0]["chunk_id"] == 2
    assert hits[0]["score"] > hits[1]["score"]

    store.save(tmp_path)                          # save + load round trip
    again = VectorStore.load(tmp_path)
    assert again.search(np.array([1, 0, 0], dtype="float32"), 1)[0]["chunk_id"] == 1
