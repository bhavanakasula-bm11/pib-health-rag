"""Embeddings with sentence-transformers (runs locally, no API cost)."""
from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"   # 384-dim vectors
_model = None


def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def create_embeddings(chunks: list[dict]):
    """One normalised vector per chunk. The title is added so the vector also knows the topic."""
    texts = [f"{c['title']}\n{c['text']}" for c in chunks]
    return get_model().encode(texts, convert_to_numpy=True, normalize_embeddings=True)


def create_query_embedding(query: str):
    return get_model().encode(query, convert_to_numpy=True, normalize_embeddings=True)
