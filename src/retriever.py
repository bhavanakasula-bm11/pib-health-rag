"""Top-k semantic retrieval with a minimum-score filter."""
from src.embeddings import create_query_embedding
from src.vector_store import VectorStore


class Retriever:
    def __init__(self, vector_store: VectorStore, top_k: int = 4, score_threshold: float = 0.20):
        self.vector_store = vector_store
        self.top_k = top_k
        # Below this cosine score a chunk is treated as unrelated, so off-topic
        # questions get "not found" without calling the LLM.
        self.score_threshold = score_threshold

    def retrieve(self, query: str, top_k: int | None = None) -> list[dict]:
        hits = self.vector_store.search(create_query_embedding(query), top_k or self.top_k)
        return [h for h in hits if h["score"] >= self.score_threshold]
