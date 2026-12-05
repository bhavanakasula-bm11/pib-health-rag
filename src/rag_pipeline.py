"""
Wires everything together.

build_index():  PDF -> lines -> chunks -> embeddings -> FAISS index (saved in data/)
RAGPipeline:    question -> retrieve top-k chunks -> grounded prompt -> LLM -> answer + sources
"""
from pathlib import Path

from src.chunker import create_chunks
from src.embeddings import create_embeddings
from src.llm import generate_answer, stream_answer
from src.pdf_processor import extract_lines_from_pdf
from src.prompt import NOT_FOUND, build_prompt
from src.retriever import Retriever
from src.vector_store import VectorStore

DATA_DIR = "data"
PDF_PATH = "data/pib_health_transformation.pdf"


def build_index(pdf_path: str = PDF_PATH, data_dir: str = DATA_DIR) -> VectorStore:
    lines = extract_lines_from_pdf(pdf_path)
    chunks = create_chunks(lines)
    embeddings = create_embeddings(chunks)
    store = VectorStore(embeddings.shape[1])
    store.add_chunks(chunks, embeddings)
    store.save(data_dir)
    return store


def load_or_build_index(data_dir: str = DATA_DIR) -> VectorStore:
    if (Path(data_dir) / "faiss.index").exists():
        return VectorStore.load(data_dir)
    return build_index(data_dir=data_dir)


class RAGPipeline:
    def __init__(self, retriever: Retriever):
        self.retriever = retriever

    def ask(self, query: str, top_k: int | None = None) -> dict:
        chunks = self.retriever.retrieve(query, top_k)
        if not chunks:
            return {"answer": NOT_FOUND, "sources": []}
        return {"answer": generate_answer(build_prompt(query, chunks)), "sources": chunks}

    def ask_stream(self, query: str, top_k: int | None = None):
        """Returns (token generator, sources). Used by the Streamlit app."""
        chunks = self.retriever.retrieve(query, top_k)
        if not chunks:
            return iter([NOT_FOUND]), []
        return stream_answer(build_prompt(query, chunks)), chunks
