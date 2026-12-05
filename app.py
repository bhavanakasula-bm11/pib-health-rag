"""Minimal Streamlit UI.  Run:  streamlit run app.py"""
import os

import streamlit as st

# On Streamlit Cloud the key lives in Secrets; copy it into the environment for src/llm.py
try:
    os.environ.setdefault("GROQ_API_KEY", st.secrets["GROQ_API_KEY"])
except Exception:
    pass  # running locally: the key comes from .env instead

from src.rag_pipeline import RAGPipeline, load_or_build_index  # noqa: E402
from src.retriever import Retriever  # noqa: E402

st.set_page_config(page_title="India's Health Transformation – Q&A", page_icon="🩺")
st.title("🩺 India's Health Transformation – Q&A")
st.caption("Answers come only from the PIB backgrounder (June 6, 2026), using semantic search + RAG.")


@st.cache_resource(show_spinner="Loading the document index...")
def load_pipeline():
    store = load_or_build_index()
    return RAGPipeline(Retriever(store)), len(store.chunks)


pipeline, n_chunks = load_pipeline()
st.write(f"Indexed **{n_chunks} sections** of the document.")

with st.expander("Example questions"):
    st.markdown(
        "- How much insurance cover does AB-PMJAY give per family?\n"
        "- How many Ayushman Arogya Mandirs are functional?\n"
        "- What is the ABHA health ID?\n"
        "- What is the financial outlay of PM-ABHIM?\n"
        "- How has India reduced TB?"
    )

question = st.text_input("Your question", placeholder="What does AB-PMJAY cover?")
top_k = st.slider("Sections to retrieve (top-k)", 1, 8, 4)

if st.button("Ask", type="primary"):
    if not question.strip():
        st.warning("Please type a question.")
        st.stop()

    st.subheader("Answer")
    try:
        tokens, sources = pipeline.ask_stream(question, top_k)
        st.write_stream(tokens)
    except Exception as e:
        st.error(f"Could not generate an answer: {e}")
        st.stop()

    st.subheader("Sections used")
    if not sources:
        st.write("No section of the document was relevant enough.")
    for s in sources:
        with st.expander(f"[Chunk {s['chunk_id']}] {s['title']}  —  similarity {s['score']:.2f}"):
            st.write(s["text"])
