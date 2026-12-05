"""
Command-line interface.

    python ask.py "What does AB-PMJAY cover?"   # one question
    python ask.py                               # interactive mode ('exit' to quit)
"""
import sys

from src.rag_pipeline import RAGPipeline, load_or_build_index
from src.retriever import Retriever


def show(pipeline, question):
    result = pipeline.ask(question)
    print("\nAnswer:\n" + result["answer"])
    print("\nSections used:")
    for s in result["sources"]:
        print(f"  [Chunk {s['chunk_id']}] score={s['score']:.2f} | {s['title'][:90]}")
    print()


def main():
    pipeline = RAGPipeline(Retriever(load_or_build_index()))
    if len(sys.argv) > 1:
        show(pipeline, " ".join(sys.argv[1:]))
        return
    print("Ask about India's Health Transformation (type 'exit' to quit)")
    while (q := input("\nQuestion: ").strip()).lower() not in ("", "exit", "quit"):
        show(pipeline, q)


if __name__ == "__main__":
    main()
