"""Grounded prompt: answer only from the retrieved chunks, cite them, say 'not found' otherwise."""

NOT_FOUND = "Information not found in the PIB document."

SYSTEM_PROMPT = (
    "You are a question-answering assistant for one document: the PIB backgrounder "
    "\"India's Health Transformation\" (June 6, 2026). Follow the rules in the user message strictly."
)


def build_prompt(query: str, retrieved_chunks: list[dict]) -> str:
    context = "\n\n".join(
        f"[Chunk {c['chunk_id']}] {c['title']}\n{c['text']}" for c in retrieved_chunks
    )
    return f"""Answer the question using ONLY the document context below.

RULES:
1. Do not use outside knowledge, and do not guess.
2. If the context does not contain the answer, reply exactly: "{NOT_FOUND}"
3. Keep the answer short and clear: 2-5 sentences, or a few bullet points for lists.
4. Copy numbers exactly as written (e.g. "Rs. 5 lakh", "44.14 crore").
5. Cite the chunk after each fact, like [Chunk 2]. Only cite chunks that support the fact.

DOCUMENT CONTEXT:
{context}

QUESTION:
{query}
"""
