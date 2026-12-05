# Implementation Note: RAG Q&A Assistant on India's Health Transformation

**Author:** Dheeraj Kurapati  |  **Repo:** `<GitHub link>`  |  **Live app:** `<Streamlit link>`

## 1. Overview

The system answers questions about the PIB backgrounder "India's Health Transformation" (June 6, 2026) using only that document. The pipeline is: PDF → clean text → section-aware chunks → MiniLM embeddings → FAISS index → top-k retrieval → grounded prompt → Groq LLM → answer with `[Chunk N]` citations and the sections used.

## 2. Key choices

**Chunking.** Generic fixed-size splitting (e.g. 4,000 characters with overlap) often cuts a scheme's description in half and mixes topics, such as the end of AB-PMJAY with the start of Ayushman Arogya Mandirs. This backgrounder has clear headings, so I split at its 38 section headings, merged sections under 200 words into the next one, and split any section over 500 words at line breaks. That gives 20 chunks of 213–397 words, each about one programme. Every chunk carries its heading path as a title (e.g. *Ayushman Bharat > Pillar 3: PM-ABHIM*). The title is embedded with the text and shown in the UI. The References section is dropped because it holds only links.

**Embedding model: `all-MiniLM-L6-v2`.** It is free, runs locally on CPU in seconds, and is a well-known baseline for semantic search. With only 20 chunks from one English document, a bigger or paid model (OpenAI, bge-large) would add cost and latency for little gain. I embed *title + text* so that short questions like "What is ABDM?" match the right section.

**Storage / index: FAISS `IndexFlatIP`.** Vectors are L2-normalised, so the inner product equals cosine similarity. A flat (exact) index is right at this size, since approximate indexes only pay off at many thousands of vectors. The index is saved to `data/faiss.index` and the chunk metadata to `data/chunks.json`, so nothing is re-embedded on each run. A plain NumPy matrix would also have worked; I chose FAISS because it is the standard tool and would scale if more documents were allowed.

**Retrieval.** Top-k = 4 by default (adjustable in the UI). Chunks with cosine score below 0.20 are dropped. If nothing is left, the app replies "Information not found in the PIB document." without calling the LLM, which saves a call and blocks off-topic questions early.

**LLM and prompt.** Groq API with `openai/gpt-oss-120b`, temperature 0. Groq is free for this scale and very fast, and the answer streams token by token. The prompt has a short system message, which restricts the model to this single document, and a user message with five rules:
1. use only the context, no outside knowledge, no guessing;
2. if the answer isn't there, reply with one exact "not found" sentence;
3. keep it to 2–5 sentences or a short list;
4. copy numbers exactly ("Rs. 5 lakh", "44.14 crore"), since this document is full of figures;
5. cite `[Chunk N]` after each fact.

Each retrieved chunk is passed with its id and title, so citations can be checked against the "Sections used" panel.

**Interface.** A Streamlit app (question box, top-k slider, streamed answer, expandable sections with similarity scores) and a CLI (`ask.py`). Tests (`pytest`) cover the chunker and the vector store.

## 3. What I had to learn or research

- How embeddings capture meaning, and why normalised vectors turn the dot product into cosine similarity (the reason for `IndexFlatIP`).
- FAISS basics: the different index types, and saving and loading an index together with its metadata.
- Chunking trade-offs: chunk size versus retrieval precision, and fixed-size versus structure-aware splitting.
- PDF text extraction: the PIB PDF has two-column text boxes, and different libraries produce broken words ("c onsultations") or mixed columns. pdfplumber gave the cleanest text.
- Prompting for grounding: an exact refusal sentence, citation rules, and temperature 0 to reduce hallucination.
- The Groq API (including streaming) and deploying a Streamlit app with secrets.

## 4. Limitations

- The heading list is hand-written for this document. A new document would need automatic heading detection, for example from font size.
- Infographics and images in the PDF are not read, so any figure that appears only inside an image is missed.
- Search is purely semantic. Exact acronyms or numbers (e.g. "1,816 centres") can rank below loosely related text.
- The 0.20 threshold and k = 4 were set by hand, not tuned on a labelled question set.
- Answers are not automatically checked for faithfulness. The LLM could still paraphrase a figure wrongly.

## 5. What I would improve with 2 more days

1. **Evaluation set:** write about 30 question / expected-answer / expected-chunk triples. Measure retrieval hit-rate@k, and score answer faithfulness (e.g. with Ragas). Use the results to tune k, the threshold and the chunk size.
2. **Hybrid search:** combine BM25 keyword scores with vector scores so exact scheme names and numbers are always found.
3. **Re-ranking:** add a small cross-encoder to re-rank the top 10 down to the best 3–4.
4. **Smaller, sentence-level citations:** highlight the exact supporting sentence in the UI.
5. **Automatic structure detection:** use PDF font sizes to find headings, so the chunker works on any PIB backgrounder.
