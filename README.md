# RAG Q&A Assistant: India's Health Transformation

Ask questions about the PIB backgrounder **"India's Health Transformation"** (June 6, 2026) and get short answers grounded only in that document, built with semantic search + RAG.

**Live app:** `<add your Streamlit link here after deploying>`

## Architecture

```
PIB PDF
   │  pdfplumber
   ▼
Clean text lines
   │  section-aware chunker (split at the document's headings, 200–500 words)
   ▼
20 chunks  ──►  all-MiniLM-L6-v2 embeddings (384-dim, normalised)
                        │
                        ▼
              FAISS IndexFlatIP  (saved to data/faiss.index + data/chunks.json)
                        │
User question ──► embed ──► cosine top-k ──► drop chunks with score < 0.20
                        │
                        ▼
      Grounded prompt (rules + chunks + question)
                        │
                        ▼
      Groq LLM (openai/gpt-oss-120b, temperature 0), streamed
                        │
                        ▼
      Streamlit UI / CLI: answer + [Chunk N] citations + sections used
```

## Project structure

```
.
├── app.py                  # Streamlit UI (streams the answer, shows the sections used)
├── ask.py                  # Command-line interface
├── build_index.py          # Builds data/chunks.json + data/faiss.index
├── src/
│   ├── pdf_processor.py    # PDF (or web page) -> clean text lines
│   ├── chunker.py          # Section-aware chunking, 200–500 words
│   ├── embeddings.py       # sentence-transformers embeddings
│   ├── vector_store.py     # FAISS index: add, search, save, load
│   ├── retriever.py        # Top-k retrieval + minimum-score filter
│   ├── prompt.py           # Grounded prompt template
│   ├── llm.py              # Groq call (normal + streaming)
│   └── rag_pipeline.py     # Wires everything together
├── tests/                  # pytest: chunker + vector store
├── data/
│   ├── pib_health_transformation.pdf   # the only source document
│   └── chunks.json                     # the 20 chunks (for inspection)
├── IMPLEMENTATION_NOTE.md
└── requirements.txt
```

## 1. How the PIB document was ingested and chunked

**Source.** The only source is the PIB page `https://www.pib.gov.in/PressReleasePage.aspx?PRID=2269699&reg=48&lang=2`. PIB publishes the same backgrounder as a PDF, and I used that PDF (`data/pib_health_transformation.pdf`) because its text extracts more cleanly than the HTML. `src/pdf_processor.py` also has `extract_lines_from_web()`, which downloads and parses the web page directly.

**Text extraction.** `pdfplumber` extracts the text page by page. Whitespace is normalised, empty lines are removed, and the **References** section (only links) is dropped.

**Chunking** (`src/chunker.py`). I used the document's own structure instead of fixed-size character windows, so each chunk is about one topic:

1. **Split at section headings.** The document has 38 headings, such as *Pillar 1 … (AB-PMJAY)*, *Pillar 2 … Ayushman Arogya Mandirs*, *Pillar 3 … PM-ABHIM*, *Pillar 4 … ABDM*, *National Health Mission*, *Tuberculosis* and *eSanjeevani*. They are listed in order, and the text is cut wherever the next one appears. Headings that wrap onto two lines in the PDF are handled too.
2. **Merge small sections.** A section under 200 words is merged with the next one (e.g. *Mission Indradhanush + U-WIN*).
3. **Split big sections.** A section over 500 words is split at line breaks.
4. **Title every chunk.** Each chunk keeps a readable title such as `National Health Mission > Mission Indradhanush, U-WIN`. The UI shows it, and it is embedded together with the text.

**Result:** 20 chunks of 213–397 words. `tests/test_chunker.py` checks that all headings are found, that every chunk is 200–500 words and that references are excluded.

## 2. How and where embeddings are stored

- **Model:** `all-MiniLM-L6-v2` (sentence-transformers). It runs locally on CPU at no cost and produces 384-dimensional vectors.
- **Input text:** `title + "\n" + chunk text`, so the vector also captures the section topic.
- **Index:** FAISS `IndexFlatIP` over L2-normalised vectors. An inner product on normalised vectors equals cosine similarity.
- **On disk:** `data/faiss.index` holds the vectors, and `data/chunks.json` holds the chunk text and titles in the same order as the index. They are built once, by `python build_index.py` or automatically on the app's first run, and loaded after that.

## 3. How semantic search + RAG works end to end

1. The user types a question in the Streamlit app or the CLI.
2. The question is embedded with the same MiniLM model (normalised).
3. FAISS returns the **top-k** chunks by cosine similarity (default 4; there is a slider in the UI).
4. Chunks scoring **below 0.20** are dropped. If none remain, the app answers *"Information not found in the PIB document."* without calling the LLM.
5. `src/prompt.py` builds the prompt from:
   - rules: use only the context, never guess, give the exact "not found" sentence if the answer is missing, keep it short, copy numbers exactly, cite `[Chunk N]`
   - the retrieved chunks, each with its id and title
   - the question
6. The Groq LLM (`openai/gpt-oss-120b`, temperature 0) writes the answer, which streams into the UI.
7. The UI shows the sections used, with their similarity scores and full text, so you can check every answer.

## 4. Setup and run

Requires Python 3.10+.

```bash
git clone https://github.com/<your-username>/pib-health-rag.git
cd pib-health-rag

python -m venv venv
venv\Scripts\activate            # Windows
# source venv/bin/activate       # macOS / Linux

pip install -r requirements.txt
```

Create a `.env` file (copy `.env.example`) containing your free Groq key from https://console.groq.com/keys:

```
GROQ_API_KEY=your_key_here
```

Run:

```bash
python build_index.py            # builds data/faiss.index (downloads MiniLM, ~90 MB, the first time)
streamlit run app.py             # opens http://localhost:8501

python ask.py "What does AB-PMJAY cover?"   # CLI, one question
python ask.py                               # CLI, interactive

pytest -q                        # tests
```

## Deployment (Streamlit Community Cloud)

1. Push this repo to GitHub (public).
2. On https://share.streamlit.io, click **Create app** and point it at `app.py`.
3. Under **Advanced settings → Secrets**, add `GROQ_API_KEY = "your_key"`. Never commit the key.
4. The app builds the FAISS index on first load.

## Example questions

| Question | The answer should contain |
|---|---|
| How much insurance cover does AB-PMJAY give? | Rs. 5 lakh per family per year |
| How many Ayushman Arogya Mandirs are functional? | 1.86+ lakh |
| What is the ABHA? | a unique 14-digit health ID linked to a citizen's health records |
| What is PM-ABHIM's financial outlay? | Rs. 64,180 crores (FY 2021–22 to 2025–26) |
| How many teleconsultations has eSanjeevani recorded? | over 47 crore calls |
| Who won the cricket world cup? | "Information not found in the PIB document." |

## Limitations

- The heading list in `chunker.py` is specific to this document. A new document would need its headings detected automatically.
- Pictures and infographics in the PDF are not read. Only text is indexed.
- Search is purely semantic, so exact acronyms or numbers can occasionally rank below paraphrased text. Hybrid search (BM25 + vectors) would help.
- The 0.20 score threshold was picked by hand, not tuned on a labelled question set.

More detail in `IMPLEMENTATION_NOTE.md`.
