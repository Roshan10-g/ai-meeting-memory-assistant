# AI Meeting Memory Assistant

> Upload a meeting recording. Get a structured summary, speaker-attributed transcript, and a Q&A interface to query anything said — powered by a hybrid RAG pipeline.

---

## What it does

Most meeting recordings go unwatched. This tool turns any audio file into a searchable, queryable knowledge base in under a minute:

- **Transcribes** audio using Groq Whisper large-v3
- **Diarizes** speakers using pyannote (who said what)
- **Maps names** — detects real names from conversational context ("Good point, Neha") via LLM
- **Chunks and embeds** the transcript, stored in ChromaDB
- **Summarizes** the meeting: overview, key points, action items, decisions, participants
- **Answers questions** about any part of the meeting in natural language

---

## Architecture

```
Audio File
    │
    ├──[parallel]──────────────────────────────────┐
    │                                               │
    ▼                                               ▼
Groq Whisper large-v3                    pyannote/speaker-diarization
(transcription — text + timestamps)      (who spoke when — SPEAKER_00..N)
    │                                               │
    └──────────────────[merge]─────────────────────┘
                            │
                    Overlap-weighted speaker assignment
                    (majority overlap per Whisper segment)
                            │
                    Groq LLaMA 3.3-70b
                    Name mapping with evidence + confidence
                    (SPEAKER_00 → "Neha", threshold 0.7)
                            │
                    Chunking + Embedding
                    (all-MiniLM-L6-v2, metadata: speaker + speaker_name)
                            │
                    ChromaDB + BM25 index
                            │
                    ┌───────┴────────┐
                    │               │
               Summary           Q&A
          (LLaMA 3.3-70b)    Hybrid Search
                                    │
                          Dense (ChromaDB) × 0.7
                        + BM25 (keyword)   × 0.3
                          Weighted RRF fusion
                                    │
                          BAAI/bge-reranker-base
                          Cross-encoder reranking
                                    │
                          LLaMA 3.3-70b answer generation
```

---

## Key Design Decisions

**Why hybrid search instead of pure semantic search?**

Pure dense retrieval fails on exact names, dates, and domain-specific terms — embedding models treat "Q3 budget review" and "quarterly financial discussion" as similar, but miss "Gary Cope" or "SPEAKER_01." BM25 keyword matching catches these exactly. Weighted RRF fusion (dense 0.7, BM25 0.3) combines both: semantics win on paraphrased questions, keywords win on specifics. Recall improved from ~79% to ~90% on real meeting data.

**Why cross-encoder reranking?**

Bi-encoder retrieval scores each chunk independently — the model never sees the query and chunk together. Cross-encoders read both at once and score true relevance. BAAI/bge-reranker-base (sigmoid output, 0–1 range) was chosen over ms-marco models after testing: it filters hallucination-prone chunks without over-pruning.

**Why store both speaker labels?**

Name mapping is an LLM inference — it can be wrong. Permanently replacing `SPEAKER_00` with "Neha" before chunking means a wrong mapping corrupts every chunk in that meeting with no recovery path. Storing both `speaker: "SPEAKER_00"` and `speaker_name: "Neha"` in metadata means a correction is a single metadata update, not a full re-process.

**Why overlap-weighted diarization assignment?**

Whisper produces variable-length segments (2–15 seconds). pyannote produces speaker turns (often shorter). A Whisper segment spanning two turns was previously assigned to whichever speaker started first — giving the wrong speaker when someone spoke for only 0.5s before a handoff. The fix calculates overlap duration per speaker across the full segment window and assigns the majority speaker.

**Why Groq for everything?**

Groq's LPU inference runs LLaMA 3.3-70b at ~700 tok/s — fast enough that transcription, name mapping, and summarization feel near-instant for a 20-minute meeting. Free tier is 14,400 requests/day with no expiry, making it viable for a project with real usage without cost concerns.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Transcription | Groq Whisper large-v3 |
| Diarization | pyannote/speaker-diarization-3.1 |
| LLM (name mapping, QA, summary) | Groq LLaMA 3.3-70b-versatile |
| Embeddings | sentence-transformers/all-MiniLM-L6-v2 |
| Vector store | ChromaDB (persistent) |
| Sparse retrieval | rank-bm25 |
| Reranker | BAAI/bge-reranker-base |
| Backend | FastAPI + SQLite (meeting metadata) |
| Frontend | Next.js 16, Tailwind CSS |

---

## Evaluation Results

Evaluated on a real 20-minute meeting recording (26 chunks, 7 auto-generated QA pairs):

| Metric | Score |
|---|---|
| **Hit Rate** | **100%** |
| Avg Recall@5 | 90.5% |
| Avg Precision@5 | 50.0% |
| **Faithfulness** | **82.9%** |
| **Answer Relevancy** | **84.3%** |
| Smoke Test | **7 / 7 ✅** |

Evaluation methodology: ground truth QA pairs auto-generated by LLaMA 3.3-70b from the transcript, retrieval scored using MiniLM semantic similarity (threshold 0.6), RAG quality judged by LLaMA 3.3-70b on faithfulness and relevancy (0–1 scale).

---

## How to Run Locally

### Prerequisites

- Python 3.10+
- Node.js 18+
- A [Groq API key](https://console.groq.com) (free)
- A [Hugging Face token](https://huggingface.co/settings/tokens) (for pyannote — accept model terms at `pyannote/speaker-diarization-3.1`)

### Backend

```bash
cd backend
pip install -r requirements.txt

# Set environment variables
export GROQ_API_KEY=your_key_here
export HF_TOKEN=your_hf_token_here

uvicorn main:app --reload
```

### Frontend

```bash
cd frontend-new
npm install
npm run dev
```

Open [http://localhost:3000](http://localhost:3000).

---

## Project Structure

```
ai-meeting-memory/
├── backend/
│   ├── main.py                    # FastAPI endpoints
│   ├── transcription_service.py   # Whisper + diarization (parallel)
│   ├── diarization_service.py     # pyannote + overlap-weighted assignment
│   ├── name_mapping_service.py    # LLM speaker name detection
│   ├── chunking_service.py        # Transcript chunking + metadata
│   ├── embedding_service.py       # MiniLM embeddings
│   ├── storage_service.py         # ChromaDB store + hybrid search
│   ├── hybrid_search_service.py   # RRF fusion + bge-reranker
│   ├── qa_service.py              # RAG QA pipeline
│   ├── summary_service.py         # Meeting summarization
│   ├── evaluation_pipeline.py     # Automated eval (retrieval + RAG quality)
│   └── tests/
│       ├── test_hybrid_search.py
│       └── test_p1.py
└── frontend-new/
    └── src/
        ├── app/
        └── components/
            └── UploadDialog.tsx
```

---

## Limitations & Known Issues

- **Precision is lower than recall** — the reranker returns some off-topic chunks alongside correct ones. This is a cross-encoder calibration tradeoff: a higher threshold would improve precision but risk dropping correct chunks (currently 100% hit rate is the priority).
- **Indirect semantic paraphrases** (e.g. "client issue" vs "client escalation") sometimes miss in retrieval — a known limitation of bi-encoder + cross-encoder pipelines on short chunks.
- **Free tier rate limits** — Groq's free tier is generous (14,400 req/day) but very long meetings (60+ min) may hit limits during summarization.
- **Pyannote requires local GPU or patience** — diarization runs on CPU but is slow (~2–5x real-time).