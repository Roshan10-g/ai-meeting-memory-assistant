"""
test_hybrid_search.py
---------------------
Self-contained test for the hybrid search pipeline.

Tests:
    1. Relevant question        → should return correct chunk + high rerank score
    2. Irrelevant question      → should return [] (nothing relevant)
    3. Partial match question   → should return only the relevant chunk
    4. Keyword-heavy question   → BM25 should boost the right chunk
    5. Multi-chunk question     → should return multiple relevant chunks

Run:
    python test_hybrid_search.py

No real meeting or API needed — uses fake in-memory chunks.
Chroma runs in-memory (no disk writes).
"""

import uuid
import time
import numpy as np
from sentence_transformers import SentenceTransformer
from collections import defaultdict
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
import chromadb
import re
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# adds backend/ to path → "from services.xxx import yyy" works

# ─── INLINE PIPELINE (no service imports needed) ───────────────────────────────
# We inline the logic here so this script is fully standalone.
# This mirrors exactly what hybrid_search_service.py does.

DENSE_WEIGHT      = 0.7
BM25_WEIGHT       = 0.3
RRF_K             = 60
RERANK_THRESHOLD  = 0.0001
TOP_K             = 10
FINAL_TOP_K       = 5

print("="*65)
print("  HYBRID SEARCH TEST")
print("="*65)

# ─── LOAD MODELS ───────────────────────────────────────────────────────────────

print("\n[setup] Loading MiniLM embedding model...")
embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
print("[setup] Loading cross-encoder reranker...")
from sentence_transformers import CrossEncoder

reranker = CrossEncoder(
    "BAAI/bge-reranker-base"
)
print("[setup] Models ready ✅\n")

# ─── IN-MEMORY CHROMA ──────────────────────────────────────────────────────────

chroma_client = chromadb.Client()   # in-memory, no disk writes
collection    = chroma_client.get_or_create_collection("test_chunks")

# ─── HELPERS ───────────────────────────────────────────────────────────────────

def remove_speaker_tags(text):
    cleaned = re.sub(r"\[[^\]]+\]:\s*", "", text)
    return re.sub(r"\s+", " ", cleaned).strip()

def tokenize(text):
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    return text.split()

def weighted_rrf(dense_results, bm25_results, k=RRF_K):
    scores    = defaultdict(float)
    chunk_map = {}

    for rank, chunk in enumerate(dense_results):
        cid = chunk["chunk_id"]
        scores[cid] += DENSE_WEIGHT * (1.0 / (k + rank + 1))
        chunk_map[cid] = chunk

    for rank, chunk in enumerate(bm25_results):
        cid = chunk["chunk_id"]
        scores[cid] += BM25_WEIGHT * (1.0 / (k + rank + 1))
        if cid not in chunk_map:
            chunk_map[cid] = chunk

    sorted_ids = sorted(scores, key=lambda cid: scores[cid], reverse=True)
    fused = []
    for cid in sorted_ids:
        c = chunk_map[cid].copy()
        c["rrf_score"] = round(scores[cid], 6)
        fused.append(c)
    return fused

DENSE_DISTANCE_THRESHOLD = 1.5  # tune this

def rerank(query, chunks, threshold=RERANK_THRESHOLD, top_k=FINAL_TOP_K):
    if not chunks:
        return []

    # Save original dense order BEFORE sorting by rerank
    original_top_dense = chunks[0] if chunks else None  # top RRF chunk (proxy for top dense)

    pairs  = [(query, remove_speaker_tags(c["text"])) for c in chunks]
    scores = reranker.predict(pairs)
    for chunk, score in zip(chunks, scores):
        chunk["rerank_score"] = round(float(score), 4)
    chunks.sort(key=lambda x: x["rerank_score"], reverse=True)

    filtered = [c for c in chunks if c["rerank_score"] >= threshold][:top_k]

    # Fallback: protect top RRF chunk if reranker dropped it but distance was strong
    if (original_top_dense
            and original_top_dense["chunk_id"] not in [c["chunk_id"] for c in filtered]
            and original_top_dense.get("distance", 999) < DENSE_DISTANCE_THRESHOLD):
        filtered.append(original_top_dense)

    return filtered



# ─── FAKE MEETING CHUNKS ───────────────────────────────────────────────────────
# Realistic meeting transcript chunks with speaker tags

MEETING_ID = str(uuid.uuid4())

fake_chunks = [
    {
        "chunk_id": "chunk_001",
        "text":     "[Neha]: After reviewing the proposals, we approved a budget of 50,000 for Q3 marketing campaigns.",
        "speaker":  "Neha",
        "timestamp": 120.0,
    },
    {
        "chunk_id": "chunk_002",
        "text":     "[John]: I will send the detailed project timeline to the team by Friday end of day.",
        "speaker":  "John",
        "timestamp": 240.0,
    },
    {
        "chunk_id": "chunk_003",
        "text":     "[Roshan]: The team discussed hiring two new backend engineers to handle the increased workload next quarter.",
        "speaker":  "Roshan",
        "timestamp": 360.0,
    },
    {
        "chunk_id": "chunk_004",
        "text":     "[Sarah]: Sorry I am a bit late, just joined the call.",
        "speaker":  "Sarah",
        "timestamp": 15.0,
    },
    {
        "chunk_id": "chunk_005",
        "text":     "[Neha]: The next team meeting is scheduled for Monday at 10am. Please come prepared with your weekly updates.",
        "speaker":  "Neha",
        "timestamp": 480.0,
    },
    {
        "chunk_id": "chunk_006",
        "text":     "[John]: Regarding the client escalation, we decided to assign Roshan as the primary point of contact.",
        "speaker":  "John",
        "timestamp": 600.0,
    },
    {
        "chunk_id": "chunk_007",
        "text":     "[Roshan]: The current infrastructure costs are running 20 percent over budget. We need to optimize the cloud usage.",
        "speaker":  "Roshan",
        "timestamp": 720.0,
    },
]

# ─── STORE CHUNKS ──────────────────────────────────────────────────────────────

print("[setup] Embedding and storing fake chunks...")

texts      = [c["text"] for c in fake_chunks]
embeddings = embedder.encode(texts).tolist()

collection.upsert(
    ids        = [c["chunk_id"] for c in fake_chunks],
    embeddings = embeddings,
    documents  = texts,
    metadatas  = [
        {"chunk_id": c["chunk_id"], "meeting_id": MEETING_ID,
         "speaker": c["speaker"], "timestamp": c["timestamp"]}
        for c in fake_chunks
    ],
)
print(f"[setup] Stored {len(fake_chunks)} chunks in Chroma ✅")

# Build BM25 index
bm25_corpus   = [tokenize(remove_speaker_tags(c["text"])) for c in fake_chunks]
bm25_ids      = [c["chunk_id"] for c in fake_chunks]
bm25_index    = BM25Okapi(bm25_corpus)
print(f"[setup] BM25 index built ({len(bm25_corpus)} docs) ✅\n")

# ─── SEARCH FUNCTION ───────────────────────────────────────────────────────────

def hybrid_search(question):
    # Step 1: Dense
    q_emb = embedder.encode([question])[0].tolist()
    raw   = collection.query(
        query_embeddings=[q_emb],
        n_results=min(TOP_K, len(fake_chunks)),
        where={"meeting_id": MEETING_ID},
        include=["documents", "metadatas", "distances"],
    )
    dense_chunks = []
    for doc, meta, dist in zip(raw["documents"][0], raw["metadatas"][0], raw["distances"][0]):
        dense_chunks.append({
            "text":         doc,
            "chunk_id":     meta["chunk_id"],
            "timestamp":    meta["timestamp"],
            "speaker":      meta["speaker"],
            "distance":     round(dist, 4),
        })

    # Step 2: BM25
    tokens     = tokenize(question)
    bm25_scores = bm25_index.get_scores(tokens)
    lookup     = {c["chunk_id"]: c for c in dense_chunks}
    scored     = sorted(zip(bm25_scores, bm25_ids), key=lambda x: x[0], reverse=True)
    bm25_chunks = []
    for score, cid in scored[:TOP_K]:
        if score <= 0:
            continue
        chunk = lookup.get(cid)
        if chunk:
            c = chunk.copy()
            c["bm25_score"] = round(float(score), 4)
            bm25_chunks.append(c)

    # Step 3: Weighted RRF
    fused = weighted_rrf(dense_chunks, bm25_chunks)

    # Step 4: Cross-encoder rerank
    final = rerank(question, fused)

    return dense_chunks, bm25_chunks, fused, final


# ─── TEST CASES ────────────────────────────────────────────────────────────────

test_cases = [
    {
        "id":       "T1",
        "label":    "Relevant — direct semantic match",
        "question": "What was the budget decision?",
        "expect":   "chunk_001",
    },
    {
        "id":       "T2",
        "label":    "Relevant — keyword heavy (BM25 should help)",
        "question": "Who will send the project timeline?",
        "expect":   "chunk_002",
    },
    {
        "id":       "T3",
        "label":    "Relevant — multi chunk expected",
        "question": "What are the action items from the meeting?",
        "expect":   "multiple",
    },
    {
        "id":       "T4",
        "label":    "Irrelevant — should return nothing",
        "question": "What is the CEO salary?",
        "expect":   "empty",
    },
    {
        "id":       "T5",
        "label":    "Partial match — filler chunk should be filtered",
        "question": "When is the next meeting?",
        "expect":   "chunk_005",
    },
    {
        "id":       "T6",
        "label":    "Relevant — indirect semantic match",
        "question": "Who is handling the client issue?",
        "expect":   "chunk_006",
    },
]

# ─── RUN TESTS ─────────────────────────────────────────────────────────────────

PASS = 0
FAIL = 0

for tc in test_cases:
    print("─" * 65)
    print(f"  {tc['id']} | {tc['label']}")
    print(f"  Q: \"{tc['question']}\"")
    print(f"  Expected: {tc['expect']}")
    print()

    dense_chunks, bm25_chunks, fused, final = hybrid_search(tc["question"])

    # ── Dense results ──────────────────────────────────────────────────────
    print("  [Step 1] Dense retrieval:")
    for c in dense_chunks[:5]:
        print(f"    {c['chunk_id']}  dist={c['distance']:.4f}  \"{c['text'][:60]}...\"")

    # ── BM25 results ───────────────────────────────────────────────────────
    print(f"\n  [Step 2] BM25 retrieval ({len(bm25_chunks)} keyword matches):")
    if bm25_chunks:
        for c in bm25_chunks[:3]:
            print(f"    {c['chunk_id']}  bm25={c.get('bm25_score', 0):.4f}  \"{c['text'][:60]}...\"")
    else:
        print("    (no keyword matches)")

    # ── RRF results ────────────────────────────────────────────────────────
    print(f"\n  [Step 3] Weighted RRF (dense={DENSE_WEIGHT}, bm25={BM25_WEIGHT}):")
    for c in fused[:5]:
        print(f"    {c['chunk_id']}  rrf={c['rrf_score']:.6f}")

    # ── Rerank results ─────────────────────────────────────────────────────
    print(f"\n  [Step 4] Cross-encoder rerank (threshold={RERANK_THRESHOLD}):")
    # Show all fused chunks with their rerank scores before filtering
    pairs  = [(tc["question"], remove_speaker_tags(c["text"])) for c in fused]
    scores = reranker.predict(pairs)
    print("    All rerank scores (before threshold filter):")
    for c, s in sorted(zip(fused, scores), key=lambda x: x[1], reverse=True):
        passed = "✅ KEPT  " if s >= RERANK_THRESHOLD else "❌ DROPPED"
        print(f"    {passed}  {c['chunk_id']}  rerank={s:.4f}  \"{c['text'][:55]}...\"")

    # ── Final result ───────────────────────────────────────────────────────
    print(f"\n  [Result] {len(final)} chunk(s) returned:")
    if final:
        for c in final:
            print(f"    ✅ {c['chunk_id']}  rerank={c['rerank_score']:.4f}  speaker={c['speaker']}")
            print(f"       \"{c['text']}\"")
    else:
        print("    → 'This topic wasn't discussed in the meeting.'")

    # ── Pass/Fail ──────────────────────────────────────────────────────────
    returned_ids = [c["chunk_id"] for c in final]
    if tc["expect"] == "empty":
        ok = len(final) == 0
    elif tc["expect"] == "multiple":
        ok = len(final) >= 2
    else:
        ok = tc["expect"] in returned_ids

    status = "✅ PASS" if ok else "❌ FAIL"
    if ok: PASS += 1
    else:  FAIL += 1
    print(f"\n  {status}")
    print()

# ─── SUMMARY ───────────────────────────────────────────────────────────────────

print("=" * 65)
print(f"  RESULTS:  {PASS} passed  |  {FAIL} failed  |  {len(test_cases)} total")
print("=" * 65)

if FAIL > 0:
    print("\n  Tune suggestions:")
    print("  - Too many irrelevant chunks passing → raise RERANK_THRESHOLD")
    print("  - Too many relevant chunks dropped   → lower RERANK_THRESHOLD")
    print("  - BM25 not helping keyword queries   → check tokenizer / tags")
    print("  - Wrong chunk ranking                → adjust DENSE_WEIGHT / BM25_WEIGHT")