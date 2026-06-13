"""
storage_service.py
------------------
Handles storing and searching embedded chunks in ChromaDB.

Provides:
  - store_chunks(embedded_chunks)  → saves to ChromaDB + updates BM25 index
  - search_chunks(...)             → hybrid search (dense + BM25 + Weighted RRF + Cross-encoder Rerank)

Startup behavior:
  On import, this module calls hybrid_index.rebuild_from_chroma() so that
  BM25 indexes are restored from existing ChromaDB data after every server
  restart. Without this, BM25 would be empty on startup and hybrid search
  would silently degrade to pure dense search.
"""

import chromadb
from pathlib import Path
from services.hybrid_search_service import hybrid_index

# ─── CONFIG ────────────────────────────────────────────────────────────────────

CHROMA_PATH     = str(Path(__file__).resolve().parent.parent / "chroma_db")
COLLECTION_NAME = "meeting_chunks"

# ─── INIT CLIENT + COLLECTION ──────────────────────────────────────────────────

print(f"[storage_service] Connecting to ChromaDB at: {CHROMA_PATH}")
chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
collection    = chroma_client.get_or_create_collection(name=COLLECTION_NAME)
print(f"[storage_service] Collection '{COLLECTION_NAME}' ready ✅")

# ─── REBUILD BM25 ON STARTUP ───────────────────────────────────────────────────
# BM25 lives in RAM and is wiped on every server restart.
# ChromaDB is on disk and persists. So we rebuild BM25 from ChromaDB here,
# once at startup, so hybrid search works immediately without waiting for
# a new upload.

hybrid_index.rebuild_from_chroma(collection)


# ─── STORE CHUNKS ──────────────────────────────────────────────────────────────

def store_chunks(embedded_chunks: list[dict]) -> None:
    """
    Save embedded chunks into ChromaDB AND update the BM25 index.

    Both stores are updated together so they never go out of sync.

    Args:
        embedded_chunks: list of dicts from embedding_service.embed_chunks()
                         each must have: "text", "embedding", "metadata"
    """
    if not embedded_chunks:
        print("[storage_service] No chunks to store.")
        return

    ids        = [chunk["metadata"]["chunk_id"] for chunk in embedded_chunks]
    embeddings = [chunk["embedding"]            for chunk in embedded_chunks]
    documents  = [chunk["text"]                 for chunk in embedded_chunks]
    metadatas  = [chunk["metadata"]             for chunk in embedded_chunks]

    # ── Store in Chroma ────────────────────────────────────────────────────────
    collection.upsert(
        ids=ids,
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas,
    )
    print(f"[storage_service] Stored {len(embedded_chunks)} chunks in ChromaDB ✅")

    # ── Update BM25 index (keeps in sync with Chroma) ─────────────────────────
    hybrid_index.add_chunks(embedded_chunks)


# ─── SEARCH CHUNKS ─────────────────────────────────────────────────────────────

def search_chunks(
    query_embedding: list[float],
    query_text:      str,
    meeting_id:      str,
    top_k:           int = 5,
) -> list[dict]:
    """
    Hybrid search: Dense (Chroma) + BM25 + Weighted RRF + Cross-encoder Reranking.

    Args:
        query_embedding : 384-dim vector from embedding_service
        query_text      : raw question string (for BM25 + cross-encoder)
        meeting_id      : UUID to scope search to one meeting
        top_k           : final number of results to return after reranking

    Returns:
        List of relevant chunk dicts with keys:
            text, chunk_id, timestamp, speaker, distance, rrf_score, rerank_score
        Returns [] if nothing relevant found — caller should handle this
        as "topic not discussed in meeting".
    """
    return hybrid_index.search(
        query_embedding   = query_embedding,
        query_text        = query_text,
        meeting_id        = meeting_id,
        chroma_collection = collection,
        final_top_k       = top_k,
    )