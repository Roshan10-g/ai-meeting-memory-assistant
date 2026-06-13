"""
hybrid_search_service.py
------------------------
Implements hybrid search combining:
1. Dense retrieval  — ChromaDB (semantic similarity)
2. Sparse retrieval — BM25 (keyword matching on clean text)
3. Weighted RRF     — dense weighted higher (0.7) than BM25 (0.3)
                      because meeting transcripts are conversational
4. Cross-encoder Reranking — BAAI/bge-reranker-base scores each chunk
                              against the query and filters irrelevant ones

Flow:
    query
      ↓
    Dense (Chroma) ──┐
                     ├──► Weighted RRF ──► Cross-encoder Rerank ──► chunks
    Sparse (BM25)  ──┘

Why weighted RRF over equal RRF:
    Meeting transcripts are conversational — semantic meaning matters more
    than exact keyword match. Dense retrieval is more reliable here so
    we weight it higher (0.7 dense vs 0.3 BM25).

Why cross-encoder reranking over distance threshold:
    Distance threshold is a blunt cutoff — a chunk at 0.76 may be very
    relevant while one at 0.74 may be irrelevant. Cross-encoder reads
    the query and chunk TOGETHER and scores actual relevance, giving a
    much smarter and more accurate filter.

Usage:
    from services.hybrid_search_service import hybrid_index

    hybrid_index.add_chunks(embedded_chunks)       # at upload time
    results = hybrid_index.search(
        query_embedding   = question_embedding,
        query_text        = question,
        meeting_id        = meeting_id,
        chroma_collection = collection,
    )
"""

import re
from collections import defaultdict
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder


# ─── CONFIG ────────────────────────────────────────────────────────────────────

TOP_K              = 10     # candidates fetched from each retriever before fusion
FINAL_TOP_K        = 5      # results returned after reranking

RRF_K              = 60     # RRF constant (standard default from original paper)
DENSE_WEIGHT       = 0.7    # higher → semantic retrieval matters more
BM25_WEIGHT        = 0.3    # lower  → keyword retrieval is supplementary

RERANK_MODEL       = "BAAI/bge-reranker-base"
RERANK_THRESHOLD   = 0.0001    # cross-encoder score cutoff
                               # bge-reranker-base uses sigmoid → scores range 0.0 to 1.0
                               # 0.0001 = drop chunks with no relevance signal at all
                               # tune: raise to 0.01 (stricter) or lower to 0.00001 (more permissive)


# ─── CROSS-ENCODER (singleton) ─────────────────────────────────────────────────

print(f"[hybrid_search] Loading cross-encoder: {RERANK_MODEL}...")
reranker = CrossEncoder(RERANK_MODEL)
print(f"[hybrid_search] Cross-encoder ready ✅")


# ─── HELPERS ───────────────────────────────────────────────────────────────────

def remove_speaker_tags(text: str) -> str:
    """
    Strip speaker labels from chunk text before BM25 indexing.

    Examples:
        "[SPEAKER_00]: We need to finalize the budget."
        → "We need to finalize the budget."

        "[Neha]: Let's proceed with the plan."
        → "Let's proceed with the plan."
    """
    cleaned = re.sub(r"\[[^\]]+\]:\s*", "", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def tokenize(text: str) -> list[str]:
    """
    Lowercase + remove punctuation tokenizer for BM25.
    """
    text = text.lower()
    text = re.sub(r"[^\w\s]", "", text)
    return text.split()


def weighted_rrf_fusion(
    dense_results: list[dict],
    bm25_results:  list[dict],
    k:             int   = RRF_K,
    dense_weight:  float = DENSE_WEIGHT,
    bm25_weight:   float = BM25_WEIGHT,
) -> list[dict]:
    """
    Weighted Reciprocal Rank Fusion.

    Weighted RRF score = dense_weight * 1/(k+rank) + bm25_weight * 1/(k+rank)

    Why weighted for meeting transcripts:
        - Conversations use natural language → semantic/dense retrieval
          understands paraphrasing and meaning better
        - BM25 only catches exact keyword matches → useful but supplementary
        - So we weight dense higher: 0.7 dense, 0.3 BM25

    Args:
        dense_results : ranked list from Chroma  (index 0 = best)
        bm25_results  : ranked list from BM25    (index 0 = best)
        k             : RRF constant (60 is standard)
        dense_weight  : weight for dense rankings  (default 0.7)
        bm25_weight   : weight for BM25 rankings   (default 0.3)

    Returns:
        Merged list sorted by weighted RRF score descending.
    """
    scores    = defaultdict(float)
    chunk_map = {}

    for rank, chunk in enumerate(dense_results):
        cid = chunk["chunk_id"]
        scores[cid] += dense_weight * (1.0 / (k + rank + 1))
        chunk_map[cid] = chunk

    for rank, chunk in enumerate(bm25_results):
        cid = chunk["chunk_id"]
        scores[cid] += bm25_weight * (1.0 / (k + rank + 1))
        if cid not in chunk_map:
            chunk_map[cid] = chunk

    sorted_ids = sorted(scores, key=lambda cid: scores[cid], reverse=True)

    fused = []
    for cid in sorted_ids:
        chunk = chunk_map[cid].copy()
        chunk["rrf_score"] = round(scores[cid], 6)
        fused.append(chunk)

    return fused


DENSE_DISTANCE_THRESHOLD = 1.5  # fallback: protect strong dense matches

def rerank_chunks(
    query_text:  str,
    chunks:      list[dict],
    top_k:       int   = FINAL_TOP_K,
    threshold:   float = RERANK_THRESHOLD,
) -> list[dict]:
    if not chunks:
        return []

    # Save top RRF chunk BEFORE sorting by rerank score
    original_top = chunks[0]

    pairs = [
        (query_text, remove_speaker_tags(chunk["text"]))
        for chunk in chunks
    ]

    scores = reranker.predict(pairs)

    scored_chunks = []
    for chunk, score in zip(chunks, scores):
        c = chunk.copy()
        c["rerank_score"] = round(float(score), 4)
        scored_chunks.append(c)

    scored_chunks.sort(key=lambda x: x["rerank_score"], reverse=True)

    filtered = [c for c in scored_chunks if c["rerank_score"] >= threshold]

    # Fallback: protect top RRF chunk if reranker dropped it but distance was strong
    if (original_top
            and original_top["chunk_id"] not in [c["chunk_id"] for c in filtered]
            and original_top.get("distance", 999) < DENSE_DISTANCE_THRESHOLD):
        print(f"[hybrid_search] ⚠️  Fallback: adding top dense chunk '{original_top['chunk_id']}' (dist={original_top.get('distance')}) back.")
        filtered.append(original_top)

    if not filtered:
        print(f"[hybrid_search] ⚠️  All chunks below rerank threshold ({threshold}) — no relevant results.")
        return []

    result = filtered[:top_k]
    print(f"[hybrid_search] Reranking: {len(chunks)} → {len(filtered)} passed threshold → returning top {len(result)} ✅")

    return result


# ─── MAIN CLASS ────────────────────────────────────────────────────────────────

class HybridSearchIndex:
    """
    Per-meeting BM25 index that stays in sync with ChromaDB.

    Lifecycle:
        1. rebuild_from_chroma() — called ONCE at server startup to restore
                                   BM25 indexes from existing ChromaDB data
        2. add_chunks()          — called at upload time, builds/updates BM25
        3. search()              — called at query time, runs full pipeline

    Pipeline:
        Dense (Chroma) + BM25 → Weighted RRF → Cross-encoder Rerank → results
    """

    def __init__(self):
        # meeting_id → { "corpus": [[tokens],...], "chunk_ids": [...], "bm25": BM25Okapi }
        self._indexes: dict[str, dict] = {}
        print("[hybrid_search] HybridSearchIndex ready ✅")

    # ── Rebuild BM25 from ChromaDB on startup ──────────────────────────────────

    def rebuild_from_chroma(self, chroma_collection) -> None:
        """
        Rebuild all BM25 indexes from existing ChromaDB data on server startup.

        WHY THIS EXISTS:
            BM25 index lives in RAM — wiped on every server restart.
            ChromaDB is persistent (on disk) — survives restarts.
            Without this, BM25 is empty after restart → hybrid search silently
            degrades to pure dense search until new chunks are uploaded.

        HOW IT WORKS:
            1. Fetch ALL documents + metadata from ChromaDB (no embeddings needed)
            2. Group chunks by meeting_id
            3. Rebuild BM25 index for each meeting using the same
               remove_speaker_tags() + tokenize() pipeline as add_chunks()

        Called ONCE at startup in storage_service.py, right after the
        ChromaDB collection is initialized.

        Args:
            chroma_collection : the ChromaDB collection object
        """
        print("[hybrid_search] Rebuilding BM25 indexes from ChromaDB...")

        result    = chroma_collection.get(include=["documents", "metadatas"])
        documents = result.get("documents", [])
        metadatas = result.get("metadatas", [])

        if not documents:
            print("[hybrid_search] ChromaDB is empty — no BM25 indexes to rebuild.")
            return

        # Group by meeting_id
        by_meeting: dict[str, list] = defaultdict(list)
        for doc, meta in zip(documents, metadatas):
            mid = meta.get("meeting_id")
            if mid:
                by_meeting[mid].append({"text": doc, "metadata": meta})

        # Rebuild BM25 index for each meeting
        for meeting_id, chunks in by_meeting.items():
            corpus    = []
            chunk_ids = []

            for chunk in chunks:
                clean  = remove_speaker_tags(chunk["text"])
                tokens = tokenize(clean)
                corpus.append(tokens)
                chunk_ids.append(chunk["metadata"].get("chunk_id", ""))

            self._indexes[meeting_id] = {
                "corpus":    corpus,
                "chunk_ids": chunk_ids,
                "bm25":      BM25Okapi(corpus),
            }
            print(f"[hybrid_search] Rebuilt BM25 for '{meeting_id}': {len(corpus)} docs ✅")

        print(f"[hybrid_search] BM25 rebuild complete — {len(by_meeting)} meeting(s) restored ✅")

    # ── Build / update BM25 index at upload time ───────────────────────────────

    def add_chunks(self, embedded_chunks: list[dict]) -> None:
        """
        Build or update BM25 index for each meeting in the provided chunks.

        IMPORTANT: Call this right after storage_service.store_chunks()
        so Chroma and BM25 always stay in sync.

        Args:
            embedded_chunks: same list passed to storage_service.store_chunks()
                             each must have "text" and "metadata" keys
        """
        by_meeting: dict[str, list] = defaultdict(list)
        for chunk in embedded_chunks:
            mid = chunk["metadata"]["meeting_id"]
            by_meeting[mid].append(chunk)

        for meeting_id, chunks in by_meeting.items():
            existing     = self._indexes.get(meeting_id, {"corpus": [], "chunk_ids": []})
            existing_ids = set(existing["chunk_ids"])

            added = 0
            for chunk in chunks:
                cid = chunk["metadata"]["chunk_id"]
                if cid not in existing_ids:
                    clean  = remove_speaker_tags(chunk["text"])
                    tokens = tokenize(clean)
                    existing["corpus"].append(tokens)
                    existing["chunk_ids"].append(cid)
                    existing_ids.add(cid)
                    added += 1

            if existing["corpus"]:
                existing["bm25"]          = BM25Okapi(existing["corpus"])
                self._indexes[meeting_id] = existing
                print(f"[hybrid_search] BM25 for '{meeting_id}': {len(existing['corpus'])} docs (+{added} new) ✅")

    # ── BM25 search ────────────────────────────────────────────────────────────

    def _bm25_search(
        self,
        query_text:  str,
        meeting_id:  str,
        top_k:       int,
        all_chunks:  list[dict],
    ) -> list[dict]:
        """
        Internal BM25 keyword search for a single meeting.

        Args:
            query_text : raw question text
            meeting_id : which meeting to search
            top_k      : max results to return
            all_chunks : dense results used as fallback chunk lookup

        Returns:
            Ranked list of chunk dicts with bm25_score added.
        """
        index_data = self._indexes.get(meeting_id)

        if not index_data or not index_data.get("bm25"):
            print(f"[hybrid_search] No BM25 index for '{meeting_id}' — skipping sparse search.")
            return []

        bm25      = index_data["bm25"]
        chunk_ids = index_data["chunk_ids"]

        tokens = tokenize(remove_speaker_tags(query_text))
        scores = bm25.get_scores(tokens)

        chunk_lookup = {c["chunk_id"]: c for c in all_chunks}
        scored       = sorted(zip(scores, chunk_ids), key=lambda x: x[0], reverse=True)

        results = []
        for score, cid in scored[:top_k]:
            if score <= 0:
                continue
            chunk = chunk_lookup.get(cid)
            if chunk:
                c = chunk.copy()
                c["bm25_score"] = round(float(score), 4)
                results.append(c)

        return results

    # ── Main search ────────────────────────────────────────────────────────────

    def search(
        self,
        query_embedding:   list[float],
        query_text:        str,
        meeting_id:        str,
        chroma_collection,
        top_k:             int   = TOP_K,
        final_top_k:       int   = FINAL_TOP_K,
        dense_weight:      float = DENSE_WEIGHT,
        bm25_weight:       float = BM25_WEIGHT,
        rerank_threshold:  float = RERANK_THRESHOLD,
    ) -> list[dict]:
        """
        Full hybrid search pipeline:
            Dense → BM25 → Weighted RRF → Cross-encoder Rerank

        Args:
            query_embedding   : 384-dim vector from embedding_service
            query_text        : raw question string (for BM25 + reranker)
            meeting_id        : UUID to scope search to one meeting
            chroma_collection : ChromaDB collection object
            top_k             : candidates from each retriever before fusion
            final_top_k       : max results returned after reranking
            dense_weight      : RRF weight for dense results (default 0.7)
            bm25_weight       : RRF weight for BM25 results  (default 0.3)
            rerank_threshold  : min cross-encoder score to keep a chunk

        Returns:
            Relevant chunk dicts, or [] if nothing relevant found.
            Each chunk has: text, chunk_id, timestamp, speaker,
                            distance, rrf_score, rerank_score
        """

        # ── Step 1: Dense retrieval from Chroma ───────────────────────────────
        print(f"[hybrid_search] Step 1 — Dense retrieval (top_k={top_k})...")
        raw = chroma_collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where={"meeting_id": meeting_id},
            include=["documents", "metadatas", "distances"],
        )

        dense_chunks = []
        if raw and raw.get("documents"):
            for doc, meta, dist in zip(
                raw["documents"][0],
                raw["metadatas"][0],
                raw["distances"][0],
            ):
                dense_chunks.append({
                    "text":      doc,
                    "chunk_id":  meta.get("chunk_id", ""),
                    "timestamp": meta.get("timestamp", 0.0),
                    "speaker":   meta.get("speaker", ""),
                    "distance":  round(dist, 4),
                })

        if not dense_chunks:
            print("[hybrid_search] No dense results — returning empty.")
            return []

        print(f"[hybrid_search] Dense: {len(dense_chunks)} chunks.")

        # ── Step 2: BM25 retrieval ─────────────────────────────────────────────
        print(f"[hybrid_search] Step 2 — BM25 retrieval (top_k={top_k})...")
        bm25_chunks = self._bm25_search(
            query_text=query_text,
            meeting_id=meeting_id,
            top_k=top_k,
            all_chunks=dense_chunks,
        )
        print(f"[hybrid_search] BM25: {len(bm25_chunks)} chunks.")

        # ── Step 3: Weighted RRF fusion ────────────────────────────────────────
        print(f"[hybrid_search] Step 3 — Weighted RRF (dense={dense_weight}, bm25={bm25_weight})...")
        fused = weighted_rrf_fusion(
            dense_results=dense_chunks,
            bm25_results=bm25_chunks,
            dense_weight=dense_weight,
            bm25_weight=bm25_weight,
        )
        print(f"[hybrid_search] After RRF: {len(fused)} unique chunks.")

        # ── Step 4: Cross-encoder reranking ───────────────────────────────────
        print(f"[hybrid_search] Step 4 — Cross-encoder reranking (threshold={rerank_threshold})...")
        return rerank_chunks(
            query_text=query_text,
            chunks=fused,
            top_k=final_top_k,
            threshold=rerank_threshold,
        )


# ─── SINGLETON ─────────────────────────────────────────────────────────────────

hybrid_index = HybridSearchIndex()