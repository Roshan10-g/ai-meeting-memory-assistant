"""
embedding_service.py
--------------------
Takes the chunks output from chunking_service.py and converts each chunk's
text into a vector (embedding) using sentence-transformers.

These vectors are what gets stored in ChromaDB later — they allow us to do
semantic search (find chunks that MEAN something similar, not just exact words).

Expected input (from chunking_service.py):
    [
        {
            "text": "chunk content here...",
            "metadata": {
                "meeting_id": "uuid-here",
                "chunk_id":   "uuid-here_chunk_0",
                "timestamp":  0.0
            }
        },
        ...
    ]

Output:
    Same list, but each item now has an "embedding" key added:
    [
        {
            "text": "chunk content here...",
            "embedding": [0.021, -0.045, 0.312, ...],  # 384 numbers
            "metadata": {
                "meeting_id": "uuid-here",
                "chunk_id":   "uuid-here_chunk_0",
                "timestamp":  0.0
            }
        },
        ...
    ]
"""

from sentence_transformers import SentenceTransformer

# ─── CONFIG ────────────────────────────────────────────────────────────────────

MODEL_NAME = "all-MiniLM-L6-v2"

# ─── LOAD MODEL ONCE ───────────────────────────────────────────────────────────

print(f"[embedding_service] Loading model '{MODEL_NAME}'...")
embedding_model = SentenceTransformer(MODEL_NAME)
print(f"[embedding_service] Model loaded ✅")


# ─── MAIN FUNCTION ─────────────────────────────────────────────────────────────

def embed_chunks(chunks: list[dict]) -> list[dict]:
    """
    Converts each chunk's text into an embedding vector.

    Args:
        chunks : list[dict] — output from chunking_service.chunk_transcript()
                              each dict must have "text" and "metadata" keys

    Returns:
        Same list of dicts, each now with an "embedding" key added.
        embedding is a list of 384 floats.
    """

    if not chunks:
        print("[embedding_service] No chunks received — returning empty list.")
        return []

    texts = [chunk["text"] for chunk in chunks]

    print(f"[embedding_service] Generating embeddings for {len(texts)} chunks...")
    embeddings = embedding_model.encode(texts, convert_to_numpy=True)

    embedded_chunks = []
    for chunk, embedding_vector in zip(chunks, embeddings):
        embedded_chunks.append({
            "text":      chunk["text"],   # Zip runs two lists at a time 
            "embedding": embedding_vector.tolist(),
            "metadata":  chunk["metadata"]
        })

    print(f"[embedding_service] Done. Each embedding has {len(embeddings[0])} dimensions.")
    return embedded_chunks


def embed_text(text: str) -> list[float]:
    """
    Embed a single string (e.g. a search question) into a 384-dim vector.

    Args:
        text: any string to embed

    Returns:
        list of 384 floats
    """
    return embedding_model.encode([text])[0].tolist()


# ─── QUICK TEST ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uuid
    import sys
    from pathlib import Path

    sys.path.append(str(Path(__file__).resolve().parent))

    from transcription_service import transcribe_audio
    from chunking_service import chunk_transcript

    audio_path = str(Path(__file__).resolve().parent.parent.parent / "meetings" / "raw_audio" / "sample1.mp3")
    transcript_text, segments = transcribe_audio(audio_path)

    meeting_id = str(uuid.uuid4())
    print(f"\n[test] Meeting ID: {meeting_id}")

    transcript_data = {
        "transcript_text": transcript_text,
        "segments": segments
    }
    chunks = chunk_transcript(transcript_data, meeting_id=meeting_id)

    embedded_chunks = embed_chunks(chunks)

    print("\n─── Embedding Preview ───────────────────────────────")
    for ec in embedded_chunks:
        print(f"\n  chunk_id       : {ec['metadata']['chunk_id']}")
        print(f"  timestamp      : {ec['metadata']['timestamp']}s")
        print(f"  text preview   : {ec['text'][:60]}...")
        print(f"  embedding size : {len(ec['embedding'])} dimensions")
        print(f"  first 5 values : {ec['embedding'][:5]}")