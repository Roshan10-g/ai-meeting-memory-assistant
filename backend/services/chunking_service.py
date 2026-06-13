"""
chunking_service.py
-------------------
Takes the transcript output from transcription_service.py and splits it
into overlapping chunks. Each chunk gets metadata including timestamp,
the dominant speaker (original label), and the mapped speaker name.

Expected input:
    {
        "transcript_text": "[SPEAKER_00]: Hello everyone.\n[SPEAKER_01]: Thanks...",
        "segments": [
            {"start": 0.0, "end": 4.2, "text": "Hello everyone...", "speaker": "SPEAKER_00"},
            ...
        ]
    }

speaker_mapping (optional):
    {"SPEAKER_00": "Roshan", "SPEAKER_01": "SPEAKER_01"}
    Unidentified speakers keep their original label as the value.

Output:
    [
        {
            "text": "[SPEAKER_00]: Hello everyone. Thanks for joining today...",
            "metadata": {
                "meeting_id":   "uuid",
                "chunk_id":     "uuid_chunk_0",
                "timestamp":    0.0,
                "speaker":      "SPEAKER_00",   ← original diarization label (always reliable)
                "speaker_name": "Roshan"        ← mapped name, or same as speaker if unknown
            }
        },
        ...
    ]

WHY STORE BOTH:
    speaker      → original pyannote label, ground truth, never changes
    speaker_name → LLM's best guess at real name, may be wrong

    If name mapping is incorrect, only speaker_name needs correction.
    The original speaker label is always available for recovery.
    Displaying speaker_name to users while filtering by speaker internally
    gives clean UX without losing data integrity.
"""

from langchain_text_splitters import RecursiveCharacterTextSplitter


# ─── CONFIG ────────────────────────────────────────────────────────────────────

CHUNK_SIZE    = 800
CHUNK_OVERLAP = 150


# ─── HELPERS ───────────────────────────────────────────────────────────────────

def find_timestamp_for_chunk(chunk_text: str, segments: list[dict]) -> float:
    """
    Find the start timestamp of the first segment whose text appears in the chunk.
    Falls back to 0.0 if nothing matches.
    """
    for segment in segments:
        if segment["text"].strip() in chunk_text:
            return segment["start"]
    return 0.0


def find_speaker_for_chunk(chunk_text: str, segments: list[dict]) -> str:
    """
    Find the dominant speaker in a chunk.

    Strategy: collect all speakers from segments whose text appears in the
    chunk, then return the most frequent one. Falls back to "SPEAKER_00".
    """
    speaker_counts: dict[str, int] = {}

    for segment in segments:
        if segment["text"].strip() in chunk_text:
            speaker = segment.get("speaker", "SPEAKER_00")
            speaker_counts[speaker] = speaker_counts.get(speaker, 0) + 1

    if not speaker_counts:
        return "SPEAKER_00"

    return max(speaker_counts, key=speaker_counts.get)


# ─── MAIN FUNCTION ─────────────────────────────────────────────────────────────

def chunk_transcript(
    transcript_data: dict,
    meeting_id:      str,
    speaker_mapping: dict[str, str] | None = None,
) -> list[dict]:
    """
    Splits the full transcript into chunks with metadata.

    Args:
        transcript_data : dict — must have "transcript_text" and "segments" keys
        meeting_id      : str  — UUID for this meeting
        speaker_mapping : dict — optional, maps SPEAKER_XX → real name
                                 e.g. {"SPEAKER_00": "Roshan", "SPEAKER_01": "SPEAKER_01"}
                                 If None or empty, speaker_name = speaker (original label)

    Returns:
        List of chunk dicts, each with "text" and "metadata".
        Metadata includes both "speaker" (original) and "speaker_name" (mapped).
    """
    transcript_text = transcript_data["transcript_text"]
    segments        = transcript_data["segments"]
    mapping         = speaker_mapping or {}

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        add_start_index=False,
    )

    raw_chunks = splitter.split_text(transcript_text)

    chunks_with_metadata = []

    for index, chunk_text in enumerate(raw_chunks):
        chunk_id  = f"{meeting_id}_chunk_{index}"
        timestamp = find_timestamp_for_chunk(chunk_text, segments)
        speaker   = find_speaker_for_chunk(chunk_text, segments)

        # Look up mapped name — fall back to original label if not in mapping
        speaker_name = mapping.get(speaker, speaker)

        chunks_with_metadata.append({
            "text": chunk_text,
            "metadata": {
                "meeting_id":   meeting_id,
                "chunk_id":     chunk_id,
                "timestamp":    timestamp,
                "speaker":      speaker,       # original SPEAKER_XX — ground truth
                "speaker_name": speaker_name,  # mapped real name, or SPEAKER_XX if unknown
            }
        })

    print(f"[chunking_service] '{meeting_id}' → {len(chunks_with_metadata)} chunks created.")
    return chunks_with_metadata


# ─── QUICK TEST ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uuid
    from transcription_service import transcribe_audio

    transcript_text, segments = transcribe_audio("meetings/raw_audio/sample1.mp3")

    transcript_data = {
        "transcript_text": transcript_text,
        "segments":        segments,
    }

    meeting_id      = str(uuid.uuid4())
    speaker_mapping = {"SPEAKER_00": "Roshan", "SPEAKER_01": "Neha"}

    print(f"Meeting ID: {meeting_id}")

    results = chunk_transcript(transcript_data, meeting_id=meeting_id, speaker_mapping=speaker_mapping)

    print("\n─── Chunk Preview ───────────────────────────────────")
    for r in results[:3]:
        print(f"\n  chunk_id     : {r['metadata']['chunk_id']}")
        print(f"  speaker      : {r['metadata']['speaker']}")
        print(f"  speaker_name : {r['metadata']['speaker_name']}")
        print(f"  timestamp    : {r['metadata']['timestamp']}s")
        print(f"  text         : {r['text'][:80]}...")