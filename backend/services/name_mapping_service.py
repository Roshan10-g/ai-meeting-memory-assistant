"""
name_mapping_service.py
-----------------------
Detects real speaker names from a diarized transcript using Groq.

Flow:
  1. Send transcript sample to Groq with a structured prompt
  2. Groq reads context clues and returns name + evidence + confidence
  3. Returns a mapping dict: {"SPEAKER_00": "Arjun", "SPEAKER_01": "Neha"}
     Low-confidence or unidentified speakers keep their SPEAKER_XX label
  4. Transcript text is NOT modified — original SPEAKER_XX labels preserved
  5. Caller stores mapping as metadata alongside chunks (safer than replacing)

Key changes from previous version:
  - Transcript is NO LONGER modified — _apply_mapping() removed
  - Prompt now asks for evidence + confidence per speaker
  - Confidence threshold: mappings below 0.7 fall back to original label
  - Wider sampling: first 3000 + middle 3000 + last 3000 chars
  - Hallucination guard: explicit "say Unknown if not sure" instruction

Usage:
  from services.name_mapping_service import map_speaker_names

  mapping = map_speaker_names(transcript_text)
  # {"SPEAKER_00": "Arjun", "SPEAKER_01": "SPEAKER_01"}  ← unknown kept as-is
"""

import json
import re
import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

# ─── CONFIG ────────────────────────────────────────────────────────────────────

load_dotenv(Path(__file__).resolve().parent / ".env")

CONFIDENCE_THRESHOLD = 0.7   # below this → keep original SPEAKER_XX label
SAMPLE_CHARS         = 3000  # chars taken from each section of transcript

_model = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.0,
    api_key=os.getenv("GROQ_API_KEY"),
)

# ─── PROMPT ────────────────────────────────────────────────────────────────────

_PROMPT = PromptTemplate(
    input_variables=["transcript"],
    template="""You are analyzing a meeting transcript with speaker labels like [SPEAKER_00], [SPEAKER_01] etc.

Your job is to identify the REAL NAME of each speaker using ONLY direct evidence from the transcript.

Valid evidence types (in order of reliability):
1. Self-introduction: "[SPEAKER_00]: Hi, I'm Roshan" → SPEAKER_00 = Roshan, confidence = 0.99
2. Roll call: "[SPEAKER_01]: I'm Neha" → SPEAKER_01 = Neha, confidence = 0.99
3. Direct address followed by that speaker responding:
   "[SPEAKER_00]: Good point Vikram, what do you think?"
   "[SPEAKER_01]: Thanks, I agree..." → Only valid if SPEAKER_01 responds immediately after being addressed

IMPORTANT RULES:
- "Good point Neha" does NOT mean the next speaker is Neha — someone else could be speaking
- Only assign a name if you have clear, direct evidence from the transcript
- If you are not sure, set name to "Unknown" and confidence to 0.0
- Never invent or guess names — say Unknown if unsure
- Confidence must reflect how certain you are based on evidence quality

TRANSCRIPT:
{transcript}

Return ONLY a valid JSON object, no explanation, no markdown.
Format:
{{
  "SPEAKER_00": {{"name": "Roshan", "confidence": 0.99, "evidence": "Hi I am Roshan"}},
  "SPEAKER_01": {{"name": "Unknown", "confidence": 0.0, "evidence": ""}}
}}

JSON:"""
)

_chain = _PROMPT | _model | StrOutputParser()


# ─── HELPERS ───────────────────────────────────────────────────────────────────

def _extract_speaker_labels(transcript: str) -> list[str]:
    """Extract all unique SPEAKER_XX labels from transcript."""
    return sorted(set(re.findall(r"SPEAKER_\d+", transcript)))


def _build_transcript_sample(transcript: str, sample_chars: int = SAMPLE_CHARS) -> str:
    """
    Build a representative sample from the transcript.

    WHY THREE SECTIONS:
        Introductions can happen anywhere — beginning, after late joiners,
        or mid-meeting. Taking only the first 3000 chars misses names
        introduced later. Sampling start + middle + end gives much better
        coverage without sending the entire transcript.

    Returns first + middle + last section joined with a separator.
    """
    total = len(transcript)

    if total <= sample_chars * 3:
        # Transcript is short enough — send the whole thing
        return transcript

    start  = transcript[:sample_chars]
    mid_st = max(0, total // 2 - sample_chars // 2)
    middle = transcript[mid_st: mid_st + sample_chars]
    end    = transcript[max(0, total - sample_chars):]

    return f"{start}\n\n[...]\n\n{middle}\n\n[...]\n\n{end}"


def _parse_mapping(raw: str, speaker_labels: list[str]) -> dict[str, str]:
    """
    Parse Groq's JSON response into a clean mapping dict.

    Applies confidence threshold — speakers below CONFIDENCE_THRESHOLD
    fall back to their original SPEAKER_XX label.

    Returns:
        dict like {"SPEAKER_00": "Roshan", "SPEAKER_01": "SPEAKER_01"}
        Unknown or low-confidence speakers keep their original label.
    """
    clean = re.sub(r"```(?:json)?|```", "", raw).strip()

    try:
        raw_mapping = json.loads(clean)
    except json.JSONDecodeError:
        print("[name_mapping] ⚠️  Could not parse Groq response — keeping original labels")
        return {label: label for label in speaker_labels}

    result = {}
    for label in speaker_labels:
        entry = raw_mapping.get(label, {})

        # Handle both old format {"SPEAKER_00": "name"} and new format with confidence
        if isinstance(entry, str):
            name       = entry.strip()
            confidence = 1.0 if (name and name.lower() != "unknown") else 0.0
            evidence   = ""
        elif isinstance(entry, dict):
            name       = entry.get("name", "Unknown").strip()
            confidence = float(entry.get("confidence", 0.0))
            evidence   = entry.get("evidence", "")
        else:
            name       = "Unknown"
            confidence = 0.0
            evidence   = ""

        # Keep original label if unknown or below confidence threshold
        if not name or name.lower() == "unknown" or confidence < CONFIDENCE_THRESHOLD:
            result[label] = label
            print(f"[name_mapping] {label} → kept as-is (name='{name}', confidence={confidence:.2f})")
        else:
            result[label] = name
            print(f"[name_mapping] {label} → '{name}' (confidence={confidence:.2f}, evidence='{evidence[:60]}')")

    return result


# ─── MAIN FUNCTION ─────────────────────────────────────────────────────────────

def map_speaker_names(transcript: str) -> dict[str, str]:
    """
    Detects real speaker names from a diarized transcript.

    KEY CHANGE: This function NO LONGER modifies the transcript text.
    Original SPEAKER_XX labels are preserved in the transcript.
    The mapping is returned for the caller to store as metadata.

    Why this is safer:
        If mapping is wrong, only metadata needs correction — not all chunks.
        Original diarization labels are always recoverable.

    Args:
        transcript: Full transcript text with [SPEAKER_XX] labels

    Returns:
        mapping dict like {"SPEAKER_00": "Roshan", "SPEAKER_01": "SPEAKER_01"}
        Unidentified or low-confidence speakers keep their SPEAKER_XX label.
    """
    speaker_labels = _extract_speaker_labels(transcript)

    if not speaker_labels:
        print("[name_mapping] No speaker labels found — returning empty mapping")
        return {}

    print(f"[name_mapping] Found {len(speaker_labels)} speakers: {speaker_labels}")
    print("[name_mapping] Asking Groq to identify names...")

    try:
        sample       = _build_transcript_sample(transcript)
        raw_response = _chain.invoke({"transcript": sample})
        mapping      = _parse_mapping(raw_response, speaker_labels)

        identified = {k: v for k, v in mapping.items() if v != k}
        unknown    = {k: v for k, v in mapping.items() if v == k}

        print(f"[name_mapping] Identified: {identified}")
        if unknown:
            print(f"[name_mapping] Unidentified: {list(unknown.keys())} — keeping original labels")

        return mapping

    except Exception as e:
        print(f"[name_mapping] ⚠️  Error: {e} — returning original labels")
        return {label: label for label in speaker_labels}