"""
transcription_service.py
------------------------
Transcribes audio using Groq Whisper large-v3 AND labels each segment
with the speaker who was talking (from pyannote diarization).

Groq Whisper and diarization run IN PARALLEL via ThreadPoolExecutor.
"""

import os
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

from groq import Groq
from dotenv import load_dotenv

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from utils.transcript_cleaner import clean_transcript, clean_segments
from services.diarization_service import diarize_audio, get_speaker_for_segment

# ── Load env + Groq client ────────────────────────────────────────────────────
load_dotenv()

groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
print("[transcription_service] Groq Whisper large-v3 ready ✅")


# ── Worker functions ───────────────────────────────────────────────────────────

def _run_whisper(audio_path: str) -> dict:
    """Transcribe audio using Groq Whisper large-v3."""
    print("[transcription_service] Groq Whisper started...")

    with open(audio_path, "rb") as audio_file:
        response = groq_client.audio.transcriptions.create(
            model="whisper-large-v3",
            file=audio_file,
            response_format="verbose_json",  # returns segments with timestamps
            language="en",
        )

    print("[transcription_service] Groq Whisper done ✅")

    # Normalize to same dict format as old local Whisper output
    segments = []
    for seg in response.segments:
        segments.append({
        "start": seg["start"],
        "end":   seg["end"],
        "text":  seg["text"].strip(),
    })

    return {
        "text":     response.text,
        "segments": segments,
    }


def _run_diarization(audio_path: str) -> list:
    """Run pyannote diarization and return speaker turns."""
    print("[transcription_service] Diarization started...")
    turns = diarize_audio(audio_path)
    print("[transcription_service] Diarization done ✅")
    return turns


# ── Main function ──────────────────────────────────────────────────────────────

def transcribe_audio(audio_path: str):
    whisper_result = None
    turns          = None

    # Run Groq Whisper + Diarization in parallel
    with ThreadPoolExecutor(max_workers=2) as executor:
        future_whisper     = executor.submit(_run_whisper,     audio_path)
        future_diarization = executor.submit(_run_diarization, audio_path)

        for future in as_completed([future_whisper, future_diarization]):
            if future is future_whisper:
                try:
                    whisper_result = future.result()
                except Exception as e:
                    print(f"[transcription_service] Groq Whisper failed: {e}")
                    raise
            else:
                try:
                    turns = future.result()
                except Exception as e:
                    print(f"[transcription_service] Diarization failed (continuing without speakers): {e}")
                    turns = None

    # Parse Whisper output
    raw_text   = whisper_result["text"]
    clean_text = clean_transcript(raw_text)

    segments = []
    for seg in whisper_result["segments"]:
        segments.append({
            "start":   round(seg["start"], 2),
            "end":     round(seg["end"],   2),
            "text":    seg["text"].strip(),
            "speaker": "SPEAKER_00",
        })

    segments = clean_segments(segments)

    # Assign speakers from diarization using overlap-based assignment.
    # get_speaker_for_segment() calculates how much each speaker overlaps
    # with the Whisper segment window and picks the majority speaker.
    # This is more accurate than point-in-time lookup (get_speaker_at)
    # when a segment spans two diarization turns.
    if turns:
        for seg in segments:
            seg["speaker"] = get_speaker_for_segment(seg["start"], seg["end"], turns)
        print("[transcription_service] Speaker labels assigned ✅")

    # Build speaker-labeled transcript text
    labeled_lines = []
    prev_speaker  = None

    for seg in segments:
        speaker = seg.get("speaker", "SPEAKER_00")
        if speaker != prev_speaker:
            labeled_lines.append(f"\n[{speaker}]: {seg['text']}")
            prev_speaker = speaker
        else:
            labeled_lines.append(seg["text"])

    transcript_text = " ".join(labeled_lines).strip()

    return transcript_text, segments