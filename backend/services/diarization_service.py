"""
diarization_service.py
----------------------
Uses pyannote.audio to detect WHO spoke WHEN in an audio file.

Output is a list of speaker turns:
    [
        {"speaker": "SPEAKER_00", "start": 0.0,  "end": 4.2},
        {"speaker": "SPEAKER_01", "start": 4.5,  "end": 9.1},
        ...
    ]
"""

import os
import subprocess
import torch
import soundfile as sf
from pathlib import Path
from pyannote.audio import Pipeline
from dotenv import load_dotenv

load_dotenv()

HF_TOKEN = os.getenv("HUGGINGFACE_TOKEN")

print("[diarization_service] Loading pyannote speaker diarization pipeline...")
diarization_pipeline = Pipeline.from_pretrained(
    "pyannote/speaker-diarization-3.1",
    token=HF_TOKEN
)
print("[diarization_service] Pipeline loaded ✅")


def _convert_to_wav(audio_path: str) -> str:
    """
    Convert audio to wav if it's a format soundfile can't read directly.
    Returns the path to the wav file (same location, .wav extension).
    """
    audio_path_obj = Path(audio_path)

    if audio_path_obj.suffix.lower() in [".m4a", ".mp3", ".ogg", ".webm", ".aac", ".flv"]:
        wav_path = str(audio_path_obj.with_suffix(".wav"))
        print(f"[diarization_service] Converting {audio_path_obj.suffix} → .wav ...")
        subprocess.run(
            ["ffmpeg", "-y", "-i", audio_path, wav_path],
            check=True,
            capture_output=True
        )
        print(f"[diarization_service] Conversion done ✅")
        return wav_path

    return audio_path  # already a compatible format (.wav, .flac)


def diarize_audio(audio_path: str) -> list[dict]:
    """
    Run speaker diarization on an audio file.
    Automatically converts non-wav formats before processing.

    Returns:
        List of dicts with keys: speaker, start, end
    """
    print(f"[diarization_service] Running diarization on {audio_path}...")

    wav_path = _convert_to_wav(audio_path)

    waveform, sample_rate = sf.read(wav_path, dtype="float32", always_2d=True)
    waveform = torch.tensor(waveform.T)  # shape: (channels, time)

    audio_input = {"waveform": waveform, "sample_rate": sample_rate}

    # FIX: diarization_pipeline() returns the Annotation object directly.
    # The old code did diarization_output.speaker_diarization which does not
    # exist and raises AttributeError at runtime.
    result = diarization_pipeline(audio_input)

    # Newer pyannote versions wrap output in DiarizeOutput
    # The actual Annotation is inside .speaker_diarization
    if hasattr(result, 'speaker_diarization'):
        annotation = result.speaker_diarization
    else:
        annotation = result  # older versions return Annotation directly

    turns = []
    for segment, _, speaker in annotation.itertracks(yield_label=True):
        turns.append({
            "speaker": speaker,
            "start":   round(segment.start, 2),
            "end":     round(segment.end,   2),
        })

    unique_speakers = len(set(t["speaker"] for t in turns))
    print(f"[diarization_service] Found {unique_speakers} speakers, {len(turns)} turns ✅")
    return turns


def get_speaker_for_segment(seg_start: float, seg_end: float, turns: list[dict]) -> str:
    """
    Given a Whisper segment's start and end time, return the speaker who
    spoke the most during that segment window.

    WHY THIS IS BETTER THAN get_speaker_at():
        get_speaker_at() only checks who was speaking at seg_start.
        But a Whisper segment can span multiple diarization turns:

        Whisper:  [====== seg start=4, end=8 ======]
        Diar 1:   [== SPEAKER_00 start=0, end=5 ==]   overlap = 1s
        Diar 2:      [===== SPEAKER_01 start=5, end=10 =====]  overlap = 3s

        get_speaker_at(4) → SPEAKER_00  ❌ (only 1s of speech)
        get_speaker_for_segment(4, 8) → SPEAKER_01  ✅ (3s of speech)

    Strategy:
        1. Calculate overlap duration between the Whisper segment and
           each diarization turn
        2. Accumulate total overlap time per speaker
        3. Return the speaker with the most overlap time
        4. Falls back to closest turn if no overlap found

    Args:
        seg_start : Whisper segment start time in seconds
        seg_end   : Whisper segment end time in seconds
        turns     : diarization output from diarize_audio()

    Returns:
        Speaker label string e.g. "SPEAKER_00"
    """
    overlap_per_speaker: dict[str, float] = {}

    for turn in turns:
        # Overlap = intersection of [seg_start, seg_end] and [turn_start, turn_end]
        overlap_start = max(seg_start, turn["start"])
        overlap_end   = min(seg_end,   turn["end"])
        overlap       = overlap_end - overlap_start

        if overlap > 0:
            speaker = turn["speaker"]
            overlap_per_speaker[speaker] = overlap_per_speaker.get(speaker, 0.0) + overlap

    if overlap_per_speaker:
        # Return speaker with the most overlap time in this segment
        return max(overlap_per_speaker, key=overlap_per_speaker.get)

    # Fallback: no overlap found — use closest turn by start time
    if turns:
        closest = min(turns, key=lambda t: abs(t["start"] - seg_start))
        return closest["speaker"]

    return "SPEAKER_00"


def get_speaker_at(timestamp: float, turns: list[dict]) -> str:
    """
    Legacy point-in-time lookup — kept for backward compatibility.
    Use get_speaker_for_segment() when both start and end are available,
    as it handles overlapping diarization turns more accurately.
    """
    for turn in turns:
        if turn["start"] <= timestamp <= turn["end"]:
            return turn["speaker"]

    if turns:
        closest = min(turns, key=lambda t: abs(t["start"] - timestamp))
        return closest["speaker"]

    return "SPEAKER_00"


if __name__ == "__main__":
    audio_path = str(
        Path(__file__).resolve().parent.parent.parent
        / "meetings" / "raw_audio" / "sample1.mp3"
    )

    turns = diarize_audio(audio_path)

    print("\n─── Speaker Turns ───────────────────────────────────")
    for t in turns[:10]:
        print(f"  {t['speaker']}  {t['start']}s → {t['end']}s")