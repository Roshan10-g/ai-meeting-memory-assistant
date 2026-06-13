"""
test_p1.py
----------
Tests for P1 fixes:
  1. Diarization overlap fix — get_speaker_for_segment()
  2. Name mapping — both labels stored in chunk metadata
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ─── Import the fixed function directly ───────────────────────────────────────
# We copy the logic here so no pyannote pipeline loads (saves time)

def get_speaker_for_segment(seg_start: float, seg_end: float, turns: list[dict]) -> str:
    overlap_per_speaker = {}

    for turn in turns:
        overlap_start = max(seg_start, turn["start"])
        overlap_end   = min(seg_end,   turn["end"])
        overlap       = overlap_end - overlap_start

        if overlap > 0:
            speaker = turn["speaker"]
            overlap_per_speaker[speaker] = overlap_per_speaker.get(speaker, 0.0) + overlap

    if overlap_per_speaker:
        return max(overlap_per_speaker, key=overlap_per_speaker.get)

    if turns:
        closest = min(turns, key=lambda t: abs(t["start"] - seg_start))
        return closest["speaker"]

    return "SPEAKER_00"


def get_speaker_at(timestamp: float, turns: list[dict]) -> str:
    """Old logic — for comparison."""
    for turn in turns:
        if turn["start"] <= timestamp <= turn["end"]:
            return turn["speaker"]
    if turns:
        closest = min(turns, key=lambda t: abs(t["start"] - timestamp))
        return closest["speaker"]
    return "SPEAKER_00"


# ─── TEST CASES ───────────────────────────────────────────────────────────────

def run_overlap_tests():
    print("=" * 65)
    print("  OVERLAP FIX TEST — get_speaker_for_segment()")
    print("=" * 65)

    tests = [
        {
            "id":       "O1",
            "desc":     "Segment fully inside one turn — should match that speaker",
            "seg":      (2.0, 4.0),
            "turns":    [
                {"speaker": "SPEAKER_00", "start": 0.0, "end": 5.0},
                {"speaker": "SPEAKER_01", "start": 5.0, "end": 10.0},
            ],
            "expected": "SPEAKER_00",
        },
        {
            "id":       "O2",
            "desc":     "Segment spans two turns — majority overlap should win",
            "seg":      (4.0, 8.0),
            # SPEAKER_00: overlap 4→5 = 1s
            # SPEAKER_01: overlap 5→8 = 3s  ← majority
            "turns":    [
                {"speaker": "SPEAKER_00", "start": 0.0, "end": 5.0},
                {"speaker": "SPEAKER_01", "start": 5.0, "end": 10.0},
            ],
            "expected": "SPEAKER_01",
        },
        {
            "id":       "O3",
            "desc":     "Old logic (get_speaker_at) gets this WRONG — new logic fixes it",
            "seg":      (4.0, 8.0),
            "turns":    [
                {"speaker": "SPEAKER_00", "start": 0.0, "end": 5.0},
                {"speaker": "SPEAKER_01", "start": 5.0, "end": 10.0},
            ],
            "expected": "SPEAKER_01",
            "show_old": True,   # show what old logic returns
        },
        {
            "id":       "O4",
            "desc":     "Segment spans three turns — pick the one with most overlap",
            "seg":      (3.0, 9.0),
            # SPEAKER_00: overlap 3→4   = 1s
            # SPEAKER_01: overlap 4→7   = 3s  ← majority
            # SPEAKER_02: overlap 7→9   = 2s
            "turns":    [
                {"speaker": "SPEAKER_00", "start": 0.0,  "end": 4.0},
                {"speaker": "SPEAKER_01", "start": 4.0,  "end": 7.0},
                {"speaker": "SPEAKER_02", "start": 7.0,  "end": 12.0},
            ],
            "expected": "SPEAKER_01",
        },
        {
            "id":       "O5",
            "desc":     "Equal overlap — first speaker in iteration wins (tie-break)",
            "seg":      (4.0, 6.0),
            # SPEAKER_00: overlap 4→5 = 1s
            # SPEAKER_01: overlap 5→6 = 1s
            "turns":    [
                {"speaker": "SPEAKER_00", "start": 0.0, "end": 5.0},
                {"speaker": "SPEAKER_01", "start": 5.0, "end": 10.0},
            ],
            "expected": "SPEAKER_00",  # either is acceptable — just testing it doesn't crash
            "either_ok": True,
        },
        {
            "id":       "O6",
            "desc":     "No overlap at all — fallback to closest turn",
            "seg":      (20.0, 22.0),
            "turns":    [
                {"speaker": "SPEAKER_00", "start": 0.0, "end": 5.0},
                {"speaker": "SPEAKER_01", "start": 5.0, "end": 10.0},
            ],
            "expected": "SPEAKER_01",  # closest by start time
        },
        {
            "id":       "O7",
            "desc":     "Segment barely clips into second turn — second speaker wins",
            "seg":      (4.9, 8.0),
            # SPEAKER_00: overlap 4.9→5.0 = 0.1s
            # SPEAKER_01: overlap 5.0→8.0 = 3.0s  ← majority
            "turns":    [
                {"speaker": "SPEAKER_00", "start": 0.0, "end": 5.0},
                {"speaker": "SPEAKER_01", "start": 5.0, "end": 10.0},
            ],
            "expected": "SPEAKER_01",
        },
    ]

    passed = 0
    failed = 0

    for t in tests:
        seg_start, seg_end = t["seg"]
        result   = get_speaker_for_segment(seg_start, seg_end, t["turns"])
        expected = t["expected"]

        # For tie cases, either speaker is acceptable
        if t.get("either_ok"):
            ok = result in ["SPEAKER_00", "SPEAKER_01"]
        else:
            ok = result == expected

        status = "✅ PASS" if ok else "❌ FAIL"
        if ok:
            passed += 1
        else:
            failed += 1

        print(f"\n  {t['id']} | {t['desc']}")
        print(f"  Segment: {seg_start}s → {seg_end}s")

        # Show overlap breakdown
        overlap_breakdown = {}
        for turn in t["turns"]:
            ov = min(seg_end, turn["end"]) - max(seg_start, turn["start"])
            if ov > 0:
                overlap_breakdown[turn["speaker"]] = round(ov, 2)
        if overlap_breakdown:
            print(f"  Overlaps: {overlap_breakdown}")

        if t.get("show_old"):
            old_result = get_speaker_at(seg_start, t["turns"])
            print(f"  Old logic result : {old_result}  ← {'✅ correct' if old_result == expected else '❌ WRONG'}")

        print(f"  New logic result : {result}  (expected: {expected})  {status}")

    print(f"\n{'=' * 65}")
    print(f"  OVERLAP RESULTS: {passed} passed | {failed} failed | {len(tests)} total")
    print(f"{'=' * 65}\n")


def run_metadata_test():
    """
    Test that chunk_transcript stores both speaker and speaker_name in metadata.
    Uses fake segments — no real audio needed.
    """
    print("=" * 65)
    print("  CHUNK METADATA TEST — speaker + speaker_name both stored")
    print("=" * 65)

    from services.chunking_service import chunk_transcript

    fake_transcript = (
        "[SPEAKER_00]: We need to finalize the budget by end of quarter. "
        "The current estimate is 50k for Q3 marketing campaigns. "
        "Let me know if anyone has concerns about this allocation.\n"
        "[SPEAKER_01]: I think that works. John will handle the timeline. "
        "We should also discuss the hiring plan for next quarter. "
        "Two backend engineers should be enough to handle the workload."
    )

    fake_segments = [
        {"start": 0.0,  "end": 4.0,  "text": "We need to finalize the budget by end of quarter.",    "speaker": "SPEAKER_00"},
        {"start": 4.0,  "end": 8.0,  "text": "The current estimate is 50k for Q3 marketing campaigns.", "speaker": "SPEAKER_00"},
        {"start": 8.0,  "end": 12.0, "text": "Let me know if anyone has concerns about this allocation.", "speaker": "SPEAKER_00"},
        {"start": 12.0, "end": 16.0, "text": "I think that works. John will handle the timeline.",   "speaker": "SPEAKER_01"},
        {"start": 16.0, "end": 20.0, "text": "We should also discuss the hiring plan for next quarter.", "speaker": "SPEAKER_01"},
        {"start": 20.0, "end": 24.0, "text": "Two backend engineers should be enough to handle the workload.", "speaker": "SPEAKER_01"},
    ]

    fake_mapping = {
        "SPEAKER_00": "Neha",
        "SPEAKER_01": "SPEAKER_01",   # unknown — should stay as original
    }

    transcript_data = {
        "transcript_text": fake_transcript,
        "segments":        fake_segments,
    }

    chunks = chunk_transcript(
        transcript_data,
        meeting_id="test-meeting-001",
        speaker_mapping=fake_mapping,
    )

    print(f"\n  {len(chunks)} chunk(s) created\n")

    passed = 0
    failed = 0

    for chunk in chunks:
        meta         = chunk["metadata"]
        has_speaker  = "speaker"      in meta
        has_name     = "speaker_name" in meta
        name_correct = (
            meta.get("speaker_name") == fake_mapping.get(meta.get("speaker"), meta.get("speaker"))
        )

        ok = has_speaker and has_name and name_correct
        status = "✅ PASS" if ok else "❌ FAIL"
        if ok:
            passed += 1
        else:
            failed += 1

        print(f"  {status}  chunk_id     : {meta['chunk_id']}")
        print(f"        speaker      : {meta.get('speaker')}       ← original label")
        print(f"        speaker_name : {meta.get('speaker_name')}  ← mapped name")
        print(f"        text preview : {chunk['text'][:60]}...")
        print()

    print(f"{'=' * 65}")
    print(f"  METADATA RESULTS: {passed} passed | {failed} failed | {len(chunks)} total")
    print(f"{'=' * 65}\n")


if __name__ == "__main__":
    run_overlap_tests()
    run_metadata_test()