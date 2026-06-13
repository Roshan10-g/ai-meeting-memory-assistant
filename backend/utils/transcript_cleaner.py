import re

# Filler words that add no meaning
FILLER_WORDS = [
    r'\buh\b', r'\bum\b', r'\bhmm\b', r'\byou know\b',
    r'\blike\b(?=\s)', r'\bbasically\b', r'\bactually\b(?=\s*,)',
    r'\bright\?\s*', r'\bokay so\b', r'\bso yeah\b'
]


def clean_transcript(text: str, verbose: bool = False) -> str:
    """
    Cleans a transcript string.
    - Removes filler words
    - Fixes extra spaces/newlines
    - Normalizes punctuation

    Args:
        text    : raw transcript string
        verbose : if True, prints what was removed (default False to avoid
                  log spam when called per-segment)
    """
    original = text

    # Step 1 — Remove filler words (case insensitive)
    for pattern in FILLER_WORDS:
        text = re.sub(pattern, '', text, flags=re.IGNORECASE)

    # Step 2 — Fix multiple spaces
    text = re.sub(r' +', ' ', text)

    # Step 3 — Fix multiple newlines
    text = re.sub(r'\n+', '\n', text)

    # Step 4 — Strip leading/trailing whitespace per line
    lines = [line.strip() for line in text.splitlines()]
    text = '\n'.join(line for line in lines if line)

    # FIX: only print when verbose=True — previously printed on every segment
    #      call which produced hundreds of log lines for a single meeting upload.
    if verbose:
        if text.strip() == original.strip():
            print("[transcript_cleaner] Already clean. No changes made.")
        else:
            removed = len(original) - len(text)
            print(f"[transcript_cleaner] Cleaned. Removed ~{removed} characters of noise.")

    return text.strip()


def clean_segments(segments: list) -> list:
    """
    Cleans each segment's text individually.
    Preserves ALL keys on the segment dict (including speaker, start, end).

    FIX: old version only kept start/end/text — silently dropped the
         'speaker' key if it was already set before cleaning was called.
    """
    cleaned = []
    for seg in segments:
        cleaned.append({
            **seg,                                      # preserve all keys (speaker, start, end, etc.)
            "text": clean_transcript(seg["text"])       # overwrite only the text
        })
    return cleaned


if __name__ == "__main__":
    sample = """
    uh okay so authentication um you know we decided to use JWT right?
    basically it scales better like session auth does not scale right?
    hmm so yeah ChromaDB was finalized for vector storage.
    """

    print("--- BEFORE ---")
    print(sample)

    result = clean_transcript(sample, verbose=True)

    print("--- AFTER ---")
    print(result)