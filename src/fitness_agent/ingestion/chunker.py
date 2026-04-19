from __future__ import annotations


def chunk_text(
    text: str,
    max_words: int = 350,
    overlap_words: int = 40,
) -> list[str]:
    """Split ``text`` into overlapping word-windows of up to ``max_words``.

    Returns an empty list if ``text`` is blank. Guarantees every returned
    chunk is non-empty and that consecutive chunks share ``overlap_words``
    of prefix/suffix to keep retrieval robust across chunk boundaries.
    """
    if max_words <= 0:
        raise ValueError("max_words must be positive")
    if overlap_words < 0 or overlap_words >= max_words:
        raise ValueError("overlap_words must be in [0, max_words)")

    words = text.split()
    if not words:
        return []

    step = max_words - overlap_words
    chunks: list[str] = []
    start = 0
    while start < len(words):
        end = min(start + max_words, len(words))
        chunk = " ".join(words[start:end]).strip()
        if chunk:
            chunks.append(chunk)
        if end == len(words):
            break
        start += step

    return chunks
