"""Deterministic, dependency-free text chunking.

Deliberately simple: splits on paragraph / sentence boundaries with a
target size and overlap. This avoids pulling in a heavy NLP dep at
ingest time; chunking quality is a product choice, not a tech one.
"""

from __future__ import annotations

import re

_PARAGRAPH_SPLIT = re.compile(r"\n\s*\n")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def _split_units(text: str) -> list[str]:
    """Split text into paragraphs, further broken to sentences."""
    units: list[str] = []
    for paragraph in _PARAGRAPH_SPLIT.split(text.strip()):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        for sentence in _SENTENCE_SPLIT.split(paragraph):
            sentence = sentence.strip()
            if sentence:
                units.append(sentence)
    return units


def chunk_text(text: str, *, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Greedy-pack sentences into chunks of ~chunk_size characters.

    chunk_overlap controls how many trailing characters of the previous
    chunk are prepended to the next — preserves context across splits.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be in [0, chunk_size)")

    units = _split_units(text)
    if not units:
        return []

    chunks: list[str] = []
    buf: list[str] = []
    size = 0

    for unit in units:
        unit_len = len(unit) + 1  # +1 for the joining space
        if size + unit_len > chunk_size and buf:
            chunk = " ".join(buf).strip()
            chunks.append(chunk)
            # Build overlap tail for the next chunk.
            if chunk_overlap:
                tail = chunk[-chunk_overlap:]
                buf = [tail]
                size = len(tail)
            else:
                buf = []
                size = 0
        buf.append(unit)
        size += unit_len

    if buf:
        chunks.append(" ".join(buf).strip())

    return chunks
