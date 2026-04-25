from __future__ import annotations


def chunk_text(text: str, chunk_size: int = 700, overlap: int = 120) -> list[str]:
    normalized = " ".join(text.split())
    if not normalized:
        return []

    chunks: list[str] = []
    start = 0
    text_length = len(normalized)

    while start < text_length:
        end = min(start + chunk_size, text_length)
        chunks.append(normalized[start:end])
        if end == text_length:
            break
        start = max(end - overlap, 0)

    return chunks
