from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Iterable

from ..config import Config, load_config
from ..llm import embed
from ..vectorize import Vector, upsert

# Vectorize caps each metadata field at 10 KiB. We store each chunk's text
# in metadata so retrieval can return it; truncate to stay well under.
MAX_METADATA_TEXT_BYTES = 9_000


def chunk_id(source: str, idx: int) -> str:
    """Deterministic id so re-indexing updates in place, not duplicates."""
    h = hashlib.sha256(f"{source}:{idx}".encode("utf-8")).hexdigest()
    return h[:32]


def truncate_utf8(s: str, max_bytes: int = MAX_METADATA_TEXT_BYTES) -> str:
    """Truncate ``s`` so its UTF-8 encoding fits in ``max_bytes``."""
    data = s.encode("utf-8")
    if len(data) <= max_bytes:
        return s
    return data[:max_bytes].decode("utf-8", errors="ignore")


def build_vectors(
    source: str,
    chunks: list[str],
    embeddings: list[list[float]],
    base_metadata: dict,
) -> list[Vector]:
    """Pair each chunk text with its embedding and shape into Vectorize rows.

    ``base_metadata`` is merged into each chunk's metadata (source, title,
    type, etc.). We stamp ``chunk_idx`` and ``text`` per chunk.
    """
    if len(chunks) != len(embeddings):
        raise ValueError(
            f"chunks ({len(chunks)}) and embeddings ({len(embeddings)}) length mismatch"
        )
    vectors: list[Vector] = []
    for idx, (chunk, vec) in enumerate(zip(chunks, embeddings)):
        md = dict(base_metadata)
        md["chunk_idx"] = idx
        md["text"] = truncate_utf8(chunk)
        vectors.append(Vector(id=chunk_id(source, idx), values=vec, metadata=md))
    return vectors


@dataclass
class IndexReport:
    """Summary of an :func:`index_document` / :func:`index_documents` call."""

    docs_processed: int = 0
    chunks_total: int = 0
    vectors_upserted: int = 0
    skipped: list[str] = field(default_factory=list)  # sources skipped (empty / error)


def index_document(
    source: str,
    chunks: list[str],
    base_metadata: dict,
    cfg: Config | None = None,
    *,
    dry_run: bool = False,
) -> tuple[int, int]:
    """Embed + upsert one document.

    Returns ``(n_chunks, n_vectors_upserted)``. When ``dry_run`` is True,
    only the chunk count is returned (no network calls).
    """
    cfg = cfg or load_config()
    if not chunks:
        return 0, 0
    if dry_run:
        return len(chunks), 0

    embeddings = embed(chunks, config=cfg)
    vectors = build_vectors(source, chunks, embeddings, base_metadata)
    result = upsert(vectors, config=cfg)
    return len(chunks), result.get("count", 0)


def index_documents(
    docs: Iterable[tuple[str, list[str], dict]],
    cfg: Config | None = None,
    *,
    dry_run: bool = False,
    on_doc: callable = None,  # type: ignore[valid-type]
) -> IndexReport:
    """Batch-index an iterable of ``(source, chunks, base_metadata)`` tuples.

    ``on_doc`` is an optional callback called as ``on_doc(source, n_chunks)``
    for each document — use it to print progress from the caller.
    """
    cfg = cfg or load_config()
    report = IndexReport()
    for source, chunks, base_md in docs:
        if not chunks:
            report.skipped.append(source)
            continue
        if on_doc is not None:
            on_doc(source, len(chunks))
        n_chunks, n_vectors = index_document(
            source, chunks, base_md, cfg, dry_run=dry_run
        )
        report.docs_processed += 1
        report.chunks_total += n_chunks
        report.vectors_upserted += n_vectors
    return report
