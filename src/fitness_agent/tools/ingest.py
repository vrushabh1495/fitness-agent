from __future__ import annotations

import datetime as _dt
import re
import urllib.parse
from pathlib import Path
from typing import Annotated

import httpx
import trafilatura
from langchain_core.tools import tool

from ..config import Config, load_config
from ..ingestion.chunker import chunk_text
from ..ingestion.indexer import index_document

# Accept both watch URLs and short youtu.be links.
_YT_HOSTS = {"www.youtube.com", "youtube.com", "m.youtube.com", "music.youtube.com"}
_YT_SHORT_HOSTS = {"youtu.be"}
_YT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")


# ---------------------------------------------------------------------------
# Source classification + extraction
# ---------------------------------------------------------------------------


def _extract_youtube_id(url: str) -> str | None:
    """Return the 11-char YouTube video id, or None if the URL isn't YouTube."""
    try:
        parts = urllib.parse.urlparse(url)
    except Exception:
        return None
    host = (parts.hostname or "").lower()
    if host in _YT_SHORT_HOSTS:
        # youtu.be/VIDEOID
        vid = parts.path.lstrip("/")
        return vid if _YT_ID_RE.match(vid) else None
    if host in _YT_HOSTS:
        qs = urllib.parse.parse_qs(parts.query)
        vids = qs.get("v") or []
        if vids and _YT_ID_RE.match(vids[0]):
            return vids[0]
    return None


def _fetch_youtube_transcript(video_id: str) -> tuple[str, str]:
    """Return ``(title, joined_text)`` for a YouTube video.

    Title detection via the oEmbed endpoint is best-effort; if it fails we
    fall back to the video id.
    """
    # youtube-transcript-api 1.x: instantiate then fetch().
    from youtube_transcript_api import YouTubeTranscriptApi

    api = YouTubeTranscriptApi()
    fetched = api.fetch(video_id)
    # `fetched` is iterable of snippets; each has .text
    parts: list[str] = []
    for snippet in fetched:
        text = getattr(snippet, "text", None)
        if isinstance(text, str) and text.strip():
            parts.append(text.strip())
    joined = " ".join(parts)

    title = video_id
    try:
        resp = httpx.get(
            "https://www.youtube.com/oembed",
            params={
                "url": f"https://www.youtube.com/watch?v={video_id}",
                "format": "json",
            },
            timeout=10.0,
        )
        if resp.status_code == 200:
            data = resp.json()
            t = data.get("title")
            if isinstance(t, str) and t.strip():
                title = t.strip()
    except Exception:
        pass  # leave title as video_id

    return title, joined


def _fetch_web_article(url: str) -> tuple[str, str]:
    """Download ``url`` and return ``(title, main_text)``.

    Uses ``trafilatura`` for both fetch and extraction — it's the single
    most reliable article-extractor I've found for personal use.
    """
    # trafilatura.fetch_url returns the raw HTML or None on failure.
    html = trafilatura.fetch_url(url)
    if not html:
        raise RuntimeError(f"could not download {url!r}")

    text = trafilatura.extract(html, include_comments=False, include_tables=False) or ""
    if not text.strip():
        raise RuntimeError(f"no article text extracted from {url!r}")

    title = url  # fallback
    try:
        meta = trafilatura.extract_metadata(html)
        if meta and meta.title:
            title = str(meta.title).strip() or title
    except Exception:
        pass

    return title, text.strip()


def _read_local_file(path_input: Path) -> tuple[str, str, str]:
    """Read a local ``.md`` / ``.txt`` under ``data/wiki/``.

    Accepts either:

    * A path relative to the wiki root (e.g. ``"articles/new-note.md"``).
    * An absolute path that resolves inside the wiki root.

    Returns ``(source_label, title, text)``. Refuses anything outside
    ``data/wiki/`` — we don't want the model slurping arbitrary disk paths.
    """
    # The wiki root is ``<project_root>/data/wiki``. Derive it from config's
    # checkpoint_db_path (which is <project_root>/data/checkpoints.db).
    cfg = load_config()
    wiki_root = (cfg.checkpoint_db_path.parent / "wiki").resolve()

    # Try: (1) input as-is, (2) input relative to wiki root.
    candidates = [path_input.expanduser()]
    if not path_input.is_absolute():
        candidates.append(wiki_root / path_input)

    resolved: Path | None = None
    for p in candidates:
        try:
            r = p.resolve()
        except Exception:
            continue
        if r.exists() and r.is_file():
            resolved = r
            break

    if resolved is None:
        raise RuntimeError(
            f"file not found: {path_input} (looked relative to {wiki_root})"
        )

    try:
        rel = resolved.relative_to(wiki_root)
    except ValueError:
        raise RuntimeError(
            f"refusing to ingest outside data/wiki/ (got {resolved})"
        )
    if resolved.suffix.lower() not in {".md", ".txt"}:
        raise RuntimeError(f"unsupported file type: {resolved.suffix!r}")
    text = resolved.read_text(encoding="utf-8").strip()
    if not text:
        raise RuntimeError(f"file is empty: {resolved}")
    title = resolved.stem.replace("-", " ").replace("_", " ") or resolved.name
    return str(rel), title, text


# ---------------------------------------------------------------------------
# The tool itself
# ---------------------------------------------------------------------------


@tool
def ingest_content(
    source: Annotated[
        str,
        "A YouTube URL, a web article URL (http/https), or a local file path "
        "under data/wiki/ (e.g. 'articles/new-note.md').",
    ],
) -> str:
    """Add a new source to the user's fitness wiki.

    Fetches content from ``source``, chunks it, embeds the chunks, and
    upserts them into the Vectorize index. Use when the user asks to
    "ingest", "index", "add to my wiki", "save this article", etc.

    Note: Vectorize is eventually consistent — newly ingested chunks
    typically become searchable within 10-30 seconds, not immediately.
    """
    src = (source or "").strip()
    if not src:
        return "error: empty source."

    cfg = load_config()
    source_type: str  # for metadata

    try:
        if src.lower().startswith(("http://", "https://")):
            yid = _extract_youtube_id(src)
            if yid is not None:
                source_type = "transcript"
                title, text = _fetch_youtube_transcript(yid)
                # Normalise the source label to the canonical watch URL.
                src_label = f"https://www.youtube.com/watch?v={yid}"
            else:
                source_type = "article"
                title, text = _fetch_web_article(src)
                src_label = src
        else:
            source_type = "note"
            src_label, title, text = _read_local_file(Path(src))
    except Exception as exc:
        return f"error: {exc}"

    size = len(text.encode("utf-8"))
    if size > cfg.ingest_max_bytes:
        return (
            f"error: content is {size} bytes, over the INGEST_MAX_BYTES "
            f"limit of {cfg.ingest_max_bytes}. Increase the limit in .env "
            f"if you really want to ingest something this large."
        )

    chunks = chunk_text(text)
    if not chunks:
        return "error: nothing to index after chunking (empty content?)."

    base_md = {
        "source": src_label,
        "title": title,
        "type": source_type,
        "ingested_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
    }

    try:
        n_chunks, n_vectors = index_document(
            src_label, chunks, base_md, cfg
        )
    except Exception as exc:
        return f"error: indexing failed ({exc})"

    return (
        f"ingested {n_vectors} chunk(s) from {title!r} "
        f"(source: {src_label}). Vectorize is eventually consistent; "
        f"new content becomes searchable in ~10-30s."
    )
