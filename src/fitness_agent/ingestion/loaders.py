from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

_SUPPORTED_SUFFIXES = {".md", ".txt"}
_H1_RE = re.compile(r"^\s*#\s+(.+?)\s*$", re.MULTILINE)

# Subfolder name → a human-readable type tag we store as metadata.
_TYPE_BY_FOLDER = {
    "articles": "article",
    "papers": "paper",
    "transcripts": "transcript",
}


@dataclass(frozen=True)
class RawDoc:
    """A single wiki file, loaded but not yet chunked."""

    source: str  # relative path from the wiki root, e.g. "articles/foo.md"
    title: str
    type: str  # "article" | "paper" | "transcript" | "note"
    text: str


def _infer_type(relative: Path) -> str:
    """Pick a type tag based on the top-level folder under data/wiki/."""
    if relative.parts:
        return _TYPE_BY_FOLDER.get(relative.parts[0], "note")
    return "note"


def _infer_title(path: Path, text: str) -> str:
    """First ``# heading`` in the file, else the filename without extension."""
    if path.suffix.lower() == ".md":
        m = _H1_RE.search(text)
        if m:
            return m.group(1).strip()
    return path.stem.replace("-", " ").replace("_", " ").strip() or path.name


def load_wiki(root: Path) -> Iterator[RawDoc]:
    """Walk ``root`` recursively and yield one :class:`RawDoc` per supported file.

    Files with unsupported suffixes are skipped. Empty files are skipped.
    """
    if not root.exists():
        return
    if not root.is_dir():
        raise ValueError(f"Wiki root is not a directory: {root}")

    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() not in _SUPPORTED_SUFFIXES:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            # Skip binaries that happen to have .txt extension.
            continue
        if not text.strip():
            continue

        relative = path.relative_to(root)
        yield RawDoc(
            source=str(relative),
            title=_infer_title(path, text),
            type=_infer_type(relative),
            text=text,
        )
