"""One-shot wiki indexer.

Reads every supported file under ``data/wiki/``, chunks it, embeds the chunks
via Workers AI, and upserts the resulting vectors into Cloudflare Vectorize.

Re-running is safe: chunk ids are deterministic (``sha256`` of
``"{source}:{chunk_idx}"``), so repeat runs update in place rather than
duplicating. The real work lives in
``fitness_agent.ingestion.indexer`` — this script just walks ``data/wiki/``
and hands the chunks off to it.

Usage:

    python -m scripts.index_wiki
    python -m scripts.index_wiki --dry-run   # no network calls, just counts
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Make the project root importable when running as a module from the repo.
_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))

from fitness_agent.config import load_config  # noqa: E402
from fitness_agent.ingestion.chunker import chunk_text  # noqa: E402
from fitness_agent.ingestion.indexer import index_documents  # noqa: E402
from fitness_agent.ingestion.loaders import load_wiki  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Index data/wiki into Vectorize.")
    parser.add_argument(
        "--wiki-root",
        type=Path,
        default=_REPO_ROOT / "data" / "wiki",
        help="Path to the wiki root (default: data/wiki/).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Load and chunk only; don't embed or upsert.",
    )
    args = parser.parse_args()

    cfg = load_config()
    print(f"wiki root:       {args.wiki_root}")
    print(f"vectorize index: {cfg.vectorize_index}")
    print(f"embedding model: {cfg.embedding_model}")
    print()

    docs = list(load_wiki(args.wiki_root))
    if not docs:
        print("No supported files found in wiki root. Nothing to do.")
        return 0

    # Build the (source, chunks, base_metadata) tuples lazily; index_documents
    # iterates and calls the progress callback per doc.
    def _gen():
        for doc in docs:
            chunks = chunk_text(doc.text)
            base_md = {
                "source": doc.source,
                "title": doc.title,
                "type": doc.type,
            }
            yield doc.source, chunks, base_md

    def _progress(source: str, n_chunks: int) -> None:
        # Find the doc object to print its type; cheap since docs is small.
        doc_type = next((d.type for d in docs if d.source == source), "note")
        print(f"  {doc_type:10s} {source}  ({n_chunks} chunks)")

    report = index_documents(_gen(), cfg, dry_run=args.dry_run, on_doc=_progress)

    for skipped in report.skipped:
        print(f"  skip (empty): {skipped}")

    print()
    print(f"docs processed: {report.docs_processed}")
    print(f"chunks total:   {report.chunks_total}")
    if args.dry_run:
        print("(dry run — nothing embedded or upserted)")
    else:
        print(f"vectors upserted: {report.vectors_upserted}")
        print()
        print(
            "Vectorize upserts are asynchronous. New/updated vectors typically"
            " become queryable within ~10-30 seconds."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
