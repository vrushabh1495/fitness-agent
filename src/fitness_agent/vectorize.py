"""Thin Cloudflare Vectorize REST client.

Stage 3 uses three operations:

* ``upsert(vectors)``       — insert or replace by id.
* ``query(vector, top_k)``  — cosine-similarity search, returns matches with
  score and metadata.
* ``delete_by_ids(ids)``    — remove vectors by id (useful for reindexing).

Key Vectorize quirk we handle: the ``/upsert`` endpoint takes a **NDJSON**
(newline-delimited JSON) body, *not* a JSON array. Each line is one vector
object: ``{"id": "...", "values": [...], "metadata": {...}}``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Iterable

import httpx

from .config import Config, load_config

_http = httpx.Client(timeout=60.0)

# Vectorize allows up to 1000 vectors per upsert. We pick well below that.
_UPSERT_BATCH_SIZE = 500


class VectorizeError(RuntimeError):
    """Raised when Vectorize returns an error or unexpected payload."""


@dataclass(frozen=True)
class Vector:
    """One vector to upsert into a Vectorize index."""

    id: str
    values: list[float]
    metadata: dict[str, Any]

    def to_ndjson_line(self) -> str:
        return json.dumps(
            {"id": self.id, "values": self.values, "metadata": self.metadata},
            separators=(",", ":"),
        )


@dataclass(frozen=True)
class Match:
    """One result from a Vectorize /query call."""

    id: str
    score: float
    metadata: dict[str, Any]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _auth_headers(cfg: Config, content_type: str = "application/json") -> dict[str, str]:
    return {
        "Authorization": f"Bearer {cfg.cf_api_token}",
        "Content-Type": content_type,
    }


def _unwrap(response: httpx.Response) -> dict[str, Any]:
    """Validate a Vectorize response and return its ``result`` field."""
    if response.status_code >= 400:
        raise VectorizeError(
            f"Vectorize HTTP {response.status_code}: {response.text}"
        )
    try:
        data = response.json()
    except ValueError as exc:
        raise VectorizeError(
            f"Vectorize returned non-JSON body: {response.text!r}"
        ) from exc
    if not data.get("success", False):
        raise VectorizeError(f"Vectorize call failed: {data.get('errors')}")
    return data.get("result") or {}


# ---------------------------------------------------------------------------
# Public operations
# ---------------------------------------------------------------------------


def upsert(vectors: Iterable[Vector], config: Config | None = None) -> dict[str, Any]:
    """Insert or replace ``vectors`` in the configured index.

    Automatically batches to stay under Vectorize's per-request limit.
    Returns an aggregated ``{"mutation_ids": [...], "count": N}`` summary.
    """
    cfg = config or load_config()
    vectors = list(vectors)
    if not vectors:
        return {"mutation_ids": [], "count": 0}

    url = f"{cfg.vectorize_base_url}/upsert"
    headers = _auth_headers(cfg, content_type="application/x-ndjson")

    mutation_ids: list[str] = []
    for start in range(0, len(vectors), _UPSERT_BATCH_SIZE):
        batch = vectors[start : start + _UPSERT_BATCH_SIZE]
        body = "\n".join(v.to_ndjson_line() for v in batch)
        try:
            response = _http.post(url, headers=headers, content=body)
        except httpx.HTTPError as exc:
            raise VectorizeError(f"Network error upserting: {exc}") from exc
        result = _unwrap(response)
        mid = result.get("mutationId") or result.get("mutation_id")
        if isinstance(mid, str):
            mutation_ids.append(mid)

    return {"mutation_ids": mutation_ids, "count": len(vectors)}


def query(
    vector: list[float],
    top_k: int = 5,
    return_metadata: str = "all",
    config: Config | None = None,
) -> list[Match]:
    """Cosine-similarity search for the nearest ``top_k`` vectors."""
    cfg = config or load_config()
    url = f"{cfg.vectorize_base_url}/query"
    payload = {
        "vector": vector,
        "topK": top_k,
        "returnMetadata": return_metadata,
        "returnValues": False,
    }
    try:
        response = _http.post(url, headers=_auth_headers(cfg), json=payload)
    except httpx.HTTPError as exc:
        raise VectorizeError(f"Network error querying: {exc}") from exc

    result = _unwrap(response)
    matches_raw = result.get("matches") or []
    if not isinstance(matches_raw, list):
        raise VectorizeError(f"Unexpected query result: {result!r}")

    out: list[Match] = []
    for m in matches_raw:
        out.append(
            Match(
                id=str(m.get("id", "")),
                score=float(m.get("score", 0.0)),
                metadata=m.get("metadata") or {},
            )
        )
    return out


def delete_by_ids(ids: list[str], config: Config | None = None) -> dict[str, Any]:
    """Delete vectors by id. Returns the raw result dict from Vectorize."""
    cfg = config or load_config()
    if not ids:
        return {"count": 0}
    url = f"{cfg.vectorize_base_url}/delete_by_ids"
    try:
        response = _http.post(url, headers=_auth_headers(cfg), json={"ids": ids})
    except httpx.HTTPError as exc:
        raise VectorizeError(f"Network error deleting: {exc}") from exc
    return _unwrap(response)
