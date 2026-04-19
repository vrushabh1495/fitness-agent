from __future__ import annotations

import hashlib
import re
from typing import Any, Iterable

from .schemas import Fact

# Namespace shared by every fact about the user. Nesting lets us add
# namespaces like ("user", "workouts") later without conflict.
PROFILE_NAMESPACE: tuple[str, ...] = ("user", "profile")

_WHITESPACE_RE = re.compile(r"\s+")


# ---------------------------------------------------------------------------
# Deterministic id
# ---------------------------------------------------------------------------


def _normalize_text(text: str) -> str:
    """Lowercase and collapse whitespace so trivial re-paraphrases collide."""
    return _WHITESPACE_RE.sub(" ", text.strip().lower())


def fact_key(fact: Fact) -> str:
    """Stable, content-addressed id for a fact.

    Idempotent: same ``(category, normalized_text)`` → same key, so writing
    the fact twice updates the existing row instead of duplicating.
    """
    digest = hashlib.sha256(
        f"{fact.category}:{_normalize_text(fact.text)}".encode("utf-8")
    ).hexdigest()
    return digest[:16]


# ---------------------------------------------------------------------------
# Read / write / clear
# ---------------------------------------------------------------------------


def list_profile(store: Any) -> list[Fact]:
    """Return every fact stored under ``PROFILE_NAMESPACE``.

    Malformed rows (schema drift, truncation) are silently skipped — the
    profile is best-effort and should never crash a turn.
    """
    # We don't need semantic search; ``search`` with no query returns every
    # item in the namespace. Limit is conservative; raise if you exceed it.
    items = store.search(PROFILE_NAMESPACE, limit=1000)
    out: list[Fact] = []
    for it in items:
        try:
            out.append(Fact.model_validate(it.value))
        except Exception:
            continue
    return out


def add_facts(store: Any, facts: Iterable[Fact]) -> int:
    """Write ``facts`` to the store. Returns the number newly added.

    Facts whose key already exists are overwritten (idempotent).
    """
    existing = {it.key for it in store.search(PROFILE_NAMESPACE, limit=1000)}
    added = 0
    for fact in facts:
        key = fact_key(fact)
        store.put(PROFILE_NAMESPACE, key, fact.model_dump())
        if key not in existing:
            added += 1
            existing.add(key)
    return added


def clear_profile(store: Any) -> int:
    """Delete every fact. Returns the number of rows deleted."""
    items = list(store.search(PROFILE_NAMESPACE, limit=1000))
    for it in items:
        store.delete(PROFILE_NAMESPACE, it.key)
    return len(items)


# ---------------------------------------------------------------------------
# Rendering for prompt injection
# ---------------------------------------------------------------------------


# Controls how the profile is displayed to the user and the model.
_CATEGORY_ORDER: tuple[str, ...] = ("goal", "stat", "injury", "preference", "history", "other")
_CATEGORY_LABELS: dict[str, str] = {
    "goal": "Goals",
    "stat": "Stats",
    "injury": "Injuries / constraints",
    "preference": "Preferences",
    "history": "Training history",
    "other": "Other",
}


def format_profile_for_prompt(facts: list[Fact]) -> str:
    """Render facts as a compact bulleted profile section.

    Returns an empty string if there's nothing to show — callers can then
    skip injecting an empty system message.
    """
    if not facts:
        return ""
    by_cat: dict[str, list[str]] = {}
    for f in facts:
        by_cat.setdefault(f.category, []).append(f.text.strip())

    lines: list[str] = []
    for cat in _CATEGORY_ORDER:
        bullets = by_cat.get(cat)
        if not bullets:
            continue
        lines.append(f"{_CATEGORY_LABELS[cat]}:")
        for b in bullets:
            lines.append(f"  - {b}")
    return "\n".join(lines)
