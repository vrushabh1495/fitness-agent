from __future__ import annotations

import json
import re

from ..config import Config
from ..llm import WorkersAIError, chat
from .schemas import Fact, FactExtraction

# The prompt is deliberately strict about "durable" and "user-specific" to
# keep the profile tight. We show the LLM the exact JSON shape it must emit.
_EXTRACTOR_SYSTEM = """You extract durable facts about the user from a single
turn of fitness-coaching conversation.

Return ONLY valid JSON matching this exact shape, with no prose, no
code fences, no commentary:

{"facts": [
  {"category": "goal|stat|injury|preference|history|other", "text": "<short sentence>"}
]}

Rules:
- Extract ONLY user-specific facts stated by the user. Ignore general fitness knowledge.
- Include a fact only if it will plausibly still be true next week (durable).
- Prefer concise, unambiguous phrasing. Examples: "cutting to 75kg by July",
  "bad left knee — avoid deep squats", "trains 4x/week", "squat 1RM 160kg".
- Never invent. If the turn contains no stable user facts, return {"facts": []}.
- Each fact's text must be 3 to 200 characters.
"""

# Match the first {...} block in the LLM's output, for the unlikely case
# it wraps the JSON in code fences or chatter despite instructions.
_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


def _build_user_prompt(user_text: str, ai_text: str) -> str:
    return (
        "Conversation turn:\n\n"
        f"<user>{user_text}</user>\n\n"
        f"<assistant>{ai_text}</assistant>\n\n"
        "Return the JSON now."
    )


def _parse_fact_extraction(raw: str) -> FactExtraction:
    """Attempt direct JSON parse, falling back to the first {...} block."""
    try:
        return FactExtraction.model_validate_json(raw)
    except Exception:
        pass
    match = _JSON_BLOCK_RE.search(raw)
    if not match:
        return FactExtraction(facts=[])
    try:
        return FactExtraction.model_validate_json(match.group(0))
    except Exception:
        return FactExtraction(facts=[])


def extract_facts(user_text: str, ai_text: str, cfg: Config) -> list[Fact]:
    """Extract :class:`Fact` objects from one user/assistant turn.

    Silent on any error — returns ``[]``. This is intentional: the graph
    should never fail a chat turn because long-term memory misbehaved.
    """
    user_text = (user_text or "").strip()
    ai_text = (ai_text or "").strip()
    if not user_text:
        return []

    messages = [
        {"role": "system", "content": _EXTRACTOR_SYSTEM},
        {"role": "user", "content": _build_user_prompt(user_text, ai_text)},
    ]

    try:
        raw = chat(messages, config=cfg)
    except WorkersAIError:
        return []

    extraction = _parse_fact_extraction(raw)

    # Final paranoia: deduplicate within this single extraction (same text
    # twice in one response). The store-level dedup handles cross-turn dupes.
    seen: set[tuple[str, str]] = set()
    deduped: list[Fact] = []
    for f in extraction.facts:
        key = (f.category, f.text.strip().lower())
        if key in seen:
            continue
        seen.add(key)
        deduped.append(f)
    return deduped
