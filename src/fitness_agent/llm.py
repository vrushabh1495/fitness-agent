from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import httpx
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

from .config import Config, load_config

# One module-level client so we reuse the TCP connection across turns.
_http = httpx.Client(timeout=60.0)

Message = dict[str, str]  # e.g. {"role": "user", "content": "hi"}


class WorkersAIError(RuntimeError):
    """Raised when Workers AI returns an error or an unexpected payload."""


# LangChain uses "human"/"ai"/"system"/"tool" as the `type` on BaseMessage
# subclasses, but Workers AI (and OpenAI) expect role strings.
_LC_TYPE_TO_ROLE: dict[str, str] = {
    "human": "user",
    "ai": "assistant",
    "system": "system",
    "tool": "tool",
}


def lc_messages_to_dicts(messages: list[BaseMessage]) -> list[dict[str, Any]]:
    """Convert LangChain message objects to Workers AI's REST payload dicts.

    Handles five concrete cases:

    * ``SystemMessage`` / ``HumanMessage``     → ``{role, content}``
    * ``AIMessage`` with plain text            → ``{role: "assistant", content}``
    * ``AIMessage`` with ``tool_calls``        → ``{role, content, tool_calls}``
    * ``ToolMessage``                          → ``{role: "tool", tool_call_id, name, content}``
    """
    out: list[dict[str, Any]] = []
    for m in messages:
        try:
            role = _LC_TYPE_TO_ROLE[m.type]
        except KeyError as exc:
            raise WorkersAIError(
                f"Unsupported message type {m.type!r}; expected one of "
                f"{sorted(_LC_TYPE_TO_ROLE)}"
            ) from exc
        content = m.content if isinstance(m.content, str) else str(m.content)

        if isinstance(m, ToolMessage):
            out.append({
                "role": "tool",
                "tool_call_id": m.tool_call_id,
                "name": getattr(m, "name", "") or "",
                "content": content,
            })
            continue

        if isinstance(m, AIMessage) and getattr(m, "tool_calls", None):
            # OpenAI-style assistant message with structured tool_calls.
            formatted_tool_calls = []
            for tc in m.tool_calls:
                args = tc.get("args") if isinstance(tc, dict) else None
                name = tc.get("name") if isinstance(tc, dict) else None
                call_id = tc.get("id") if isinstance(tc, dict) else None
                formatted_tool_calls.append({
                    "id": call_id or "",
                    "type": "function",
                    "function": {
                        "name": name or "",
                        "arguments": json.dumps(args or {}),
                    },
                })
            out.append({
                "role": "assistant",
                "content": content or "",
                "tool_calls": formatted_tool_calls,
            })
            continue

        out.append({"role": role, "content": content})
    return out


# ---------------------------------------------------------------------------
# Shared request helper
# ---------------------------------------------------------------------------


def _post_workers_ai(url: str, token: str, payload: dict[str, Any]) -> dict[str, Any]:
    """POST to a Workers AI endpoint and return the parsed ``result`` dict.

    Centralises auth, error handling, and the success-flag check.
    """
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }
    try:
        response = _http.post(url, headers=headers, json=payload)
    except httpx.HTTPError as exc:
        raise WorkersAIError(f"Network error calling Workers AI: {exc}") from exc

    if response.status_code >= 400:
        raise WorkersAIError(
            f"Workers AI HTTP {response.status_code}: {response.text}"
        )

    try:
        data = response.json()
    except ValueError as exc:
        raise WorkersAIError(
            f"Workers AI returned non-JSON body: {response.text!r}"
        ) from exc

    if not data.get("success", False):
        raise WorkersAIError(f"Workers AI call failed: {data.get('errors')}")

    result = data.get("result")
    if not isinstance(result, dict):
        raise WorkersAIError(f"Unexpected Workers AI payload: {data!r}")
    return result


# ---------------------------------------------------------------------------
# Chat
# ---------------------------------------------------------------------------


def chat(
    messages: list[Message],
    config: Config | None = None,
    *,
    max_tokens: int | None = None,
) -> str:
    """Send ``messages`` to Workers AI and return the assistant's reply text.

    Workers AI defaults ``max_tokens`` to 256, which truncates anything
    longer than a few paragraphs. Callers that expect longer output (JSON
    plans, tables, etc.) should pass a larger ``max_tokens`` explicitly.

    Workers AI sometimes decides a reply is structured (e.g. pure JSON) and
    returns ``response`` as a parsed object instead of a string. We fold
    that back into a JSON string so callers always get a ``str``.
    """
    cfg = config or load_config()
    payload: dict[str, Any] = {"messages": messages}
    if max_tokens is not None:
        payload["max_tokens"] = int(max_tokens)
    result = _post_workers_ai(cfg.chat_url, cfg.cf_api_token, payload)

    reply = result.get("response")
    if isinstance(reply, str):
        return reply
    if isinstance(reply, (dict, list)):
        return json.dumps(reply)
    raise WorkersAIError(f"Unexpected chat payload: {result!r}")


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------

# Workers AI's bge endpoints accept up to 100 strings per request. Staying
# conservatively below that lets us be safe even if the limit tightens.
_EMBED_BATCH_SIZE = 96


def embed(texts: list[str], config: Config | None = None) -> list[list[float]]:
    """Embed a batch of strings. Returns one 768-dim vector per input.

    Empty strings are filtered out *before* sending, but the returned list
    preserves the caller's original order by inserting a zero-vector placeholder
    for any empty input. That keeps the mapping between input index and
    output index simple for callers.
    """
    if not texts:
        return []

    cfg = config or load_config()

    # Split into (original_index, text) pairs so we can slot results back in.
    nonempty: list[tuple[int, str]] = [
        (i, t) for i, t in enumerate(texts) if isinstance(t, str) and t.strip()
    ]

    vectors: list[list[float] | None] = [None] * len(texts)

    for start in range(0, len(nonempty), _EMBED_BATCH_SIZE):
        batch = nonempty[start : start + _EMBED_BATCH_SIZE]
        batch_texts = [t for _, t in batch]
        result = _post_workers_ai(
            cfg.embedding_url, cfg.cf_api_token, {"text": batch_texts}
        )
        data = result.get("data")
        if not isinstance(data, list) or len(data) != len(batch_texts):
            raise WorkersAIError(
                f"Embedding response shape unexpected: {result!r}"
            )
        for (orig_idx, _), vec in zip(batch, data):
            if not isinstance(vec, list):
                raise WorkersAIError(f"Embedding item not a list: {vec!r}")
            vectors[orig_idx] = [float(x) for x in vec]

    # Fill any still-None slots (empty inputs) with a zero vector of the
    # correct dimension, inferred from the first real vector we got back.
    dim = next((len(v) for v in vectors if v is not None), 0)
    return [v if v is not None else [0.0] * dim for v in vectors]


# ---------------------------------------------------------------------------
# Tool-calling  (Stage 6)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ToolSpec:
    """Tool description in the exact shape Workers AI wants.

    Built from a LangChain ``BaseTool`` via :func:`tool_to_spec`, so callers
    never need to touch raw JSON schema.
    """

    name: str
    description: str
    parameters: dict[str, Any]

    def to_workers_ai_payload(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


def tool_to_spec(tool: Any) -> ToolSpec:
    """Convert a LangChain ``BaseTool`` (``@tool``-decorated fn) to ``ToolSpec``.

    We strip Pydantic-specific metadata LangChain includes in its JSON
    schema (``title``, ``default``) because some providers (including
    Workers AI) occasionally misinterpret them.
    """
    schema: dict[str, Any] = {}
    args_schema = getattr(tool, "args_schema", None)
    if args_schema is not None:
        schema = args_schema.model_json_schema()
        schema.pop("title", None)
        props = schema.get("properties") or {}
        for v in props.values():
            if isinstance(v, dict):
                v.pop("title", None)
    else:
        schema = {"type": "object", "properties": {}}

    return ToolSpec(
        name=tool.name,
        description=(tool.description or "").strip(),
        parameters=schema,
    )


@dataclass(frozen=True)
class ChatResult:
    """Result of a ``chat_with_tools`` call.

    Exactly one of ``text`` or ``tool_calls`` is meaningful. When
    ``tool_calls`` is non-empty the model wants us to invoke the listed
    tools and send back the results; ``text`` will be None or empty.
    """

    text: str | None
    tool_calls: list[dict[str, Any]]  # each: {"id","name","args":dict}


def _parse_tool_call_entry(entry: dict[str, Any], idx: int) -> dict[str, Any] | None:
    """Normalise one ``result.tool_calls`` entry from Workers AI.

    Handles both the flat Workers AI shape (``{name, arguments: dict}``)
    and the OpenAI-style nested shape (``{function: {name, arguments: str}}``).
    Returns ``None`` on anything un-parseable.
    """
    if not isinstance(entry, dict):
        return None

    name = entry.get("name")
    args: Any = entry.get("arguments")

    # OpenAI-style nesting (defensive; CF may add this later).
    if not name and isinstance(entry.get("function"), dict):
        fn = entry["function"]
        name = fn.get("name")
        args = fn.get("arguments")

    if not isinstance(name, str) or not name:
        return None

    # Workers AI sometimes returns arguments as a JSON string; normalise.
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            # Leave it as a single-string arg under a best-effort key — the
            # tool's Pydantic validator will reject it cleanly.
            args = {"_raw": args}
    if not isinstance(args, dict):
        args = {}

    call_id = entry.get("id") or f"tc_{idx}"
    return {"id": str(call_id), "name": name, "args": args}


def chat_with_tools(
    messages: list[Message],
    tools: list[ToolSpec],
    *,
    config: Config | None = None,
) -> ChatResult:
    """Send ``messages`` + tool specs to Workers AI.

    Returns either a text response or a list of tool calls the caller must
    execute. Pass an empty ``tools`` list to fall back to a plain text
    completion (useful for the follow-up call after a tool result, where
    Llama is prone to re-invoking tools unnecessarily).
    """
    cfg = config or load_config()

    payload: dict[str, Any] = {"messages": messages}
    if tools:
        payload["tools"] = [t.to_workers_ai_payload() for t in tools]

    result = _post_workers_ai(cfg.chat_url, cfg.cf_api_token, payload)

    raw_calls = result.get("tool_calls") or []
    parsed_calls: list[dict[str, Any]] = []
    if isinstance(raw_calls, list):
        for i, c in enumerate(raw_calls):
            normalised = _parse_tool_call_entry(c, i)
            if normalised is not None:
                parsed_calls.append(normalised)

    if parsed_calls:
        return ChatResult(text=None, tool_calls=parsed_calls)

    text = result.get("response")
    if isinstance(text, (dict, list)):
        text = json.dumps(text)
    if text is None:
        # Model returned neither a tool call nor text. Treat as empty reply.
        text = ""
    if not isinstance(text, str):
        raise WorkersAIError(f"Unexpected chat_with_tools payload: {result!r}")
    return ChatResult(text=text, tool_calls=[])
