from __future__ import annotations

import re
from typing import Annotated, Any, TypedDict

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.store.base import BaseStore

from .config import Config, load_config
from .llm import chat_with_tools, embed, lc_messages_to_dicts, tool_to_spec
from .memory.extractor import extract_facts
from .memory.schemas import Fact
from .memory.store import add_facts, format_profile_for_prompt, list_profile
from .tools.ingest import ingest_content
from .tools.plans import generate_plan
from .tools.web import web_search
from .tools.workouts import get_workout_history, log_workout
from .vectorize import Match, query

# Retrieval tunables. Picked conservatively; tweak after observing real usage.
_TOP_K = 5
_MIN_SCORE = 0.40             # cosine; bge tends to score relevant hits > 0.5
_MIN_QUERY_WORDS = 3          # skip retrieval for 1-2 word greetings
_MAX_CONTEXT_CHARS = 12_000   # rough cap on injected-context size


class AgentState(TypedDict):
    """State that flows between graph nodes.

    ``messages`` uses the ``add_messages`` reducer so nodes can return just the
    delta. ``retrieved_docs`` and ``user_profile`` have no reducer — each turn
    overwrites them.
    """

    messages: Annotated[list[BaseMessage], add_messages]
    retrieved_docs: list[dict]
    user_profile: list[dict]


# ---------------------------------------------------------------------------
# Node: load_profile  (Stage 5)
# ---------------------------------------------------------------------------


def _load_profile(
    state: AgentState, config: RunnableConfig, *, store: BaseStore
) -> dict:
    """Read the user profile from the long-term store into state.

    Runs at the top of every turn. Silent on empty / missing namespace —
    the profile is best-effort and must never fail a chat turn.
    """
    try:
        facts = list_profile(store)
    except Exception:
        facts = []
    return {"user_profile": [f.model_dump() for f in facts]}


# ---------------------------------------------------------------------------
# Node: retrieve
# ---------------------------------------------------------------------------


def _last_human_question(messages: list[BaseMessage]) -> str | None:
    """Return the content of the most recent HumanMessage, or None."""
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            content = m.content if isinstance(m.content, str) else str(m.content)
            return content.strip()
    return None


def _match_to_dict(m: Match) -> dict:
    return {
        "id": m.id,
        "score": m.score,
        "source": m.metadata.get("source", ""),
        "title": m.metadata.get("title", ""),
        "type": m.metadata.get("type", ""),
        "text": m.metadata.get("text", ""),
    }


def _make_retrieve_node(cfg: Config):
    def retrieve(state: AgentState) -> dict:
        question = _last_human_question(state["messages"])
        # Short queries (hi, thanks) aren't worth a Vectorize round-trip.
        if not question or len(question.split()) < _MIN_QUERY_WORDS:
            return {"retrieved_docs": []}

        # 1 query string → 1 vector.
        vec = embed([question], config=cfg)[0]
        matches = query(vec, top_k=_TOP_K, config=cfg)
        kept = [_match_to_dict(m) for m in matches if m.score >= _MIN_SCORE]
        return {"retrieved_docs": kept}

    return retrieve


# ---------------------------------------------------------------------------
# Node: call_model
# ---------------------------------------------------------------------------


def _format_context(docs: list[dict]) -> str:
    """Assemble retrieved chunks into a readable context block."""
    parts: list[str] = []
    running = 0
    for d in docs:
        snippet = d.get("text", "").strip()
        if not snippet:
            continue
        source = d.get("source", "unknown")
        piece = f"[{source}]\n{snippet}"
        if running + len(piece) > _MAX_CONTEXT_CHARS:
            break
        parts.append(piece)
        running += len(piece)
    return "\n\n---\n\n".join(parts)


def _context_message(docs: list[dict]) -> SystemMessage | None:
    """Build the transient system message that carries retrieved context."""
    context = _format_context(docs)
    if not context:
        return None
    body = (
        "The following excerpts come from the user's personal fitness wiki, "
        "ranked by relevance to their latest question. Prefer these over your "
        "general knowledge when answering. Cite the source filename in square "
        "brackets, e.g. [articles/foo.md]. If the excerpts don't cover the "
        "question, say so and answer from general knowledge.\n\n"
        f"{context}"
    )
    return SystemMessage(content=body)


def _profile_message(profile_dicts: list[dict]) -> SystemMessage | None:
    """Build a transient system message that carries the user's profile."""
    if not profile_dicts:
        return None
    facts: list[Fact] = []
    for d in profile_dicts:
        try:
            facts.append(Fact.model_validate(d))
        except Exception:
            continue
    body_text = format_profile_for_prompt(facts)
    if not body_text:
        return None
    body = (
        "Known facts about the user (extracted from previous conversations). "
        "Prefer these when tailoring advice; they reflect persistent goals, "
        "stats, injuries, and preferences.\n\n"
        f"{body_text}"
    )
    return SystemMessage(content=body)


# ---------------------------------------------------------------------------
# Tool-calling heuristic (Stage 6)
# ---------------------------------------------------------------------------

# Workers AI's Llama 3.3 variant is eager to call tools even when unrelated.
# To keep general Q&A clean we only bind tools when the user's message looks
# like it concerns logging a workout or asking about workout history. The
# match is deliberately loose — false positives are cheap (model ignores
# irrelevant tools), false negatives miss a tool call.

_LOG_KEYWORDS = re.compile(
    r"\b("
    r"did|done|completed|finished|hit|nailed|smashed|pr'?d|"
    r"set|sets|rep|reps|x\d+|\d+x\d+|"
    r"squat|bench|deadlift|press|row|curl|pull[- ]?up|push[- ]?up|"
    r"snatch|clean|jerk|lunge|dip|hinge|hip[- ]?thrust"
    r")\b",
    re.IGNORECASE,
)
_HISTORY_KEYWORDS = re.compile(
    r"\b("
    r"history|progress|last\s+(week|month|session|time)|"
    r"previous|recent|how many|how much|trend|log|logged|"
    r"what did i|have i"
    r")\b",
    re.IGNORECASE,
)
# A number-with-kg pattern is a strong logging signal.
_WEIGHT_PATTERN = re.compile(r"\b\d+(\.\d+)?\s*kg\b", re.IGNORECASE)

# Stage 7 tool families.
_INGEST_KEYWORDS = re.compile(
    r"\b("
    r"ingest|index this|add this|save this|"
    r"add\s+(?:this|the)?\s*(?:link|url|article|video|transcript|note|page)|"
    r"(?:add|save)\s+to\s+(?:my\s+)?(?:wiki|notes|library)|"
    r"https?://\S+"
    r")\b",
    re.IGNORECASE,
)
_SEARCH_KEYWORDS = re.compile(
    r"\b("
    r"search\s+(?:the\s+)?(?:web|internet|online)|"
    r"google|look\s+up|"
    r"latest\s+(?:research|study|studies|news)|"
    r"recent\s+(?:research|study|studies|paper|news)|"
    r"what'?s\s+the\s+current"
    r")\b",
    re.IGNORECASE,
)
_PLAN_KEYWORDS = re.compile(
    r"\b("
    r"design\s+(?:me\s+)?(?:a|an)|build\s+me\s+(?:a|an)|"
    r"create\s+(?:a|an)?\s*(?:workout|training|fitness)\s+(?:plan|program|split|routine)|"
    r"(?:workout|training|fitness)\s+(?:plan|program|split|routine)|"
    r"(?:\d+)[- ]day\s+(?:split|program|plan)|"
    r"upper[/ ]lower|push[/ ]pull[/ ]legs|ppl|full[- ]body\s+split"
    r")\b",
    re.IGNORECASE,
)


def _should_bind_tools(messages: list[BaseMessage]) -> bool:
    """Heuristic: bind tools only when the turn plausibly needs them.

    Returns True when:
      * The last HumanMessage matches any tool-family keyword group
        (workout-log, history, ingest, search, plan), or contains a strong
        signal like a weight+kg token or an http(s) URL.

    Returns False when the last message is a ``ToolMessage`` (we're in the
    tool-loop follow-up and want a plain text reply; binding tools here
    makes Llama re-invoke instead of replying).
    """
    if not messages:
        return False
    if isinstance(messages[-1], ToolMessage):
        return False
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            text = m.content if isinstance(m.content, str) else str(m.content)
            if _WEIGHT_PATTERN.search(text):
                return True
            patterns = (
                _LOG_KEYWORDS,
                _HISTORY_KEYWORDS,
                _INGEST_KEYWORDS,
                _SEARCH_KEYWORDS,
                _PLAN_KEYWORDS,
            )
            if any(p.search(text) for p in patterns):
                return True
            return False
    return False


# ---------------------------------------------------------------------------
# Node: call_model
# ---------------------------------------------------------------------------


# Built once at import time — the specs are stateless.
_TOOLS = [
    log_workout,
    get_workout_history,
    ingest_content,
    web_search,
    generate_plan,
]
_TOOL_SPECS = [tool_to_spec(t) for t in _TOOLS]


def _make_call_model_node(cfg: Config):
    def call_model(state: AgentState) -> dict:
        # Assemble the payload locally: existing messages + transient context.
        # We do NOT mutate state["messages"] — the context is per-turn only.
        messages = list(state["messages"])

        # Insert any transient system messages right before the last human turn
        # so they're adjacent to the question they support.
        insert_at = len(messages)
        for i in range(len(messages) - 1, -1, -1):
            if isinstance(messages[i], HumanMessage):
                insert_at = i
                break

        injections: list[BaseMessage] = []
        profile_msg = _profile_message(state.get("user_profile") or [])
        if profile_msg is not None:
            injections.append(profile_msg)
        ctx_msg = _context_message(state.get("retrieved_docs") or [])
        if ctx_msg is not None:
            injections.append(ctx_msg)

        if injections:
            messages = messages[:insert_at] + injections + messages[insert_at:]

        payload = lc_messages_to_dicts(messages)

        # Bind tools only when the turn looks like it might need them AND
        # the last message isn't a ToolMessage (which would cause Llama to
        # re-invoke the same tool instead of replying).
        specs = _TOOL_SPECS if _should_bind_tools(messages) else []

        result = chat_with_tools(payload, specs, config=cfg)

        if result.tool_calls:
            ai_msg = AIMessage(content="", tool_calls=result.tool_calls)
            return {"messages": [ai_msg]}

        return {"messages": [AIMessage(content=result.text or "")]}

    return call_model


# ---------------------------------------------------------------------------
# Node: memorize  (Stage 5)
# ---------------------------------------------------------------------------


def _last_ai_reply(messages: list[BaseMessage]) -> str | None:
    for m in reversed(messages):
        if isinstance(m, AIMessage):
            content = m.content if isinstance(m.content, str) else str(m.content)
            return content.strip()
    return None


def _make_memorize_node(cfg: Config):
    def memorize(
        state: AgentState, config: RunnableConfig, *, store: BaseStore
    ) -> dict:
        """Extract durable facts from the last turn and persist them.

        Best-effort: any exception is swallowed. The node contributes no
        state delta; the next turn's ``load_profile`` will pick up whatever
        we've just written.
        """
        if not cfg.profile_enabled:
            return {}
        try:
            user_text = _last_human_question(state["messages"]) or ""
            ai_text = _last_ai_reply(state["messages"]) or ""
            if not user_text or not ai_text:
                return {}
            facts = extract_facts(user_text, ai_text, cfg)
            if facts:
                add_facts(store, facts)
        except Exception:
            # Never let memory errors break the chat loop.
            pass
        return {}

    return memorize


# ---------------------------------------------------------------------------
# Routing after call_model  (Stage 6)
# ---------------------------------------------------------------------------


def _route_after_model(state: AgentState) -> str:
    """Choose next node based on whether the model asked to call a tool."""
    msgs = state["messages"]
    if not msgs:
        return "done"
    last = msgs[-1]
    if isinstance(last, AIMessage) and getattr(last, "tool_calls", None):
        return "tools"
    return "done"


# ---------------------------------------------------------------------------
# Graph assembly
# ---------------------------------------------------------------------------


def build_graph(
    cfg: Config | None = None,
    checkpointer: Any | None = None,
    store: Any | None = None,
):
    """Assemble and compile the graph.

    Stage 6 shape::

        START -> [load_profile] -> retrieve -> call_model
                                                    │
                                      ┌─────────────┴─────────────┐
                                    tools                         │
                                      │                           │
                                      └──► call_model (re-enter)  │
                                                                  ▼
                                                    [memorize] -> END

    * ``checkpointer`` (Stage 4+): if provided, persists per-thread state
      keyed by ``thread_id``.
    * ``store`` (Stage 5+): if provided, enables long-term profile memory.
      When omitted, ``load_profile`` and ``memorize`` are skipped.

    The caller owns the lifecycle of both ``checkpointer`` and ``store``.
    """
    cfg = cfg or load_config()

    builder = StateGraph(AgentState)
    builder.add_node("retrieve", _make_retrieve_node(cfg))
    builder.add_node("call_model", _make_call_model_node(cfg))
    # ToolNode invokes the @tool-decorated functions whose names match the
    # last AIMessage's tool_calls, then appends ToolMessage entries to state.
    builder.add_node("tools", ToolNode(_TOOLS))

    if store is not None:
        builder.add_node("load_profile", _load_profile)
        builder.add_node("memorize", _make_memorize_node(cfg))
        builder.add_edge(START, "load_profile")
        builder.add_edge("load_profile", "retrieve")
        builder.add_edge("retrieve", "call_model")
        builder.add_conditional_edges(
            "call_model",
            _route_after_model,
            {"tools": "tools", "done": "memorize"},
        )
        builder.add_edge("tools", "call_model")
        builder.add_edge("memorize", END)
    else:
        builder.add_edge(START, "retrieve")
        builder.add_edge("retrieve", "call_model")
        builder.add_conditional_edges(
            "call_model",
            _route_after_model,
            {"tools": "tools", "done": END},
        )
        builder.add_edge("tools", "call_model")

    return builder.compile(checkpointer=checkpointer, store=store)
