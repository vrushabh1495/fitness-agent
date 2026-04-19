from __future__ import annotations
import truststore
truststore.inject_into_ssl()
import datetime as _dt
import sys
from pathlib import Path
from typing import Any

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.store.sqlite import SqliteStore

from .config import Config, ConfigError, load_config
from .graph import build_graph
from .llm import WorkersAIError
from .memory.store import clear_profile, list_profile, format_profile_for_prompt
from .tools.ingest import ingest_content
from .tools.web import web_search
from .tools.workouts import _format_workout_rows, fetch_workouts
from .vectorize import VectorizeError

SYSTEM_PROMPT = (
    "You are a knowledgeable personal fitness assistant. "
    "Give concise, practical answers. If you don't know something, say so. "
    "When a tool returns a result, briefly confirm the action to the user "
    "in plain text — do not repeat the same tool call."
)

_DEFAULT_THREAD = "default"

# Thresholds at which we nudge the user. Picked conservatively — well before
# quality actually degrades — so there's time to act.
_WARN_MESSAGE_COUNT = 200      # per-thread history size
_WARN_DB_SIZE_BYTES = 50 * 1024 * 1024  # 50 MB total


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------


def _read_user_input(prompt: str = "You: ") -> str | None:
    """Read a line from stdin. Returns None on EOF (Ctrl-D)."""
    try:
        return input(prompt).strip()
    except EOFError:
        return None


def _thread_config(thread_id: str) -> dict[str, Any]:
    """Build the LangGraph ``config`` dict that pins invocations to a thread."""
    return {"configurable": {"thread_id": thread_id}}


# ---------------------------------------------------------------------------
# Thread / state helpers
# ---------------------------------------------------------------------------


def _thread_has_history(graph, thread_id: str) -> bool:
    """True if the checkpointer already has messages for ``thread_id``."""
    snapshot = graph.get_state(_thread_config(thread_id))
    if snapshot is None:
        return False
    values = getattr(snapshot, "values", None) or {}
    msgs = values.get("messages") or []
    return len(msgs) > 0


def _build_turn_state(graph, thread_id: str, user_text: str) -> dict[str, Any]:
    """Assemble the state delta for this turn.

    On the first turn of a thread we include the ``SystemMessage`` so the
    chat model has its persona. On follow-up turns we send only the new
    ``HumanMessage`` — the reducer prepends everything we saved previously.
    """
    msgs: list[BaseMessage]
    if _thread_has_history(graph, thread_id):
        msgs = [HumanMessage(content=user_text)]
    else:
        msgs = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=user_text),
        ]
    # retrieved_docs and user_profile have no reducer; they're overwritten
    # each turn by their respective nodes.
    return {"messages": msgs, "retrieved_docs": [], "user_profile": []}


def _new_thread_id() -> str:
    """Mint a unique timestamped thread id for ``/reset``."""
    return "session-" + _dt.datetime.now().strftime("%Y%m%d-%H%M%S")


# ---------------------------------------------------------------------------
# Size / health helpers
# ---------------------------------------------------------------------------


def _thread_message_count(graph, thread_id: str) -> int:
    """Number of messages currently saved for ``thread_id``."""
    snapshot = graph.get_state(_thread_config(thread_id))
    if snapshot is None:
        return 0
    values = getattr(snapshot, "values", None) or {}
    return len(values.get("messages") or [])


def _db_size_bytes(path: Path) -> int:
    """Total on-disk size of the SQLite file (incl. WAL + SHM if present)."""
    total = 0
    for suffix in ("", "-wal", "-shm"):
        p = path.with_name(path.name + suffix)
        if p.exists():
            total += p.stat().st_size
    return total


def _human_bytes(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{n} {unit}"
        n /= 1024
    return f"{n:.1f} GB"


def _print_stats(graph, cfg: Config, thread_id: str, store: Any | None) -> None:
    """Show message count, profile size, on-disk sizes, and warnings."""
    msg_count = _thread_message_count(graph, thread_id)
    ckpt_bytes = _db_size_bytes(cfg.checkpoint_db_path)
    mem_bytes = _db_size_bytes(cfg.memory_db_path)
    fact_count = 0
    if store is not None:
        try:
            fact_count = len(list_profile(store))
        except Exception:
            fact_count = -1  # indicates error but don't crash

    print(f"thread:                {thread_id!r}")
    print(f"messages saved:        {msg_count}")
    print(f"profile facts:         {fact_count}")
    print(f"checkpoint DB:         {cfg.checkpoint_db_path}  ({_human_bytes(ckpt_bytes)})")
    print(f"memory DB:             {cfg.memory_db_path}  ({_human_bytes(mem_bytes)})")
    print(f"profile extraction:    {'on' if cfg.profile_enabled else 'off'}")

    warnings: list[str] = []
    if msg_count >= _WARN_MESSAGE_COUNT:
        warnings.append(
            f"this thread has {msg_count} messages — consider /reset to start fresh "
            f"(old thread stays in the DB, just unused)"
        )
    if ckpt_bytes >= _WARN_DB_SIZE_BYTES:
        warnings.append(
            f"checkpoint DB is {_human_bytes(ckpt_bytes)}. You can back it up, "
            f"then delete {cfg.checkpoint_db_path} to wipe conversation memory."
        )
    for w in warnings:
        print(f"⚠  {w}")


# ---------------------------------------------------------------------------
# Slash commands
# ---------------------------------------------------------------------------


def _print_help() -> None:
    print(
        "Commands:\n"
        "  /help              show this message\n"
        "  /thread            show the current thread id\n"
        "  /thread <name>     switch to (or create) a named thread\n"
        "  /reset             start a fresh thread (old one stays in the DB)\n"
        "  /history [n]       show the last n (default 10) messages in this thread\n"
        "  /stats             show thread size, DB sizes, fact count, and warnings\n"
        "  /profile           show the long-term profile (facts about you)\n"
        "  /profile clear     wipe the entire profile (asks for confirmation)\n"
        "  /workouts [ex]     show the last 20 workouts (optionally filtered by exercise)\n"
        "  /ingest <source>   ingest a URL or data/wiki file into Vectorize (bypasses LLM)\n"
        "  /search <query>    run a Tavily web search directly (bypasses LLM)\n"
        "  exit | quit        leave the CLI\n"
    )


def _print_profile(store: Any | None) -> None:
    """Show the user profile grouped by category."""
    if store is None:
        print("(profile memory is not enabled)")
        return
    try:
        facts = list_profile(store)
    except Exception as exc:
        print(f"[error reading profile: {exc}]")
        return
    if not facts:
        print("(profile is empty)")
        return
    print(f"--- user profile ({len(facts)} fact{'s' if len(facts) != 1 else ''}) ---")
    body = format_profile_for_prompt(facts)
    print(body)


def _format_tool_args(args: Any) -> str:
    """Render tool arguments as ``k=v, k=v`` for a one-line log."""
    if not isinstance(args, dict):
        return repr(args)
    parts = []
    for k, v in args.items():
        parts.append(f"{k}={v!r}")
    return ", ".join(parts)


def _print_workouts(exercise: str | None) -> None:
    """Direct DB inspection — bypasses the LLM, useful for quick lookups."""
    try:
        rows = fetch_workouts(exercise=exercise, days=365, limit=20)
    except Exception as exc:
        print(f"[error reading workouts: {exc}]")
        return
    title = (
        f"--- recent workouts for {exercise!r} ---"
        if exercise
        else "--- recent workouts ---"
    )
    print(title)
    print(_format_workout_rows(rows))


def _confirm(prompt: str) -> bool:
    """Ask a yes/no question on stdin. Defaults to no."""
    try:
        answer = input(f"{prompt} [y/N] ").strip().lower()
    except EOFError:
        return False
    return answer in {"y", "yes"}


def _print_history(graph, thread_id: str, n: int = 10) -> None:
    snapshot = graph.get_state(_thread_config(thread_id))
    values = getattr(snapshot, "values", None) or {} if snapshot else {}
    msgs: list[BaseMessage] = values.get("messages") or []
    if not msgs:
        print(f"(thread {thread_id!r} has no history)")
        return
    print(f"--- last {min(n, len(msgs))} of {len(msgs)} message(s) in {thread_id!r} ---")
    for m in msgs[-n:]:
        role = {
            "system": "SYS",
            "human": "YOU",
            "ai": "AI ",
        }.get(m.type, m.type.upper())
        content = m.content if isinstance(m.content, str) else str(m.content)
        # Keep history output short; trim very long lines.
        content = content.replace("\n", " ")
        if len(content) > 200:
            content = content[:200] + "..."
        print(f"  [{role}] {content}")


def _handle_command(
    graph, cfg: Config, thread_id: str, raw: str, store: Any | None
) -> tuple[str, bool]:
    """Handle a ``/command``. Returns ``(new_thread_id, should_quit)``."""
    parts = raw.split(maxsplit=1)
    cmd = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if cmd in ("/help", "/?"):
        _print_help()
    elif cmd == "/thread":
        if not arg:
            print(f"current thread: {thread_id!r}")
        else:
            print(f"switched thread: {thread_id!r} -> {arg!r}")
            return arg, False
    elif cmd == "/reset":
        new_id = _new_thread_id()
        print(f"started fresh thread: {new_id!r} (previous {thread_id!r} kept in DB)")
        return new_id, False
    elif cmd == "/history":
        n = 10
        if arg:
            try:
                n = max(1, int(arg))
            except ValueError:
                print(f"/history: expected an integer, got {arg!r}")
                return thread_id, False
        _print_history(graph, thread_id, n=n)
    elif cmd == "/stats":
        _print_stats(graph, cfg, thread_id, store)
    elif cmd == "/profile":
        if arg.lower() == "clear":
            if store is None:
                print("(profile memory is not enabled)")
            elif _confirm("Wipe ALL profile facts? This cannot be undone."):
                try:
                    n = clear_profile(store)
                    print(f"cleared {n} fact(s).")
                except Exception as exc:
                    print(f"[error clearing profile: {exc}]")
            else:
                print("(aborted)")
        elif arg:
            print(f"/profile: unknown subcommand {arg!r}. Use 'clear' or nothing.")
        else:
            _print_profile(store)
    elif cmd == "/workouts":
        _print_workouts(arg or None)
    elif cmd == "/ingest":
        if not arg:
            print("/ingest: missing source. Usage: /ingest <url-or-path>")
        else:
            # Call the tool directly, bypassing the LLM loop.
            result = ingest_content.invoke({"source": arg})
            print(result)
    elif cmd == "/search":
        if not arg:
            print("/search: missing query. Usage: /search <query>")
        else:
            result = web_search.invoke({"query": arg})
            print(result)
    else:
        print(f"unknown command: {cmd!r}. Type /help for options.")
    return thread_id, False


# ---------------------------------------------------------------------------
# Chat loop
# ---------------------------------------------------------------------------


def _chat_loop(graph, cfg: Config, store: Any | None) -> None:
    thread_id = _DEFAULT_THREAD
    print(f"Connected to Workers AI model: {cfg.chat_model}")
    print(f"Conversation memory:  {cfg.checkpoint_db_path}")
    if store is not None:
        try:
            fact_count = len(list_profile(store))
        except Exception:
            fact_count = 0
        print(f"Profile memory:       {cfg.memory_db_path}  ({fact_count} fact(s) loaded)")
    print(f"Thread: {thread_id!r}")

    # Surface memory-size warnings at startup. Only prints the warning lines
    # when thresholds are crossed; silent otherwise.
    msg_count = _thread_message_count(graph, thread_id)
    db_bytes = _db_size_bytes(cfg.checkpoint_db_path)
    if msg_count >= _WARN_MESSAGE_COUNT:
        print(
            f"⚠  thread {thread_id!r} has {msg_count} messages "
            f"(>= {_WARN_MESSAGE_COUNT}). /reset to start fresh, or /stats for details."
        )
    if db_bytes >= _WARN_DB_SIZE_BYTES:
        print(
            f"⚠  checkpoint DB is {_human_bytes(db_bytes)} "
            f"(>= {_human_bytes(_WARN_DB_SIZE_BYTES)}). See /stats."
        )
    print("Type a message, or /help for commands. 'exit' or Ctrl-D to quit.\n")

    while True:
        user_text = _read_user_input()
        if user_text is None:
            print()  # newline after Ctrl-D
            return
        if not user_text:
            continue
        if user_text.lower() in {"exit", "quit"}:
            return
        if user_text.startswith("/"):
            thread_id, should_quit = _handle_command(
                graph, cfg, thread_id, user_text, store
            )
            if should_quit:
                return
            continue

        # Snapshot message count before invoke so we can show any tool calls /
        # tool results produced during this turn.
        pre_count = _thread_message_count(graph, thread_id)

        state_delta = _build_turn_state(graph, thread_id, user_text)
        try:
            final_state = graph.invoke(
                state_delta,
                config={
                    "configurable": {"thread_id": thread_id},
                    # Our deepest valid path is:
                    #   load_profile → retrieve → call_model → tools
                    #     → call_model → memorize  (6 super-steps).
                    # 10 leaves headroom and still fails fast on runaway loops.
                    "recursion_limit": 10,
                },
            )
        except (WorkersAIError, VectorizeError) as exc:
            print(f"[error] {exc}\n", file=sys.stderr)
            continue

        # Surface any tool calls that happened this turn. Walk only the new
        # messages (post-invoke) so we ignore anything from previous turns.
        all_msgs = final_state["messages"]
        for msg in all_msgs[pre_count:]:
            if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
                for tc in msg.tool_calls:
                    args = tc.get("args") if isinstance(tc, dict) else {}
                    name = tc.get("name") if isinstance(tc, dict) else "?"
                    print(f"  [tool call] {name}({_format_tool_args(args)})")
            elif isinstance(msg, ToolMessage):
                content = msg.content if isinstance(msg.content, str) else str(msg.content)
                # Trim noisy results (e.g. large history tables) for readability.
                first_line = content.splitlines()[0] if content else ""
                print(f"  [tool result] {msg.name}: {first_line}")

        # Last AIMessage is the reply. Some tool-chained turns end with the
        # tool's natural-language confirmation; in rare cases the reply is
        # empty (model dropped through without speaking).
        reply_msg = all_msgs[-1]
        reply = (
            reply_msg.content
            if isinstance(reply_msg, AIMessage)
            else str(getattr(reply_msg, "content", ""))
        )
        if not reply:
            reply = "(no reply — check tool output above)"

        docs = final_state.get("retrieved_docs") or []
        if docs:
            sources = ", ".join(sorted({d.get("source", "?") for d in docs}))
            print(f"Agent: {reply}")
            print(f"  [retrieved from: {sources}]\n")
        else:
            print(f"Agent: {reply}\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def run() -> int:
    try:
        cfg = load_config()
    except ConfigError as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return 2

    cfg.ensure_data_dirs()

    # Both SqliteSaver and SqliteStore own DB connections. Stack the context
    # managers so cleanup is ordered and exceptions close both files.
    with (
        SqliteSaver.from_conn_string(str(cfg.checkpoint_db_path)) as saver,
        SqliteStore.from_conn_string(str(cfg.memory_db_path)) as store,
    ):
        store.setup()  # idempotent; creates tables on first run
        graph = build_graph(cfg, checkpointer=saver, store=store)
        _chat_loop(graph, cfg, store)
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
