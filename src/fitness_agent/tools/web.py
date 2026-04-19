from __future__ import annotations

from typing import Annotated

from langchain_core.tools import tool

from ..config import load_config

_MAX_QUERY_LEN = 300


@tool
def web_search(
    query: Annotated[
        str,
        "The search query. Keep it short and specific — this goes to a web "
        "search engine, not the chat model.",
    ],
    max_results: Annotated[
        int,
        "Max number of results to return (1-10). Default 5.",
    ] = 5,
) -> str:
    """Search the public web for recent information on a topic.

    Use when the user asks about something likely outside their personal
    wiki: recent research, news, product comparisons, definitions of
    niche terms, etc. Cite the returned URLs in your reply.
    """
    cfg = load_config()
    if not cfg.web_search_enabled:
        return "error: web search is disabled (WEB_SEARCH_ENABLED=0 in .env)."
    if not cfg.tavily_api_key:
        return (
            "error: web search is not configured. Add TAVILY_API_KEY to .env "
            "(free tier at https://tavily.com)."
        )

    q = (query or "").strip()
    if not q:
        return "error: empty query."
    if len(q) > _MAX_QUERY_LEN:
        q = q[:_MAX_QUERY_LEN]
    k = max(1, min(10, int(max_results or 5)))

    try:
        from tavily import TavilyClient

        client = TavilyClient(api_key=cfg.tavily_api_key)
        resp = client.search(
            query=q,
            max_results=k,
            include_answer="basic",
        )
    except Exception as exc:
        return f"error: web search failed ({exc})"

    return _format_tavily_response(q, resp)


def _format_tavily_response(query: str, resp: dict) -> str:
    """Render Tavily's JSON into a compact, LLM-friendly text block."""
    lines: list[str] = [f'Search results for "{query}":', ""]

    answer = resp.get("answer")
    if isinstance(answer, str) and answer.strip():
        lines.append(f"Summary: {answer.strip()}")
        lines.append("")

    results = resp.get("results") or []
    if not results:
        lines.append("(no results)")
        return "\n".join(lines)

    for i, r in enumerate(results, start=1):
        title = (r.get("title") or "(untitled)").strip()
        url = (r.get("url") or "").strip()
        content = (r.get("content") or "").strip()
        # Keep snippets short; Tavily already returns focused chunks.
        if len(content) > 400:
            content = content[:400].rstrip() + "..."
        lines.append(f"{i}. {title}")
        if url:
            lines.append(f"   {url}")
        if content:
            lines.append(f"   {content}")
        lines.append("")

    return "\n".join(lines).rstrip()
