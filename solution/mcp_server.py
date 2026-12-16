"""Optional extra: expose knowledge-base search and the assistant as MCP tools.

Run:  python -m solution.mcp_server        (stdio transport, for Claude Desktop / IDE agents)

An MCP caller is not an authenticated, assigned developer, so these tools return only
public text and the support-level view. The developer fix is never returned here.
"""
from __future__ import annotations

from functools import lru_cache

from mcp.server.mcpserver import MCPServer

from .ingest import extract

server = MCPServer(name="erp-ticket-assistant",
                   instructions="Search the ERP support knowledge base and triage support tickets. "
                                "Developer-only fixes are never returned by these tools.")


@lru_cache(maxsize=1)
def _assistant():
    from .pipeline import Assistant

    return Assistant()


@server.tool()
def search_kb(query: str, top_k: int = 5) -> list[dict]:
    """Search past tickets and module notes. Returns ids, scores and public text only."""
    a = _assistant()
    r = a.retriever.search(extract({"ticket_id": "T-0000", "subject": "", "description": query}))
    out = []
    for c in r.candidates[: max(1, min(top_k, 10))]:
        text = c.best.public_text
        out.append({"id": c.source_id, "type": c.source_type, "score": round(c.score, 3),
                    "text": None if a.scanner.leaks(text) else text})
    return out


@server.tool()
def analyse_ticket(subject: str, description: str, module: str | None = None,
                   attachments_text: str | None = None) -> dict:
    """Triage one ticket. Returns the support-staff view (no developer-only fix)."""
    from .view import render

    pred = _assistant().predict({"ticket_id": "T-0000", "created_at": "", "client_id": "mcp",
                                 "subject": subject, "description": description,
                                 "module": module, "attachments_text": attachments_text})
    view = render(pred, role="support", scanner=_assistant().scanner)
    view.update({"solvable_by_ai": pred["solvable_by_ai"], "requires_technical_team": pred["requires_technical_team"],
                 "clarity": pred["clarity"], "telemetry": pred["telemetry"]})
    return view


if __name__ == "__main__":
    server.run("stdio")
