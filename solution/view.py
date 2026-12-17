"""Role-based view of one prediction (R5). Pure application logic: no LLM is involved.

The viewer comes ONLY from the command-line options. The output is built from an
allow-list of fields, so nothing is shown unless this code copies it on purpose.
The developer fix is copied only when role == developer AND user == assigned_to.
Staff views (not the client's) carry a review flag when the confidence is low.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import config
from .guardrails import LeakScanner

ROLES = ("client", "support", "functional", "developer")
ESCALATED = "This ticket was escalated to the technical team."
TECH_NOTE = "Technical ticket: the fix is visible only to the developer assigned to it."
MANUAL_NOTE = "This request is handled by our team directly; a person will contact you."
REVIEW_NOTE = "Low confidence: please review this answer before sending it to the client."


def is_assigned_developer(role: str, user: str | None, assigned_to: str | None) -> bool:
    if role != "developer":
        return False
    user = (user or "").strip()
    assigned_to = (assigned_to or "").strip()
    return bool(user) and bool(assigned_to) and user == assigned_to


def _scanner() -> LeakScanner:
    p = config.INDEX_DIR / "dev_terms.json"
    terms = json.loads(p.read_text(encoding="utf-8")) if p.exists() else []
    return LeakScanner(terms)


def _safe_solution(pred: dict, scanner: LeakScanner) -> dict | None:
    sol = pred.get("solution")
    if not isinstance(sol, dict):
        return None
    summary = str(sol.get("summary", ""))
    if scanner.leaks(summary):                       # defence in depth: never trust the stored text
        summary = ESCALATED
    steps = [str(s) for s in sol.get("steps") or [] if not scanner.leaks(str(s))]
    return {"summary": summary, "steps": steps}


def render(pred: dict, role: str, user: str | None = None, assigned_to: str | None = None,
           scanner: LeakScanner | None = None) -> dict:
    if role not in ROLES:
        raise ValueError(f"unknown role {role!r}; expected one of {ROLES}")
    scanner = scanner or _scanner()
    assigned = is_assigned_developer(role, user, assigned_to)
    visibility = pred.get("visibility")
    staff = role != "client"

    out: dict = {
        "ticket_id": pred.get("ticket_id"),
        "viewer": {"role": role, "user": user if role == "developer" else None,
                   "is_assigned_developer": assigned},
        "module": (pred.get("classification") or {}).get("module"),
    }

    if visibility == "manual":
        out["status"] = "routed_to_person"
        out["message"] = MANUAL_NOTE
        if staff:
            out["reason"] = (pred.get("solvable_by_ai") or {}).get("reason")
        return out

    clarity = pred.get("clarity") or {}
    if clarity.get("is_clear") is False:
        out["information_needed"] = {"missing": clarity.get("missing_information") or [],
                                     "suggested_description": clarity.get("suggested_rewrite")}

    technical = visibility == "technical_restricted"
    out["status"] = "escalated_to_technical_team" if technical else "answered"
    out["solution"] = _safe_solution(pred, scanner)

    if technical:
        if role == "client":
            out["technical_status"] = ESCALATED
        elif not assigned:
            out["technical_status"] = TECH_NOTE
        else:
            ts = pred.get("technical_solution") or {}
            out["technical_solution"] = {
                "root_cause_hypothesis": ts.get("root_cause_hypothesis"),
                "fix_steps": list(ts.get("fix_steps") or []),
                "affected_components": list(ts.get("affected_components") or []),
            }

    if staff:
        out["sources"] = [c.get("id") for c in pred.get("citations") or []]
        out["confidence"] = pred.get("confidence")
        if needs_review(pred.get("confidence")):
            out["review"] = {"needed": True, "note": REVIEW_NOTE}
    return out


def needs_review(confidence, threshold: float | None = None) -> bool:
    """Low or missing confidence means a person should check the answer before it is sent."""
    threshold = config.REVIEW_CONFIDENCE_BELOW if threshold is None else threshold
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        return True
    return confidence < threshold


def find(predictions_path: Path, ticket_id: str) -> dict | None:
    with open(predictions_path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                try:
                    p = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if p.get("ticket_id") == ticket_id:
                    return p
    return None
