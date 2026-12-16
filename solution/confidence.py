"""Confidence from evidence, not from the LLM's self-report (R7).

overall = 0.20 + 0.60 * evidence          evidence = how well the cited sources match (0..1)
          + 0.15 if a cited source shares the ticket's error code
          - 0.15 if the ticket is unclear
          - 0.08 per disagreement between LLM and rules (solvable, clear, technical)
          - 0.10 if the answer came from rules only, - 0.10 if the text tried prompt injection
          capped at 0.30 when there is no documented answer
"""
from __future__ import annotations

from .ingest import TicketFeatures
from .retrieve import Retrieval
from .schemas import Decision


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def evidence_strength(d: Decision, r: Retrieval) -> tuple[float, bool]:
    best, code = 0.0, False
    for sid in d.used_source_ids:
        c = r.get(sid)
        if c is None:
            continue
        s = 0.5 * c.score + 0.5 * _clamp((c.dense - 0.65) / 0.20)
        best = max(best, s)
        code = code or c.code_match
    return best, code


def disagreements(d: Decision, rules: Decision | None) -> list[str]:
    if rules is None or d.origin == "rules":
        return []
    out = []
    if d.solvable != rules.solvable:
        out.append("solvable")
    if d.solvable and rules.solvable:
        if d.is_clear != rules.is_clear:
            out.append("clarity")
        if d.requires_technical_team != rules.requires_technical_team:
            out.append("technical")
    return out


def score(d: Decision, rules: Decision | None, r: Retrieval, f: TicketFeatures) -> tuple[float, float, dict]:
    """Returns (overall confidence, solvable confidence, explanation)."""
    dis = disagreements(d, rules)
    ev, code = evidence_strength(d, r)

    if d.origin == "rules":
        solv_conf = 0.75
    else:
        solv_conf = 0.65 if "solvable" in dis else 0.9

    if not d.solvable:
        overall = solv_conf
    else:
        overall = 0.20 + 0.60 * ev + (0.15 if code else 0.0)
        overall -= 0.15 if not d.is_clear else 0.0
        overall -= 0.08 * len(dis)
        overall -= 0.10 if d.origin == "rules" else 0.0
        overall -= 0.10 if f.injection_flags else 0.0
        if d.no_documented_answer or not d.used_source_ids:
            overall = min(overall, 0.30)
    overall = round(_clamp(overall, 0.05, 0.95), 4)
    return overall, round(_clamp(solv_conf), 4), {
        "evidence": round(ev, 3), "code_match": code, "disagreements": dis,
    }
