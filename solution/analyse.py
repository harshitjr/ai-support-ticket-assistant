"""LLM analysis step: ticket + evidence -> Decision. Any malformed output raises, so the
pipeline falls back to the rule-based decision."""
from __future__ import annotations

import json
import re

from . import config, prompts
from .ingest import TicketFeatures
from .llm import GroqLLM, LLMResult
from .retrieve import Retrieval
from .schemas import MODULE_CHOICES, Decision


class BadLLMOutput(ValueError):
    pass


def _bool(obj: dict, key: str) -> bool:
    v = obj.get(key)
    if isinstance(v, bool):
        return v
    if isinstance(v, str) and v.lower() in ("true", "false"):
        return v.lower() == "true"
    raise BadLLMOutput(f"'{key}' is not a boolean: {v!r}")


def _str_list(obj: dict, key: str) -> list[str]:
    v = obj.get(key) or []
    if isinstance(v, str):
        v = [v]
    if not isinstance(v, list):
        raise BadLLMOutput(f"'{key}' is not a list")
    return [str(x).strip() for x in v if str(x).strip()]


def _opt_str(obj: dict, key: str) -> str | None:
    v = obj.get(key)
    return str(v).strip() if v not in (None, "", "null") else None


def _evidence_check(obj: dict) -> list[dict]:
    out = []
    for item in obj.get("evidence_check") or []:
        if isinstance(item, dict) and item.get("id"):
            applies = item.get("applies")
            if isinstance(applies, str):
                applies = applies.lower() == "true"
            out.append({"id": str(item["id"]).strip(), "applies": bool(applies), "why": str(item.get("why", ""))[:200]})
    return out


def parse(text: str) -> Decision:
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as e:
        raise BadLLMOutput(f"not JSON: {e}") from e
    if not isinstance(obj, dict):
        raise BadLLMOutput("not a JSON object")
    module = str(obj.get("module", "other")).strip().lower()
    return Decision(
        solvable=_bool(obj, "solvable_by_ai"),
        solvable_reason=str(obj.get("solvable_reason") or "").strip() or "Decided by the analysis model.",
        is_clear=_bool(obj, "is_clear"),
        missing_information=_str_list(obj, "missing_information"),
        suggested_rewrite=_opt_str(obj, "suggested_rewrite"),
        module=module if module in MODULE_CHOICES else "other",
        requires_technical_team=_bool(obj, "requires_technical_team"),
        used_source_ids=_str_list(obj, "used_source_ids"),
        no_documented_answer=_bool(obj, "no_documented_answer"),
        public_summary=str(obj.get("public_summary") or "").strip(),
        public_steps=_str_list(obj, "public_steps"),
        technical_root_cause=_opt_str(obj, "technical_root_cause"),
        technical_fix_steps=_str_list(obj, "technical_fix_steps"),
        affected_components=_str_list(obj, "affected_components"),
        evidence_check=_evidence_check(obj),
        origin="llm",
    )


def analyse(llm: GroqLLM, f: TicketFeatures, r: Retrieval, deadline: float) -> tuple[Decision, LLMResult]:
    evidence = r.candidates[: config.N_EVIDENCE]
    res = llm.chat_json(prompts.SYSTEM, prompts.user_message(f, evidence), deadline)
    d = parse(res.text)
    # The model sometimes cites the evidence label ("E2") instead of its id; map it back.
    labels = {f"E{i}": c.source_id for i, c in enumerate(evidence, start=1)}

    def norm(s: str) -> str:
        return labels.get(s.strip("[] ").upper(), s)

    d.used_source_ids = [norm(s) for s in d.used_source_ids]
    for chk in d.evidence_check:
        chk["id"] = norm(chk["id"])
    reject_contradicted(d, f.text, evidence)
    enforce_evidence_check(d)
    return d, res


# --- deterministic contradiction check -------------------------------------------------
# "not a draft", "no holds or transfers", "has not left": the ticket rules something out.
NEG_RE = re.compile(r"\b(?:not|no|never|without|nor)\s+(?:an?\s+|the\s+|any\s+|other\s+|more\s+)?([a-z]{4,})"
                    r"(?:\s+(?:or|and|nor)\s+([a-z]{4,}))?", re.I)
# Words that describe a symptom or an instruction ("will not save", "do not accept"), not a ruled-out cause.
NEG_SKIP = {"sure", "longer", "more", "than", "only", "error", "issue", "problem", "idea", "change", "need", "known",
            "clear", "right", "same", "other", "just", "much", "sample", "file", "with", "have", "about", "such",
            "there", "here", "what", "which", "working", "been", "even", "able", "until", "into", "save", "saving",
            "post", "posting", "work", "open", "load", "show", "showing", "appear", "appearing", "print", "send",
            "find", "come", "coming", "accept", "allow", "move", "take", "start", "go", "going", "know"}


def _negated(text: str) -> set[str]:
    out = set()
    for m in NEG_RE.finditer(text):
        for w in m.groups():
            if w and w.lower() not in NEG_SKIP:
                out.add(w.lower()[:4])
    return out


def contradiction(ticket_text: str, cause_text: str) -> list[str]:
    """Terms the ticket rules out but the source names as (part of) its cause."""
    asserted = {w[:4] for w in re.findall(r"[a-z]{4,}", cause_text.lower())} - _negated(cause_text)
    return sorted(_negated(ticket_text) & asserted)


def documented_cause(c) -> str:
    """The cause a past ticket documents (module notes have no single cause)."""
    if c.source_type != "ticket":
        return ""
    return f"{c.best.meta.get('root_cause') or ''} {c.best.meta.get('public_solution') or ''}"


def reject_contradicted(d: Decision, ticket_text: str, evidence) -> None:
    by_id = {c.source_id: c for c in evidence}
    for chk in d.evidence_check:
        c = by_id.get(chk["id"])
        if chk["applies"] and c is not None and (hit := contradiction(ticket_text, documented_cause(c))):
            chk["applies"] = False
            chk["why"] = f"[rejected: ticket rules out {', '.join(hit)}] " + chk["why"]


HEDGE_RE = re.compile(r"\b(likely|maybe|may|might|possibl[ey]|perhaps|could(?!n't| not)|probably|presumably)\b", re.I)


def enforce_evidence_check(d: Decision) -> None:
    """Code-level grounding rule: a source may be cited only if the model's own evidence check
    says it applies. If nothing applies, the answer is 'no documented answer'."""
    if not d.evidence_check or not d.solvable:
        return
    for c in d.evidence_check:                  # a hedged match is a guess, not evidence
        if c["applies"] and HEDGE_RE.search(c["why"]):
            c["applies"] = False
            c["why"] = "[rejected: hedged] " + c["why"]
    applies = [c["id"] for c in d.evidence_check if c["applies"]]
    d.used_source_ids = [s for s in d.used_source_ids if s in applies]
    if not applies:
        d.no_documented_answer = True
        d.used_source_ids = []
    elif not d.used_source_ids and not d.no_documented_answer:
        d.used_source_ids = applies[:3]


def enforce_no_guessing(d: Decision) -> bool:
    """A clear, non-technical ticket whose proposed cause is only a guess ("likely", "may") has no
    documented answer. Unclear tickets are exempt: hedging is expected until the customer replies."""
    if (d.solvable and d.is_clear and not d.requires_technical_team and not d.no_documented_answer
            and HEDGE_RE.search(d.public_summary)):
        d.no_documented_answer = True
        d.used_source_ids = []
        return True
    return False
