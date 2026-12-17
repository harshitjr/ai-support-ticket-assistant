"""Deterministic analyser. Used (1) when the LLM is off or fails, and (2) as an independent
second opinion: disagreement between rules and LLM lowers the confidence score."""
from __future__ import annotations

import re

from .ingest import TicketFeatures
from .kb import ERROR_PREFIX_MODULE, lexicon_scores, module_from_codes
from .retrieve import Candidate, Retrieval
from .schemas import Decision

# --- R1: not a standard support problem ---------------------------------------------
NON_SUPPORT_PATTERNS = {
    "training request": r"\b(training|teach|tutorial|course|onboarding session)\b",
    "new feature or project": r"\b(build|develop|create|design|make|add)\b.{0,25}\bnew\b|\bnew (feature|report|dashboard|screen|module|integration|connection|app)\b|\bfeature request\b|\bcustomi[sz]",
    "commercial question": r"\b(licen[cs]e|subscription|renewal|pricing)\b|\bhow much (will|does|would)\b",
    "hardware or IT outside the ERP": r"\b(scanner|laptop|keyboard|mouse|monitor|vpn|wi-?fi|router|internet connection|printer driver)\b",
    "data migration project": r"\bmigrat|\bold (\w+ )?system\b|\byears of (old )?(data|records)\b",
    "integration project": r"\b(connect|integrat\w*)\b.{0,40}\b(webshop|web shop|website|online shop|api)\b",
}
_NON_SUPPORT_RES = {k: re.compile(v, re.I) for k, v in NON_SUPPORT_PATTERNS.items()}

# --- R2: missing information --------------------------------------------------------------
LACK_RES = [
    re.compile(r"\b(?:i |we )?(?:don'?t|do not|didn'?t|did not|can'?t|cannot) (?:have|know|find|share|tell)\b(?: (?:the|an?|any|our|which))? ?([^.;!?]{3,80})", re.I),
    re.compile(r"\bno ((?:sample|screenshot|file|log|error (?:number|code|message)|details?)s?)\b", re.I),
    re.compile(r"\bnot sure (?:which|what|about) ([^.;!?]{3,60})", re.I),
]
VAGUE_RE = re.compile(r"\b(not working|doesn'?t work|pls (check|help|sort|see)|please (check|help|see)|some issue|something wrong|any update|not right|wrong again)\b", re.I)
SPECIFIC_RE = re.compile(r"\d|\b(because|after|when|but|although|though|instead|shows?|says?)\b", re.I)

# --- R4: technical signals ----------------------------------------------------------------
TECH_RE = re.compile(
    r"\b(since|after) (the |an? )?(update|upgrade|patch|release)\b|\bon \d+\.\d+\.\d+\b|\bserver\b|\bdatabase\b|"
    r"\bcrash|\bservice (is |has )?(stopped|down)\b|\bstuck (forever|for hours)\b|\btimed? ?out\b",
    re.I,
)

STRONG_DENSE = 0.76      # cosine above which a past ticket is "the same kind of problem"
WEAK_DENSE = 0.70        # below this nothing in the KB really matches


def non_support_reason(f: TicketFeatures, r: Retrieval) -> str | None:
    for label, rx in _NON_SUPPORT_RES.items():
        if rx.search(f.text):
            return f"Looks like a {label}, not a fault in existing ERP functionality."
    top = r.candidates[0] if r.candidates else None
    if top and top.source_type == "ticket" and top.best.meta.get("non_support") and top.dense >= STRONG_DENSE:
        return f"Closest past ticket {top.source_id} was routed outside ERP support."
    return None


def missing_information(f: TicketFeatures, best_ticket: Candidate | None) -> list[str]:
    items: list[str] = []
    for rx in LACK_RES:
        for m in rx.finditer(f.text):
            phrase = re.split(r"\b(?:with me|here|yet|right now)\b", m.group(1), maxsplit=1)[0]
            for part in re.split(r",| or | and ", phrase):
                part = part.strip(" .").lower()
                if len(part) >= 3 and part not in items:
                    items.append(part)
    if best_ticket is not None:
        for step in best_ticket.best.meta.get("ask_steps", []):
            item = re.sub(r"^ask (for |which |whether |what )?", "", step, flags=re.I).strip().lower()
            if item and item not in items:
                items.append(item)
    return items


def says_information_missing(f: TicketFeatures) -> bool:
    """True when the customer explicitly says they do not have / know something."""
    return any(rx.search(f.text) for rx in LACK_RES)


def is_vague(f: TicketFeatures) -> bool:
    body = f.description + " " + f.attachments
    words = re.findall(r"[A-Za-z]+", body)
    return (len(words) < 8 and not SPECIFIC_RE.search(body.replace(" ".join(f.error_codes), ""))) or (
        len(words) < 12 and bool(VAGUE_RE.search(body)))


def suggested_rewrite(f: TicketFeatures, module: str, missing: list[str]) -> str:
    code = ", ".join(f.error_codes) or "<exact error message or code>"
    ask = "; ".join(missing) if missing else "the document number, the exact screen, and the steps you took"
    return (f"[{module}] {f.subject or 'Issue'}: {f.description} | Error: {code} | "
            f"Please add: {ask}. Also say what you expected to happen and when it started.")


def choose_module(f: TicketFeatures, r: Retrieval) -> str:
    votes = {m: 0.0 for m in ERROR_PREFIX_MODULE.values()}
    m = module_from_codes(f.error_codes)
    if m:
        votes[m] += 3
    for mod, n in lexicon_scores(f.text).items():
        votes[mod] += min(n, 3)
    for rank, c in enumerate(r.candidates[:4]):
        if c.best.module:
            votes[c.best.module] += (2.0 if rank == 0 else 1.0) * c.score
    if f.portal_module in votes:
        votes[f.portal_module] += 0.5
    best = max(votes, key=votes.get)
    return best if votes[best] >= 1.5 else "other"


def pick_sources(f: TicketFeatures, r: Retrieval) -> list[Candidate]:
    """Sources that look like they really address the ticket (and are not ruled out by it)."""
    from .analyse import contradiction, documented_cause

    r = Retrieval([c for c in r.candidates if not contradiction(f.text, documented_cause(c))], r.queries)
    if not r.candidates:
        return []
    top = r.candidates[0]
    chosen = [c for c in r.candidates[:5] if c.code_match]
    for c in r.candidates[:4]:
        if c not in chosen and c.dense >= STRONG_DENSE and c.score >= 0.85 * top.score:
            chosen.append(c)
    if not chosen and top.dense >= WEAK_DENSE:
        chosen = [top]
    return chosen[:3]


def _note_fix(text: str) -> str:
    return text.split(":", 1)[1].strip() if ":" in text else text


def decide(f: TicketFeatures, r: Retrieval) -> Decision:
    module = choose_module(f, r)
    ns = non_support_reason(f, r)
    sources = [] if ns else pick_sources(f, r)
    tickets = [c for c in sources if c.source_type == "ticket"]
    best_ticket = tickets[0] if tickets else None
    unknown_code = bool(f.error_codes) and not any(c.code_match for c in r.candidates)

    missing = missing_information(f, best_ticket if best_ticket and best_ticket.best.meta.get("needed_clarification") else None)
    explicit_lack = says_information_missing(f)
    clear = not (explicit_lack or is_vague(f))
    if not clear and not missing:
        missing = ["exact error message", "document or record number", "steps to reproduce"]

    dev_sources = [c for c in tickets if c.best.meta.get("resolved_by_role") == "developer"
                   and (c.code_match or c.dense >= STRONG_DENSE)]
    technical = bool(dev_sources) or (bool(TECH_RE.search(f.text)) and bool(f.error_codes) and not sources)
    no_answer = not ns and (not sources or (unknown_code and not dev_sources))

    if ns:
        return Decision(False, ns, clear, missing if not clear else [], suggested_rewrite(f, module, missing) if not clear else None,
                        module, False, [], False, "", [], origin="rules")

    steps: list[str] = []
    if not clear:
        steps.append("Please send: " + "; ".join(missing) + ".")
    if no_answer:
        summary = ("We could not find a documented fix for this problem. It has been passed to the functional "
                   "support team, who will investigate with the details below.")
        steps.append("Collect the record references, screenshots and dates involved; do not change data until support confirms the cause.")
        sources = []
    elif technical:
        summary = "This matches a known technical issue. It has been escalated to the technical team."
        steps.append("Avoid repeating the failing action until the technical team confirms the fix.")
        for c in sources:
            if c not in dev_sources:
                steps.extend(_public_steps(c))
    else:
        first = sources[0]
        summary = (first.best.meta.get("public_solution") or _note_fix(first.best.public_text)).split(". ")[0].rstrip(".") + "."
        for c in sources:
            steps.extend(_public_steps(c))

    tech_root, tech_steps = None, []
    if technical:
        src = dev_sources[0] if dev_sources else None
        tech_root = (src.best.meta.get("root_cause") if src else None) or "Unknown; needs technical investigation."
        tech_steps = [s.strip() for s in re.split(r"(?<=\.)\s+|;\s*", src.best.dev_text) if s.strip()] if src else [
            "Reproduce the problem and collect logs for the reported error."]

    return Decision(
        solvable=True,
        solvable_reason=("Standard support problem" + (f" similar to {sources[0].source_id}." if sources else
                                                        "; no documented fix in the knowledge base.")),
        is_clear=clear, missing_information=missing if not clear else [],
        suggested_rewrite=suggested_rewrite(f, module, missing) if not clear else None,
        module=module, requires_technical_team=technical,
        used_source_ids=[c.source_id for c in sources], no_documented_answer=no_answer,
        public_summary=summary, public_steps=_dedupe(steps),
        technical_root_cause=tech_root, technical_fix_steps=tech_steps, origin="rules",
    )


def _public_steps(c: Candidate) -> list[str]:
    if c.source_type == "module_note":
        return [_note_fix(c.best.public_text)]
    steps = c.best.meta.get("public_steps") or []
    return steps or [c.best.meta.get("public_solution", "")]


def _dedupe(items: list[str]) -> list[str]:
    seen, out = set(), []
    for s in items:
        k = s.strip().lower()
        if k and k not in seen:
            seen.add(k)
            out.append(s.strip())
    return out
