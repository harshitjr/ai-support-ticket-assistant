"""Knowledge base: module notes + past tickets, split into searchable chunks.

Important for R5: every past-ticket solution is split here into
  public_text  - safe for anyone
  dev_text     - the part after "Assigned developer only:" (and the resolution
                 steps of developer-resolved tickets)
Only public_text is ever used for citation quotes or rule-based public solutions.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import config
from .ingest import ERROR_CODE_RE

DEV_MARKER_RE = re.compile(r"assigned developer only\s*:", re.I)

# Past tickets that were routed away from ERP support (detected from how they were solved).
NON_SUPPORT_RE = re.compile(
    r"project team|account manager|client'?s it team|outside erp support|private network|commercial quotation",
    re.I,
)

ERROR_PREFIX_MODULE = {"FIN": "finance", "INV": "inventory", "SAL": "sales", "PRC": "procurement", "HR": "hr_payroll"}

# Words that point to a module. Used for rule-based module voting and fallback.
MODULE_LEXICON = {
    "finance": ["supplier bill", "cash book", "bank", "month close", "closed month", "trial balance", "ledger",
                "petty cash", "voucher", "expense claim", "statement", "payment draft", "receipt matching",
                "accounting period", "balance", "matching", "posted bill", "account"],
    "inventory": ["stock", "store", "shelf", "count", "batch", "serial", "use-by", "expiry", "expired", "label",
                  "transfer", "reservation", "stock value", "valuation", "tool loan", "crate", "item", "goods"],
    "sales": ["customer", "sales order", "order number", "delivery", "price list", "rate", "discount",
              "credit limit", "credit check", "government invoice", "customer bill", "return", "credit note",
              "salesperson", "quote copy", "picking copy", "coupon", "order draft"],
    "procurement": ["supplier", "purchase order", "buyer", "goods receipt", "quote request", "approval history",
                    "catalogue", "requisition", "surplus", "received against", "order email", "buying"],
    "hr_payroll": ["employee", "payslip", "slip", "payroll", "salary", "leave", "attendance", "joining",
                   "hr ", "pay run", "bank file", "department", "contract", "emergency contact", "badge",
                   "clock", "time sheet", "absent", "half-day", "half day"],
}


@dataclass
class Chunk:
    chunk_id: str
    source_id: str
    source_type: str                 # "ticket" | "module_note"
    module: str | None               # module of the note, or inferred module of a past ticket
    search_text: str                 # what BM25 and embeddings see (never shown to users)
    public_text: str                 # safe to show / quote
    dev_text: str = ""               # developer-only text, never shown to non-assigned viewers
    error_codes: list[str] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def module_from_codes(codes: list[str]) -> str | None:
    for c in codes:
        m = ERROR_PREFIX_MODULE.get(c.split("-")[0])
        if m:
            return m
    return None


def lexicon_scores(text: str) -> dict[str, int]:
    low = f" {text.lower()} "
    return {m: sum(low.count(w) for w in words) for m, words in MODULE_LEXICON.items()}


def infer_module(text: str, codes: list[str]) -> str | None:
    m = module_from_codes(codes)
    if m:
        return m
    scores = lexicon_scores(text)
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else None


# --- module notes -------------------------------------------------------------
def load_module_notes(modules_dir: Path = config.MODULES_DIR) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(modules_dir.glob("*.txt")):
        module = path.stem
        source_id = f"MOD-{module.upper()}"
        lines = [l.strip() for l in path.read_text(encoding="utf-8").splitlines()]
        n = 0
        for i, line in enumerate(lines):
            if not line or i == 0 or line.endswith(":"):   # skip title and list headers
                continue
            kind = "bullet" if line.startswith("- ") else "line"
            text = line[2:] if kind == "bullet" else line
            n += 1
            chunks.append(Chunk(
                chunk_id=f"{source_id}#{n}",
                source_id=source_id,
                source_type="module_note",
                module=module,
                search_text=f"{module.replace('_', ' ')}: {text}",
                public_text=text,
                error_codes=ERROR_CODE_RE.findall(text),
                meta={"kind": kind},
            ))
    return chunks


# --- past tickets ---------------------------------------------------------------
def split_solution(solution: str) -> tuple[str, str]:
    parts = DEV_MARKER_RE.split(solution or "", maxsplit=1)
    public = parts[0].strip()
    dev = parts[1].strip() if len(parts) > 1 else ""
    return public, dev


def load_past_tickets(path: Path) -> list[Chunk]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list) or (data and "gold" in data[0]):
        raise ValueError(f"{path} does not look like a past-ticket knowledge base (evaluation files are refused).")
    chunks = []
    for t in sorted(data, key=lambda x: x["ticket_id"]):
        public, dev = split_solution(t.get("solution", ""))
        role = t.get("resolved_by_role")
        steps = t.get("resolution_steps") or []
        if role == "developer":
            dev = " ".join(x for x in [dev, "Steps: " + "; ".join(steps) if steps else ""] if x)
            public_steps: list[str] = []
        else:
            public_steps = steps
        codes = sorted(set(t.get("error_codes") or []) | set(ERROR_CODE_RE.findall(t.get("description") or "")))
        problem = ". ".join(x for x in [t.get("subject"), t.get("description"), t.get("attachments_text")] if x)
        search = " ".join(x for x in [problem, t.get("root_cause") or "", public, dev] if x)
        public_full = public + (" Steps: " + "; ".join(public_steps) if public_steps else "")
        non_support = bool(NON_SUPPORT_RE.search(t.get("solution", "")))
        chunks.append(Chunk(
            chunk_id=t["ticket_id"],
            source_id=t["ticket_id"],
            source_type="ticket",
            module=None if non_support else infer_module(f"{problem} {t.get('root_cause', '')} {public}", codes),
            search_text=search,
            public_text=public_full,
            dev_text=dev,
            error_codes=codes,
            meta={
                "subject": t.get("subject"),
                "problem": problem,
                "root_cause": t.get("root_cause"),
                "public_solution": public,
                "public_steps": public_steps,
                "resolved_by_role": role,
                "non_support": non_support,
                "needed_clarification": (t.get("solution") or "").lower().startswith("after asking"),
                "ask_steps": [s for s in steps if s.lower().startswith("ask ")],
                "portal_module": t.get("module"),
            },
        ))
    return chunks


def load_kb(tickets_path: Path = config.DEFAULT_TICKETS) -> list[Chunk]:
    return load_past_tickets(tickets_path) + load_module_notes()


# --- developer-only vocabulary, used by the leak scanner ----------------------------
DEV_TERM_RES = [
    re.compile(r"\bHF-[\d.]+-\d+\b"),                      # hotfix ids
    re.compile(r"\b[A-Z][A-Z0-9]+(?:_[A-Z0-9]+)+\b"),      # TABLE_NAMES
    re.compile(r"\b[a-z][a-z0-9]*(?:-[a-z][a-z0-9]*)+\b"),   # service-names
]


def dev_terms(chunks: list[Chunk]) -> list[str]:
    """Identifiers that appear only in developer-only text."""
    public_blob = " ".join(c.public_text + " " + c.meta.get("problem", "") for c in chunks).lower()
    terms = set()
    for c in chunks:
        for rx in DEV_TERM_RES:
            for m in rx.findall(c.dev_text):
                if m.lower() not in public_blob:
                    terms.add(m)
    return sorted(terms)
