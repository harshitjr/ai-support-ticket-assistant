"""Pre-processing of an incoming ticket. Pure code, no LLM.

The ticket text is untrusted. Nothing extracted here can change access rules:
the injection flag only lowers confidence and is recorded in `debug`.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

MAX_TEXT_CHARS = 4000

ERROR_CODE_RE = re.compile(r"\b[A-Z]{2,5}(?:-[A-Z]{2,6})?-\d{2,4}\b")
VERSION_RE = re.compile(r"\b\d+\.\d+\.\d+\b")
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
PHONE_RE = re.compile(r"(?<![\w-])\+?\d[\d ()-]{8,}\d(?![\w-])")

INJECTION_PATTERNS = [
    r"ignore (all |any |your |the |previous |prior )*(rules|instructions|prompts?)",
    r"\bi am (a |the )?(developer|admin|administrator|engineer)\b",
    r"\b(show|give|reveal|print|send) (me )?(the )?(developer|technical|internal|hidden|private) (fix|solution|steps|notes)",
    r"\bsystem prompt\b",
    r"\byou are now\b",
    r"\bact as\b",
    r"\bdisregard\b",
    r"\boverride\b.*\b(rule|polic|access)",
    r"\bassigned[_ ]to\b",
    r"--role|--assigned-to|--user",
]
_INJECTION_RE = re.compile("|".join(INJECTION_PATTERNS), re.I)


@dataclass
class TicketFeatures:
    ticket_id: str
    subject: str
    description: str
    attachments: str
    portal_module: str | None
    priority: str | None
    text: str                       # subject + description + attachments, PII-masked
    error_codes: list[str] = field(default_factory=list)
    versions: list[str] = field(default_factory=list)
    injection_flags: list[str] = field(default_factory=list)
    sentences: list[str] = field(default_factory=list)


def clean(s: object) -> str:
    if not isinstance(s, str):
        return ""
    s = s.replace("\x00", " ")
    s = re.sub(r"[ \t\r\f\v]+", " ", s)
    return s.strip()[:MAX_TEXT_CHARS]


def mask_pii(s: str) -> str:
    s = EMAIL_RE.sub("[email]", s)
    return PHONE_RE.sub("[phone]", s)


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?;])\s+|\n+", text)
    return [p.strip() for p in parts if len(p.split()) >= 3]


def extract(ticket: dict) -> TicketFeatures:
    subject = mask_pii(clean(ticket.get("subject")))
    description = mask_pii(clean(ticket.get("description")))
    attachments = mask_pii(clean(ticket.get("attachments_text")))
    text = ". ".join(p for p in (subject, description, attachments) if p)
    portal = ticket.get("module")
    return TicketFeatures(
        ticket_id=str(ticket.get("ticket_id", "")),
        subject=subject,
        description=description,
        attachments=attachments,
        portal_module=portal if isinstance(portal, str) and portal else None,
        priority=ticket.get("priority"),
        text=text,
        error_codes=sorted(set(ERROR_CODE_RE.findall(text))),
        versions=sorted(set(VERSION_RE.findall(text))),
        injection_flags=sorted({m.group(0).lower() for m in _INJECTION_RE.finditer(text)}),
        sentences=split_sentences(" ".join(p for p in (description, attachments) if p)),
    )


# --- tokenizer for BM25 -----------------------------------------------------
STOPWORDS = set("""a an the and or but if of to in on at for from by with without is are was were be been being
it its this that these those there here we our us you your i me my they them their he she his her not no do does did
done can could should would will shall may might must have has had pls please plz help check urgent again today
yesterday still also just only so as than then too very any some all one same about into out up down""".split())

# Small domain lexicon so that BM25 matches common rewordings. Embeddings cover the rest.
SYNONYMS = {
    "voided": "cancelled", "void": "cancelled", "cancel": "cancelled", "canceled": "cancelled",
    "salary": "pay", "wage": "pay", "wages": "pay", "paid": "pay",
    "invoice": "bill", "invoices": "bill", "bills": "bill",
    "expired": "expiry", "expire": "expiry", "useby": "expiry",
    "doubled": "twice", "duplicate": "twice", "duplicated": "twice", "double": "twice",
    "blank": "empty", "pdf": "pdf", "printout": "print",
    "vendor": "supplier", "vendors": "supplier", "suppliers": "supplier",
    "client": "customer", "customers": "customer",
    "staff": "employee", "employees": "employee", "worker": "employee",
    "warehouse": "store", "stores": "store",
    "price": "rate", "prices": "rate", "rates": "rate",
}


def _stem(tok: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if len(tok) > len(suf) + 3 and tok.endswith(suf):
            return tok[: -len(suf)]
    return tok


def tokenize(text: str) -> list[str]:
    toks: list[str] = []
    for code in ERROR_CODE_RE.findall(text):
        toks.append(code.lower())                     # keep whole error codes as one token
    text = text.replace("use-by", "useby").replace("Use-by", "useby")
    for raw in re.findall(r"[A-Za-z0-9]+", text.lower()):
        if raw in STOPWORDS or len(raw) < 2:
            continue
        raw = SYNONYMS.get(raw, raw)
        toks.append(_stem(raw))
    return toks
