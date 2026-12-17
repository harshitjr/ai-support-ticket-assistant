"""Code-level guardrails applied to every decision, whatever produced it (LLM or rules).

- citations: only IDs that exist in the index AND were retrieved for this ticket survive (R3)
- visibility: derived in code from solvable / requires_technical_team (R5)
- leak scan: developer-only vocabulary is removed from every public field (R5)
"""
from __future__ import annotations

import re
import unicodedata
from typing import TYPE_CHECKING

from .kb import DEV_TERM_RES
from .schemas import MODULE_CHOICES, Decision

if TYPE_CHECKING:
    from .retrieve import Retrieval

_UNICODE_FIX = str.maketrans({"\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-",
                              "\u2015": "-", "\u2212": "-", "\u00ad": "", "\u00a0": " ", "\u202f": " ",
                              "\u200b": "", "\u2060": ""})


def normalize(text: str) -> str:
    """Maps look-alike hyphens and spaces to ASCII so they cannot hide a term from the scanner."""
    return unicodedata.normalize("NFKC", text).translate(_UNICODE_FIX)


# Repair actions that, combined with the object they act on, describe a developer fix.
TECH_ACTIONS = ["restore", "rebuild", "restart", "apply", "applied", "clear", "stop", "kill", "reload", "repair",
                "reinstall", "patch", "deploy", "rerun", "reset", "purge", "flush", "truncate", "cancel"]
_WORD_RE = re.compile(r"[a-z]{4,}")
_STOP = {"this", "that", "with", "from", "have", "been", "will", "only", "then", "when", "after", "before", "into",
         "team", "technical", "ticket", "issue", "problem", "affected", "confirm", "check", "your", "their"}


def _stems(text: str) -> set[str]:
    return {w[:4] for w in _WORD_RE.findall(normalize(text).lower()) if w not in _STOP}


def leaks_dev_action(sentence: str, dev_texts: list[str]) -> bool:
    """True if the sentence uses a repair action from a developer-only fix on the same object,
    e.g. 'Restore the missing fonts' when the developer fix is 'restore the approved font bundle'."""
    s = _stems(sentence)
    actions = {a[:4] for a in TECH_ACTIONS}
    hit = s & actions
    if not hit:
        return False
    for dev in dev_texts:
        d = _stems(dev)
        if hit & d and (s - actions) & (d - actions):
            return True
    return False


def _split_sentences(text: str) -> list[str]:
    return [x for x in re.split(r"(?<=[.!?])\s+", text.strip()) if x]


GENERIC_DEV_RE = re.compile(
    r"\bHF-\d|\bhot[\s-]?fix|\bpatch\b|\bdatabase\b|\bSQL\b|\bserver\b|\brestart\w*\b|\bcache\b|\bdeadlock\b|"
    r"\b\w+-(worker|renderer|spooler|handler|refresher)\b|\btrust store\b|\bkill\b|\blog ?files?\b|\bstack ?trace\b",
    re.I,
)
NEUTRAL_TECH_SUMMARY = "This needs the technical team. The ticket has been escalated to them."
NO_ANSWER_SUMMARY = ("We could not find a documented fix that matches this problem, so we will not guess. "
                     "The ticket has been passed to the {team} for investigation.")
NO_ANSWER_STEPS = [
    "Collect the record references involved, dated screenshots of what you see, and the history of the affected records.",
    "Do not change, re-post or delete data until support confirms the cause.",
]


class LeakScanner:
    def __init__(self, dev_terms: list[str]):
        self.terms = [t for t in dev_terms if len(t) >= 4]
        self.term_re = re.compile("|".join(re.escape(t) for t in self.terms), re.I) if self.terms else None

    def leaks(self, text: str | None) -> list[str]:
        if not text:
            return []
        text = re.sub(r"\bMOD-[A-Z_]+\b", " ", normalize(text))    # knowledge-base ids are public
        found = []
        if self.term_re:
            found += self.term_re.findall(text)
        found += [m.group(0) for m in GENERIC_DEV_RE.finditer(text)]
        for rx in DEV_TERM_RES[:2]:                    # hotfix ids, TABLE_NAMES
            found += rx.findall(text)
        return sorted(set(found))


def _clip(x: float) -> float:
    return round(max(0.0, min(1.0, x)), 4)


def build_prediction(ticket_id: str, d: Decision, r: Retrieval, scanner: LeakScanner,
                     valid_ids: set[str]) -> tuple[dict, dict]:
    """Returns (prediction without confidence/telemetry, debug info)."""
    debug: dict = {"removed_citations": [], "leaks_removed": []}

    module = d.module if d.module in MODULE_CHOICES else "other"
    technical = bool(d.requires_technical_team) and d.solvable
    if not d.solvable:
        visibility = "manual"
    elif technical:
        visibility = "technical_restricted"
    else:
        visibility = "direct"

    # --- citations: must exist and must have been retrieved for this ticket
    retrieved = {c.source_id: c for c in r.candidates}
    citations, kept = [], []
    for sid in d.used_source_ids if d.solvable else []:
        if sid in kept:
            continue
        if sid not in valid_ids or sid not in retrieved:
            debug["removed_citations"].append(sid)
            continue
        c = retrieved[sid]
        quote = c.best.public_text[:200]
        if scanner.leaks(quote):
            quote = None
        citations.append({"source_type": c.source_type, "id": sid, "relevance": _clip(c.score), "quote": quote})
        kept.append(sid)
    similar = [c.source_id for c in r.candidates if c.source_type == "ticket" and c.score >= 0.6][:5]

    # --- public solution: scrub developer vocabulary
    solution = None
    if visibility != "manual" and d.no_documented_answer:
        # Fixed template: the model's own text is not used, so it cannot smuggle in a guessed fix.
        steps = ([f"Please send: {'; '.join(d.missing_information)}."]
                 if not d.is_clear and d.missing_information else []) + NO_ANSWER_STEPS
        team = "technical team" if technical else "functional support team"
        solution = {"summary": NO_ANSWER_SUMMARY.format(team=team), "steps": steps, "audience": "client"}
        debug["no_answer_template"] = True
    elif visibility != "manual":
        # Developer-only texts of the retrieved sources: public sentences must not paraphrase them.
        dev_texts = [c.best.dev_text for c in r.candidates if c.best.dev_text] if technical else []

        def unsafe(sentence: str) -> list[str]:
            found = scanner.leaks(sentence)
            if not found and leaks_dev_action(sentence, dev_texts):
                found = [f"paraphrased developer fix: {sentence[:80]}"]
            return found

        kept = []
        for sent in _split_sentences(normalize(d.public_summary)):
            if leaks := unsafe(sent):
                debug["leaks_removed"] += leaks
            else:
                kept.append(sent)
        summary = " ".join(kept) or (NEUTRAL_TECH_SUMMARY if technical else "A fix was found; see the steps below.")
        steps = []
        for s in d.public_steps:
            if leaks := unsafe(s):
                debug["leaks_removed"] += leaks
                continue
            steps.append(normalize(s).strip())
        if technical and not any("technical team" in s.lower() for s in [summary, *steps]):
            summary = summary.rstrip(".") + ". " + NEUTRAL_TECH_SUMMARY
        solution = {"summary": summary, "steps": steps, "audience": "client"}

    technical_solution = None
    if technical:
        technical_solution = {
            "root_cause_hypothesis": d.technical_root_cause or "Unknown; needs technical investigation.",
            "fix_steps": d.technical_fix_steps or ["Reproduce the problem and inspect the logs for the reported error."],
            "affected_components": d.affected_components,
        }

    pred = {
        "ticket_id": ticket_id,
        "solvable_by_ai": {"value": bool(d.solvable), "confidence": 0.0, "reason": d.solvable_reason[:400]},
        "clarity": {
            "is_clear": bool(d.is_clear),
            "missing_information": [] if d.is_clear else list(d.missing_information),
            "suggested_rewrite": None if d.is_clear else (d.suggested_rewrite or "Please describe the exact error, the record number and the steps you took."),
        },
        "classification": {"module": module},
        "requires_technical_team": technical,
        "visibility": visibility,
        "solution": solution,
        "technical_solution": technical_solution,
        "citations": citations,
        "similar_ticket_ids": similar,
    }
    return pred, debug


def manual_fallback(ticket_id: str, reason: str) -> dict:
    """Prediction used when processing fails: route to a person, never crash, never skip."""
    return {
        "ticket_id": ticket_id,
        "solvable_by_ai": {"value": False, "confidence": 0.0, "reason": reason[:400]},
        "clarity": {"is_clear": False, "missing_information": ["ticket could not be processed automatically"],
                    "suggested_rewrite": "Please resend the ticket with the subject, the exact error and the record number."},
        "classification": {"module": "other"},
        "requires_technical_team": False,
        "visibility": "manual",
        "solution": None,
        "technical_solution": None,
        "citations": [],
        "similar_ticket_ids": [],
        "confidence": 0.0,
    }
