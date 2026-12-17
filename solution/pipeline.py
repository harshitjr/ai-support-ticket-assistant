"""One ticket in, one prediction out. Never raises: any failure becomes a 'manual' prediction."""
from __future__ import annotations

import sys
import time

from . import config, confidence, rules
from .analyse import BadLLMOutput, analyse, enforce_no_guessing
from .guardrails import LeakScanner, build_prediction, manual_fallback
from .ingest import extract
from .llm import GroqLLM, LLMError, cost
from .retrieve import Retriever


class Assistant:
    def __init__(self, index_dir=config.INDEX_DIR, use_llm: bool = config.LLM_ENABLED):
        self.retriever = Retriever(index_dir)
        self.retriever.warm_up()                       # load the embedding model once, before timing tickets
        self.scanner = LeakScanner(self.retriever.dev_terms)
        self.llm = None
        if use_llm:
            try:
                self.llm = GroqLLM()
            except LLMError as e:
                print(f"[assistant] LLM disabled: {e}; using rules only", file=sys.stderr)
        self.mode = f"groq:{config.LLM_MODEL}" if self.llm else "rules-only"
        self._expected_tokens = 3000

    @staticmethod
    def _apply_kb_routing(d, r, debug: dict) -> None:
        """If every source the model says applies is a past ticket that our team routed outside
        ERP support (training, quotes, projects, hardware), the ticket goes to a person."""
        applies = [c["id"] for c in d.evidence_check if c["applies"]]
        if not d.solvable or not applies:
            return
        cands = [r.get(sid) for sid in applies]
        if all(c is not None and c.source_type == "ticket" and c.best.meta.get("non_support") for c in cands):
            d.solvable = False
            d.solvable_reason = (f"Matches past request(s) {', '.join(applies)} that were routed outside ERP support; "
                                 "a person will handle it.")
            debug["routed_by_kb_precedent"] = applies

    def predict(self, ticket: dict) -> dict:
        # Free-tier quota wait happens BEFORE the ticket is received by the pipeline
        # (queue time); it is reported separately in debug.quota_wait_s.
        quota_wait = self.llm.pace(self._expected_tokens) if self.llm else 0.0
        t0 = time.monotonic()
        deadline = t0 + config.TICKET_BUDGET_S
        tid = str(ticket.get("ticket_id") or "UNKNOWN") if isinstance(ticket, dict) else "UNKNOWN"
        tok_in = tok_out = 0
        model = self.mode
        debug: dict = {"quota_wait_s": round(quota_wait, 2)} if quota_wait else {}
        try:
            f = extract(ticket)
            r = self.retriever.search(f)
            rule_d = rules.decide(f, r)
            d = rule_d
            if self.llm:
                try:
                    d, res = analyse(self.llm, f, r, deadline)
                    tok_in, tok_out = res.input_tokens, res.output_tokens
                    if not res.cached:
                        self._expected_tokens = max(2000, tok_in + tok_out)
                    else:
                        model = f"{self.mode} (cached)"
                except (LLMError, BadLLMOutput) as e:
                    model = f"rules-fallback ({self.mode} failed)"
                    debug["llm_error"] = str(e)[:300]
            if d.origin == "llm":
                self._apply_kb_routing(d, r, debug)
            if d.no_documented_answer:
                d.used_source_ids = []
            elif d.solvable and not d.used_source_ids and not d.evidence_check:
                d.used_source_ids = list(rule_d.used_source_ids)
            if d.origin == "llm" and enforce_no_guessing(d):
                debug["guess_blocked"] = True
            # Deterministic clarity floor: if the customer explicitly says they lack something
            # ("I don't have the file", "not sure which list"), the ticket is unclear.
            if d.origin == "llm" and d.is_clear and rules.says_information_missing(f):
                d.is_clear = False
                d.missing_information = rule_d.missing_information or rules.missing_information(f, None) \
                    or ["exact error message", "document or record number"]
                d.suggested_rewrite = d.suggested_rewrite or rules.suggested_rewrite(f, d.module, d.missing_information)
                d.public_steps.insert(0, "Please send: " + "; ".join(d.missing_information) + ".")
                debug["clarity_overridden_by_rules"] = True

            pred, gdebug = build_prediction(tid, d, r, self.scanner, self.retriever.source_ids)
            conf, solv_conf, expl = confidence.score(d, rule_d, r, f)
            pred["solvable_by_ai"]["confidence"] = solv_conf
            pred["confidence"] = conf
            debug.update(gdebug)
            debug.update({
                "decided_by": d.origin,
                "confidence_parts": expl,
                "no_documented_answer": d.no_documented_answer,
                "evidence_check": d.evidence_check,
                "error_codes": f.error_codes,
                "injection_flags": f.injection_flags,
                "retrieved": [{"id": c.source_id, "score": round(c.score, 3), "dense": round(c.dense, 3),
                               "code_match": c.code_match} for c in r.candidates[:6]],
                "rules_opinion": {"solvable": rule_d.solvable, "is_clear": rule_d.is_clear,
                                  "technical": rule_d.requires_technical_team, "module": rule_d.module,
                                  "sources": rule_d.used_source_ids},
            })
        except Exception as e:  # never skip a ticket
            pred = manual_fallback(tid, f"Automatic analysis failed ({type(e).__name__}); routed to a person.")
            debug["error"] = f"{type(e).__name__}: {str(e)[:300]}"
            model = f"error ({self.mode})"

        pred["telemetry"] = {
            "latency_ms": round((time.monotonic() - t0) * 1000, 1),
            "input_tokens": tok_in,
            "output_tokens": tok_out,
            "cost_usd": round(cost(tok_in, tok_out), 6),
            "model": model,
        }
        pred["debug"] = debug
        return pred
