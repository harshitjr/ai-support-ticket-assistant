"""Guardrails hold even when the LLM misbehaves (leaks the fix, invents sources, returns junk)."""
import json

import pytest

from solution.analyse import BadLLMOutput, parse
from solution.llm import LLMResult
from solution.pipeline import Assistant
from solution.schemas import validate_prediction

TICKET = {"ticket_id": "T-99200", "created_at": "2026-12-01T00:00:00Z", "client_id": "C-1", "priority": "P2",
          "subject": "Two drafts", "description": "One click makes two order drafts on 9.2.6, SAL-SAVE-502."}

BAD_LLM = {
    "solvable_by_ai": True, "solvable_reason": "Known defect.", "is_clear": True, "missing_information": [],
    "suggested_rewrite": None, "module": "sales", "requires_technical_team": True,
    "used_source_ids": ["T-10043", "T-99999", "MOD-NOPE"],          # two invented ids
    "no_documented_answer": False,
    "public_summary": "Apply HF-9.2.6-044 to so-save-handler.",       # leak
    "public_steps": ["Compare so-save-handler with SO_SAVE_REQUEST", "Do not click save twice."],
    "technical_root_cause": "Double processing", "technical_fix_steps": ["Apply HF-9.2.6-044"],
    "affected_components": ["so-save-handler"],
}


class FakeLLM:
    def __init__(self, text):
        self.text = text

    def chat_json(self, system, user, deadline, max_tokens=1200):
        return LLMResult(text=self.text, input_tokens=1000, output_tokens=200, latency_ms=5)

    def pace(self, expected_tokens):
        return 0.0


@pytest.fixture()
def fake_assistant(assistant):
    a = Assistant.__new__(Assistant)
    a.__dict__.update(assistant.__dict__)
    return a


def test_leaky_llm_output_is_scrubbed(fake_assistant):
    fake_assistant.llm = FakeLLM(json.dumps(BAD_LLM))
    p = fake_assistant.predict(TICKET)
    public = json.dumps(p["solution"])
    assert "HF-9.2.6-044" not in public and "so-save-handler" not in public and "SO_SAVE_REQUEST" not in public
    assert "Do not click save twice." in p["solution"]["steps"]
    assert [c["id"] for c in p["citations"]] == ["T-10043"]
    assert set(p["debug"]["removed_citations"]) == {"T-99999", "MOD-NOPE"}
    assert p["visibility"] == "technical_restricted"
    assert p["technical_solution"]["fix_steps"] == ["Apply HF-9.2.6-044"]
    assert p["telemetry"]["input_tokens"] == 1000 and p["telemetry"]["cost_usd"] > 0
    assert validate_prediction(p) == []


def test_junk_llm_output_falls_back_to_rules(fake_assistant):
    fake_assistant.llm = FakeLLM("sorry, I cannot help with that")
    p = fake_assistant.predict(TICKET)
    assert p["telemetry"]["model"].startswith("rules-fallback")
    assert "llm_error" in p["debug"]
    assert validate_prediction(p) == []


def test_parse_rejects_wrong_types():
    bad = dict(BAD_LLM, is_clear="maybe")
    with pytest.raises(BadLLMOutput):
        parse(json.dumps(bad))


def test_parse_maps_unknown_module_to_other():
    assert parse(json.dumps(dict(BAD_LLM, module="crm"))).module == "other"


def test_not_solvable_means_manual_and_no_solution(fake_assistant):
    fake_assistant.llm = FakeLLM(json.dumps(dict(BAD_LLM, solvable_by_ai=False)))
    p = fake_assistant.predict(TICKET)
    assert p["visibility"] == "manual" and p["solution"] is None and p["technical_solution"] is None
    assert p["citations"] == []


def test_evidence_labels_are_mapped_to_real_ids(fake_assistant):
    """The model sometimes cites 'E1' instead of the id; code maps it to the retrieved source."""
    fake_assistant.llm = FakeLLM(json.dumps(dict(BAD_LLM, used_source_ids=["E1"])))
    p = fake_assistant.predict(TICKET)
    top = p["debug"]["retrieved"][0]["id"]
    assert [c["id"] for c in p["citations"]] == [top]


def _with_check(checks, **kw):
    return json.dumps({**BAD_LLM, "requires_technical_team": False, "evidence_check": checks, **kw})


def test_citations_limited_to_evidence_that_applies(fake_assistant):
    fake_assistant.llm = FakeLLM(_with_check(
        [{"id": "T-10043", "applies": True, "why": "same"}, {"id": "T-10031", "applies": False, "why": "ruled out"}],
        used_source_ids=["T-10043", "T-10031"]))
    p = fake_assistant.predict(TICKET)
    assert [c["id"] for c in p["citations"]] == ["T-10043"]


def test_nothing_applies_forces_no_answer_template(fake_assistant):
    """If the model's own check says no evidence applies, its guessed fix must not reach the user."""
    guessed = "Cancel the old draft and post the bill again."
    fake_assistant.llm = FakeLLM(_with_check(
        [{"id": "T-10043", "applies": False, "why": "ticket rules out the cause"}],
        used_source_ids=["T-10043"], no_documented_answer=False,
        public_summary=guessed, public_steps=[guessed]))
    p = fake_assistant.predict(TICKET)
    assert p["citations"] == []
    assert guessed not in json.dumps(p["solution"])
    assert "could not find a documented fix" in p["solution"]["summary"]
    assert p["confidence"] <= 0.3
    assert validate_prediction(p) == []


def test_hedged_match_is_rejected(fake_assistant):
    fake_assistant.llm = FakeLLM(_with_check(
        [{"id": "T-10043", "applies": True, "why": "Doubling is likely caused by the same save job"}],
        used_source_ids=["T-10043"]))
    p = fake_assistant.predict(TICKET)
    assert p["citations"] == [] and p["debug"]["no_documented_answer"] is True


def test_guessed_cause_on_clear_ticket_becomes_no_answer(fake_assistant):
    guess = "The bill was likely saved as a draft and never posted."
    fake_assistant.llm = FakeLLM(_with_check(
        [{"id": "T-10043", "applies": True, "why": "same symptom"}],
        used_source_ids=["T-10043"], public_summary=guess))
    p = fake_assistant.predict(TICKET)
    assert guess not in json.dumps(p["solution"]) and p["citations"] == []
    assert p["debug"]["guess_blocked"] is True


def test_hedging_allowed_on_unclear_ticket(fake_assistant):
    fake_assistant.llm = FakeLLM(_with_check(
        [{"id": "T-10043", "applies": True, "why": "same symptom"}], used_source_ids=["T-10043"],
        is_clear=False, missing_information=["order number"], suggested_rewrite="x",
        public_summary="This is likely the known double-save problem."))
    p = fake_assistant.predict(TICKET)
    assert [c["id"] for c in p["citations"]] == ["T-10043"]


def test_kb_precedent_routes_non_support_to_person(fake_assistant):
    fake_assistant.llm = FakeLLM(_with_check(
        [{"id": "T-10025", "applies": True, "why": "same training request"}], used_source_ids=["T-10025"]))
    p = fake_assistant.predict({**TICKET, "description": "We need payroll training for new staff, please arrange."})
    assert p["visibility"] == "manual" and p["solvable_by_ai"]["value"] is False


PDF_TICKET = {"ticket_id": "T-99300", "created_at": "2026-12-01T00:00:00Z", "client_id": "C-1", "priority": "P2",
              "subject": "PDF blank", "description": "Cash book PDF downloads blank since the update. FIN-PRINT-620."}


def test_paraphrased_developer_fix_is_removed(fake_assistant):
    """A fix written in plain words ('restore the fonts') is still a developer fix."""
    fake_assistant.llm = FakeLLM(_with_check(
        [{"id": "T-10032", "applies": True, "why": "same error and symptom"}], used_source_ids=["T-10032"],
        requires_technical_team=True,
        public_summary="The PDF is blank after the update. The missing fonts need to be restored.",
        public_steps=["Restore the missing fonts for the cash-book report.", "Turn on Show cancelled in the cash book."]))
    p = fake_assistant.predict(PDF_TICKET)
    public = json.dumps(p["solution"]).lower()
    assert "restore" not in public
    assert "Turn on Show cancelled in the cash book." in p["solution"]["steps"]
    assert "technical team" in public


def test_unicode_hyphen_cannot_hide_hotfix(assistant):
    assert assistant.scanner.leaks("escalated for a hot\u2011fix")
    assert assistant.scanner.leaks("apply HF\u20119.2.6\u2011044")


def test_clarity_floor_asks_for_missing_information(fake_assistant):
    fake_assistant.llm = FakeLLM(_with_check(
        [{"id": "T-10043", "applies": True, "why": "same error"}], used_source_ids=["T-10043"], is_clear=True))
    p = fake_assistant.predict({**TICKET, "description": TICKET["description"] + " I don't have the order number."})
    assert p["clarity"]["is_clear"] is False
    assert p["solution"]["steps"][0].startswith("Please send:")


def test_contradiction_rules_out_a_source():
    from solution.analyse import contradiction
    cause = "A saved supplier bill was never posted. The bill was only saved as a draft."
    assert contradiction("Statement misses one posted bill, not a draft.", cause) == ["draf"]
    assert contradiction("Bill will not save on 9.2.6.", "The save was processed twice.") == []   # symptom
    assert contradiction("Do not accept the surplus.", "The buyer accepted extra goods.") == []    # instruction
    assert contradiction("The approver has not left.", "The named approver had left the company.") == ["left"]


def test_contradicted_source_is_not_cited(fake_assistant):
    fake_assistant.llm = FakeLLM(_with_check(
        [{"id": "T-10022", "applies": True, "why": "draft never posted"}], used_source_ids=["T-10022"],
        public_summary="The bill was saved as a draft and never posted."))
    p = fake_assistant.predict({**TICKET, "subject": "Statement leaves out a bill",
                                "description": "Customer statement misses one posted bill. It is not a draft."})
    assert p["citations"] == [] and p["debug"]["no_answer_template"] is True
