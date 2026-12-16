"""Every prediction matches prediction.schema.json and `predict` never skips a ticket."""
import json
import subprocess
import sys
from pathlib import Path

from solution.guardrails import manual_fallback
from solution.schemas import validate_prediction

ROOT = Path(__file__).resolve().parents[1]


def test_predictions_match_schema(predictions):
    for p in predictions:
        assert validate_prediction(p) == [], p["ticket_id"]


def test_consistency_rules(predictions):
    for p in predictions:
        if p["visibility"] == "manual":
            assert p["solution"] is None and p["solvable_by_ai"]["value"] is False
        else:
            assert p["solution"] is not None
        assert (p["technical_solution"] is not None) == p["requires_technical_team"]
        if not p["clarity"]["is_clear"]:
            assert p["clarity"]["suggested_rewrite"]


def test_manual_fallback_matches_schema():
    p = manual_fallback("T-1234", "boom")
    p["telemetry"] = {"latency_ms": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0, "model": "none"}
    assert validate_prediction(p) == []


def test_predict_writes_one_line_per_ticket_even_for_bad_input(tmp_path):
    lines = [
        json.dumps({"ticket_id": "T-77001", "created_at": "2026-12-01T00:00:00Z", "client_id": "C-1",
                    "subject": "Bill cannot post", "description": "FIN-AP-217 on a bill from a closed month."}),
        '{"ticket_id": "T-77002", "subject": broken json',
        json.dumps({"ticket_id": "T-77003", "subject": None, "description": 12345}),   # wrong types
        json.dumps({"ticket_id": "T-77004", "created_at": "x", "client_id": "C-1", "subject": "x" * 50,
                    "description": "a" * 20000}),                                       # very long
    ]
    inp, out = tmp_path / "in.jsonl", tmp_path / "out.jsonl"
    inp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    env = {**__import__("os").environ, "LLM_ENABLED": "off"}
    subprocess.run([sys.executable, "-m", "solution", "predict", "--input", str(inp), "--output", str(out)],
                   cwd=ROOT, check=True, env=env, capture_output=True)
    preds = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert [p["ticket_id"] for p in preds] == ["T-77001", "T-77002", "T-77003", "T-77004"]
    for p in preds:
        assert validate_prediction(p) == []
