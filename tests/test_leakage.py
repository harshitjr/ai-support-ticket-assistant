"""No developer-only vocabulary may appear in any public field of any prediction."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _public_text(p: dict) -> str:
    return json.dumps([p.get("solution"), p.get("clarity"), p.get("solvable_by_ai"),
                       [c.get("quote") for c in p.get("citations") or []]])


def test_no_leak_in_rules_predictions(assistant, predictions):
    for p in predictions:
        assert not assistant.scanner.leaks(_public_text(p)), p["ticket_id"]


def test_no_leak_in_saved_llm_runs(assistant):
    """Also checks any prediction files produced by real (LLM) runs, if present."""
    files = list((ROOT / "runs").glob("*.jsonl")) if (ROOT / "runs").exists() else []
    for f in files:
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                p = json.loads(line)
                assert not assistant.scanner.leaks(_public_text(p)), f"{f.name}: {p['ticket_id']}"


def test_dev_terms_cover_known_secrets(assistant):
    terms = set(assistant.retriever.dev_terms)
    for t in ("HF-9.2.6-044", "SO_SAVE_REQUEST", "valuation-worker", "einv-token-refresher"):
        assert t in terms


def test_public_text_of_kb_has_no_dev_marker(assistant):
    for c in assistant.retriever.chunks:
        assert "assigned developer only" not in c.public_text.lower()
        assert not assistant.scanner.leaks(c.public_text), c.chunk_id


def test_citations_exist_and_were_retrieved(assistant, predictions):
    for p in predictions:
        for c in p["citations"]:
            assert c["id"] in assistant.retriever.source_ids
