import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def assistant():
    """Rules-only assistant: deterministic, offline, no API key needed."""
    from solution.pipeline import Assistant

    return Assistant(use_llm=False)


@pytest.fixture(scope="session")
def all_inputs():
    items = json.loads((ROOT / "tests" / "devset.json").read_text(encoding="utf-8"))
    items += json.loads((ROOT / "data" / "tickets" / "practice_tickets.json").read_text(encoding="utf-8"))
    return [it["input"] for it in items]


@pytest.fixture(scope="session")
def predictions(assistant, all_inputs):
    return [assistant.predict(t) for t in all_inputs]
