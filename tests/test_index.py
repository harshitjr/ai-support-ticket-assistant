"""`index` must be repeatable, and evaluation data must never enter the knowledge base."""
import json
from pathlib import Path

import numpy as np
import pytest

from solution import config
from solution.index import build
from solution.kb import load_past_tickets, split_solution

ROOT = Path(__file__).resolve().parents[1]


def test_index_is_repeatable(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    build(config.DEFAULT_TICKETS, a)
    build(config.DEFAULT_TICKETS, b)
    for name in ("chunks.json", "dev_terms.json", "manifest.json"):
        assert (a / name).read_bytes() == (b / name).read_bytes(), name
    assert np.allclose(np.load(a / "embeddings.npy"), np.load(b / "embeddings.npy"), atol=1e-5)


def test_practice_file_is_refused_as_kb():
    with pytest.raises(ValueError):
        load_past_tickets(ROOT / "data" / "tickets" / "practice_tickets.json")


def test_kb_has_no_practice_ids(assistant):
    practice = json.loads((ROOT / "data" / "tickets" / "practice_tickets.json").read_text(encoding="utf-8"))
    ids = {it["input"]["ticket_id"] for it in practice}
    assert not ids & assistant.retriever.source_ids


def test_split_solution():
    pub, dev = split_solution("The run was blocked. Assigned developer only: clear VAL_LOCK. Then test.")
    assert pub == "The run was blocked." and dev == "clear VAL_LOCK. Then test."
    assert split_solution("Plain fix.") == ("Plain fix.", "")
