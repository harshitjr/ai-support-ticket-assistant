"""Internal data shapes and the prediction schema check."""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from . import config

MODULE_CHOICES = config.MODULES + ["other"]


@dataclass
class Decision:
    """What the analyser (LLM or rules) decided. Guardrails turn this into a prediction."""
    solvable: bool
    solvable_reason: str
    is_clear: bool
    missing_information: list[str]
    suggested_rewrite: str | None
    module: str
    requires_technical_team: bool
    used_source_ids: list[str]
    no_documented_answer: bool
    public_summary: str
    public_steps: list[str]
    technical_root_cause: str | None = None
    technical_fix_steps: list[str] = field(default_factory=list)
    affected_components: list[str] = field(default_factory=list)
    evidence_check: list[dict] = field(default_factory=list)   # [{id, applies, why}] from the LLM
    origin: str = "rules"           # "llm" | "rules"


def load_prediction_schema() -> dict:
    return json.loads((config.DATA_DIR / "schema" / "prediction.schema.json").read_text(encoding="utf-8"))


def validate_prediction(pred: dict) -> list[str]:
    """Returns a list of schema errors (empty = valid)."""
    import jsonschema

    v = jsonschema.Draft202012Validator(load_prediction_schema())
    return [f"{'/'.join(map(str, e.path))}: {e.message}" for e in v.iter_errors(pred)]
