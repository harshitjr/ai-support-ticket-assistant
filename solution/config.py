"""All settings in one place. Values come from environment variables (or a .env file)."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


def _float(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    return float(raw) if raw else default


# --- data and index -------------------------------------------------------
DATA_DIR = ROOT / "data"
MODULES_DIR = DATA_DIR / "modules"
DEFAULT_TICKETS = DATA_DIR / "tickets" / "past_tickets.json"
INDEX_DIR = Path(os.getenv("INDEX_DIR", "").strip() or str(ROOT / "index"))
CACHE_DIR = ROOT / ".cache"

MODULES = ["finance", "inventory", "sales", "procurement", "hr_payroll"]

# --- retrieval ------------------------------------------------------------
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
N_EVIDENCE = 8          # evidence items shown to the LLM
RRF_K = 60              # reciprocal-rank-fusion constant

# --- LLM ------------------------------------------------------------------
# One key, or several separated by commas: the client moves to the next key when one hits its limit.
GROQ_API_KEYS = [k.strip() for k in os.getenv("GROQ_API_KEY", "").split(",") if k.strip()]
GROQ_API_KEY = GROQ_API_KEYS[0] if GROQ_API_KEYS else ""
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-120b").strip()
LLM_REASONING_EFFORT = os.getenv("LLM_REASONING_EFFORT", "low").strip()   # gpt-oss models only
_llm_flag = os.getenv("LLM_ENABLED", "auto").strip().lower()
LLM_ENABLED = bool(GROQ_API_KEY) if _llm_flag == "auto" else _llm_flag in ("1", "on", "true", "yes")
LLM_TIMEOUT_S = _float("LLM_TIMEOUT_S", 10.0)
TICKET_BUDGET_S = _float("TICKET_BUDGET_S", 13.0)
# Development only: reuse identical LLM calls from .cache/llm to save free-tier quota.
# Keep it off for measured runs (cached calls are marked in telemetry.model).
LLM_CACHE = os.getenv("LLM_CACHE", "off").strip().lower() in ("1", "on", "true", "yes")
# Wait (outside the per-ticket clock) until the provider's token-per-minute budget has room.
LLM_PACE = os.getenv("LLM_PACE", "on").strip().lower() in ("1", "on", "true", "yes")

# Groq list prices, USD per million tokens (input, output), from
# https://console.groq.com/docs/models (checked 2026-12-16).
# Override with LLM_PRICE_INPUT_PER_M / LLM_PRICE_OUTPUT_PER_M if they change.
PRICE_TABLE = {
    "openai/gpt-oss-120b": (0.33, 0.71),
    "openai/gpt-oss-20b": (0.17, 0.36),
    "qwen/qwen3.8-27b": (0.80, 4.00),
}
_default_price = PRICE_TABLE.get(LLM_MODEL, (0.0, 0.0))
PRICE_IN_PER_M = _float("LLM_PRICE_INPUT_PER_M", _default_price[0])
PRICE_OUT_PER_M = _float("LLM_PRICE_OUTPUT_PER_M", _default_price[1])

# --- viewing --------------------------------------------------------------
# Staff views flag an answer for human review when its confidence is below this value.
# Display only: predictions and metrics do not change.
REVIEW_CONFIDENCE_BELOW = _float("REVIEW_CONFIDENCE_BELOW", 0.4)

# --- reporting ------------------------------------------------------------
CANDIDATE_NAME = os.getenv("CANDIDATE_NAME", "Your Name").strip()
