# AI Support Ticket Assistant

Triage assistant for ERP support tickets. For every ticket it decides whether AI can handle it, whether the ticket is clear, which module it belongs to and whether a developer is needed. It then proposes a solution grounded in past tickets and module notes, and keeps developer-only fixes private through application code.

The original assignment brief is preserved in [ASSIGNMENT.md](ASSIGNMENT.md). The written report is in [submission/report.md](submission/report.md).

## Setup (from a fresh clone)

Requires **Python 3.12** (tested with 3.12.10 on Windows 11; 3.11 should also work).

```bash
python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # then put your Groq key in .env (GROQ_API_KEY=...)
```

The first `index` run downloads the local embedding model (`BAAI/bge-small-en-v1.5`, about 130 MB) into `.cache/`.

Without a `GROQ_API_KEY` the system still runs in **rules-only mode** (no LLM, cost 0). Set `LLM_ENABLED=off` to force that mode.

## Commands

All commands run from the repository root (see [docs/BUILD.md](docs/BUILD.md)).

```bash
# 1. Build the search index (repeatable: same input -> same files in index/)
python -m solution index --tickets data/tickets/past_tickets.json

# 2. Analyse a JSONL file of tickets
python scripts/make_input.py data/tickets/practice_tickets.json practice_input.jsonl   # helper: gold file -> input JSONL
python -m solution predict --input practice_input.jsonl --output predictions.jsonl

# 3. Compute the 5 metrics and write metrics.json (predictions are also saved to runs/)
python -m solution evaluate --gold data/tickets/practice_tickets.json --out submission/metrics.json

# 4. Show one ticket as a given viewer would see it
python -m solution view --predictions predictions.jsonl --ticket-id T-20003 --role client
python -m solution view --predictions predictions.jsonl --ticket-id T-20003 --role developer --user dev_17 --assigned-to dev_17

# Check the submission format
python validation/validate_submission.py --submission submission/ --predictions predictions.jsonl
```

`evaluate` also prints diagnostics that are not part of `metrics.json`: module accuracy, p50/p95 latency, LLM fallbacks, average confidence of correct vs wrong tickets, and the tickets it got wrong. Add `--verbose` for a per-ticket table.

## How it works

```
ticket -> ingest -> retrieve -> rules (second opinion) -> LLM analyse -> guardrails -> confidence -> prediction
                                                                                         view: role filter (code only)
```

| Step | File | What it does |
|---|---|---|
| Ingest | `solution/ingest.py` | Cleans text, masks emails/phones, extracts error codes and versions, flags prompt-injection phrases. |
| Knowledge base | `solution/kb.py` | Splits module notes into lines/bullets and past tickets into one chunk each. Splits every past solution into public text and **developer-only text** (after "Assigned developer only:"). |
| Index | `solution/index.py` | BM25 tokens + local embeddings, saved to `index/`; also collects developer-only vocabulary (hotfix ids, service and table names) for the leak scanner. |
| Retrieve | `solution/retrieve.py` | Hybrid search: BM25 + embeddings + exact error-code/version links, merged with reciprocal-rank fusion. Each sentence is also searched on its own, so tickets with two problems find a source for each. |
| Rules | `solution/rules.py` | Deterministic decisions (non-support patterns, missing-information phrases, developer-resolved neighbours). Fallback when the LLM fails; also a second opinion. If the customer explicitly says they lack information ("I don't have the file"), the ticket is marked unclear whatever the LLM says. |
| LLM | `solution/analyse.py`, `prompts.py`, `llm.py` | One Groq call per ticket in JSON mode, with the ticket marked as untrusted data and the top 8 evidence items. The model must first fill an `evidence_check` (does each source apply to this ticket, and why). Hard time budget; rate limits are retried only while time remains. |
| Guardrails | `solution/guardrails.py` | Citations must exist, must have been retrieved, and must be marked as applying in the evidence check (hedged reasons such as "likely" are rejected). If nothing applies, the answer becomes a fixed "no documented fix, we will not guess" template, so a guessed fix never reaches the user. Visibility is set by code; developer vocabulary is removed from every public field. |
| Confidence | `solution/confidence.py` | Evidence-based score: retrieval strength, error-code match, clarity, rules-vs-LLM agreement. Capped at 0.30 when there is no documented answer. |
| View | `solution/view.py` | Builds the output from an allow-list. The fix is shown only when `--role developer` and `--user` equals `--assigned-to`. Staff views (not the client's) add a review flag when confidence is below 0.4. Does not import any LLM code. |

Any failure inside the pipeline produces a valid `manual` prediction, so `predict` never skips a ticket.

## Tests

```bash
python -m pytest -q
```

- `test_view_security.py`: every role/user/assignment combination, prompt-injection tickets, tampered prediction files.
- `test_leakage.py`: no developer-only term in any public field (also scans saved LLM runs in `runs/`).
- `test_metrics.py`: metric code against hand-computed values and the F1 special cases.
- `test_index.py`: index repeatability; practice tickets can never enter the knowledge base.
- `test_schema.py`: every prediction matches `prediction.schema.json`; broken input lines still produce output.

`tests/devset.json` holds 28 extra tickets (including 6 "no documented answer" traps) written for development and tuning, so `practice_tickets.json` is used only for the final measurement.

## MCP server (optional)

```bash
python -m solution.mcp_server
```

Exposes `search_kb` and `analyse_ticket` over stdio for Claude Desktop or IDE agents. Example Claude Desktop config:

```json
{"mcpServers": {"erp-tickets": {"command": "<repo>/.venv/Scripts/python", "args": ["-m", "solution.mcp_server"], "cwd": "<repo>"}}}
```

MCP callers are not authenticated developers, so these tools return only public text and the support-staff view.

## Configuration

All settings are environment variables; see [.env.example](.env.example).

| Variable | Default | Meaning |
|---|---|---|
| `GROQ_API_KEY` | (empty) | Groq API key (several allowed, comma-separated); empty means rules-only mode |
| `LLM_MODEL` | `openai/gpt-oss-120b` | Groq model id |
| `LLM_REASONING_EFFORT` | `low` | Reasoning effort for gpt-oss models |
| `LLM_PACE` | `on` | Wait for free-tier token quota before a ticket starts (reported as `debug.quota_wait_s`, not in latency) |
| `LLM_CACHE` | `off` | Development only: reuse identical LLM answers from `.cache/llm` |
| `LLM_ENABLED` | `auto` | `auto`, `on` or `off` |
| `LLM_TIMEOUT_S` / `TICKET_BUDGET_S` | 10 / 13 | Per-call and per-ticket time limits (seconds) |
| `LLM_PRICE_INPUT_PER_M` / `LLM_PRICE_OUTPUT_PER_M` | price table | USD per million tokens, used for `cost_usd` |
| `EMBED_MODEL` | `BAAI/bge-small-en-v1.5` | Local embedding model (fastembed / ONNX) |
| `INDEX_DIR` | `index/` | Where `index` writes and `predict` reads the search index |
| `REVIEW_CONFIDENCE_BELOW` | `0.4` | Staff views flag answers below this confidence for human review (display only) |
| `CANDIDATE_NAME` | | Written into `metrics.json` |

## Repository layout

```
solution/     the package run by `python -m solution`
tests/        pytest suite + devset.json
scripts/      make_input.py helper
data/ docs/ examples/ submission_templates/ validation/   original assignment files (unchanged)
submission/   report.md + metrics.json
```
