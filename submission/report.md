---
candidate_name: "Harshit Rajoriya"
github_repo: "https://github.com/harshitjr/ai-support-ticket-assistant"
llm_models: ["Groq, openai/gpt-oss-120b, (evidence check, decides clarity, module)"]
embedding_model: "BAAI/bge-small-en-v1.5"
retrieval: "Hybrid BM25 + dense vectors + error-code/version boosts, merged with RRF"
storage: ["JSON files", "NumPy .npy"]
extensions_built: [mcp, smarter_retrieval, safety, better_testing]
avg_cost_usd_per_ticket: 0.0013
p95_latency_seconds: 2.547
---

# Report

## 1. Summary
Built an AI support ticket assistant. It takes a support ticket as input and analyses and produces a few details such as can AI handle it, is it clear, which module, does it need a developer, a cited solution, a confidence score, cost and time. Strongest aspect is that it doesn't hallucinate when there is no answer in KB, a low confidence score leads to review flag for staff, 0 of 6 invented fixes on the dev trap tickets.

## 2. Architecture
```mermaid
flowchart LR
  A[New ticket] --> B[Extract features such as error codes, version, injection flags]
  B --> C[Hybrid retrieval: BM25, dense search and boosts]
  C --> D[Rules opinion, it is also the fallback if LLM fails]
  D --> E[LLM evidence check, then the decision]
  E --> F[Code checks]
  F --> G[Guardrails]
  G --> H[Prediction]
```
Following T-20003

1. Input: "One click gives two order numbers after a slow save on 9.2.6." The customer chose module finance
2. Extract: version 9.2.6, no error code, no injection
3. Retrieval: T-10043 ranked top (0.833)
4. Rules opinion: solvable, clear, technical, sales, T-10043
5. LLM evidence check: T-10043 applies
6. Decision: solvable, clear, sales (corrected), developer needed
7. Code checks: Evidence rule, KB routing all passed
8. Guardrails: developer fix (HF-9.2.6-044) put only in technical_solution
9. Output: visibility technical_restricted, confidence 0.6567, cost $0.001368, 2.34 s

In earlier version, without code and evidence checks, by directly sending the evidence to an LLM, the LLM hallucinated fixes and leaks were possible.

Environment: Windows 11 laptop, Python 3.12.10, Groq free tier, openai/gpt-oss-120b.

## 3. How it decides

R1

LLM (prompts.py): Calls existing ERP bugs or how-tos solvable. Sends training, new features, quotes, outside hardware or migrations to people.

KB routing (pipeline.py): Hands off to a person if every matching old ticket has non_support.

Fallback (rules.py): Uses word patterns across 6 non-support types.

R2

Detection: The LLM flags vague or incomplete tickets and a code rule overrides it to "unclear" on missing-item words while adding a "Please send" prompt.

Handling: Lists missing items, gives a rewrite idea, shares a rough answer and lowers confidence by 0.15.

Result: Flipped T-20004, T-20005, and T-20015, caught T-20001 (no bank file). F1 is 0.9091 (missed T-20016).

R4

LLM: Marks developer for hotfixes, server fixes and restarts. Skips settings, permissions, and approvals. One dev sub-issue makes the whole ticket technical.

Signals and fallback: Prefers matches with resolved_by_role: developer or dev notes, in case of fallback rules decide.

Result: Sent T-20003, T-20004, T-20011, and T-20014 to devs (F1: 1.0).

R5

Indexing (kb.py): Splits past fixes at "Assigned developer only:" and saves dev words in dev_terms.json.

Guardrails (guardrails.py): Keeps solution public, checks Unicode-normalized text against the blocklist, and drops action lines.

Viewing (view.py): Uses an allow-list, scrubs public text again, avoids LLM imports, only shows technical_solution to the exact assigned dev, and ignores prompt injections in ticket text.

Proof: 0 leaks in 256 views; 73 tests pass.

## 4. Finding the right sources

What gets searched (kb.py, index.py): 60 past tickets (public text only) and 75 module-note lines.

How it searches (retrieve.py): Combines BM25 (stemmed, synonyms) and bge-small dense vectors with RRF. Adds boosts for error codes, versions, and subject words, runs per-sentence queries, and sends the top 8 to the LLM evidence check.

Results on 15 practice tickets that have gold sources:

| Method | Hit@1 | Hit@3 | Hit@8 |
|---|---|---|---|
| BM25 only | 13/15 | 15/15 | 15/15 |
| Dense only | 12/15 | 14/15 | 15/15 |
| Full system | 13/15 | 15/15 | 15/15 |
| RRF (no boosts) | 14/15 | 15/15 | 15/15 |

On T-20007, per-sentence queries (not the boosts) let one shared word pull an unrelated ticket ahead of the right one, and the evidence check filtered it out.

Hybrid search covers gaps: T-20002 needed BM25 (INV-SER-014), T-20007 needed dense meaning. All methods hit 15/15 at top 8, so filtering matters most. The LLM evidence check lifts citation hit rate from 0.8667 (rules only) to 1.0, skipping lookalike T-10009 for MOD-PROCUREMENT on T-20009.

## 5. Techniques and why

| Technique | Simpler option | Why I chose it | Evidence |
| --- | --- | --- | --- |
| Evidence check + code checks against made-up answers | Trust raw LLM output | Retrieval always returns something, so LLMs borrow fixes from nearby matches | T-20018/19/20 now abstain instead of inventing fixes; dev traps dropped from 3/6 to 0/6; hedge rule caught T-20019 |
| Code-enforced privacy | Prompt-only privacy rules | The brief requires app logic, and prompt injection can bypass instructions | 0 leaks in 256 views (32 x 8); injection text ignored; 73 tests pass |
| Hybrid retrieval (smarter_retrieval) | BM25 only or dense only | Single methods miss different tickets (see Section 4 table) | Hit@1: BM25 13/15, dense 12/15, RRF 14/15; T-20002 needed BM25, T-20007 needed dense |
| MCP server (mcp) | CLI only | Lets AI clients like Claude Desktop or IDE agents search KB and triage directly | Manual check: search_kb on T-20003 returned T-10043 first; injected analyse_ticket stayed escalated with no HF-9.2.6-044 or so-save-handler (no automated MCP test in tests/) |
| Extra tests + unit tests (better_testing) | Practice set (20 tickets) only | Practice tuning inflates scores; traps and calibration checks are needed as it is not calibrated yet | 28 dev tickets (tests/devset.json, 6 traps); clarity F1 0.4615 -> 1.0; 73 unit tests; avg confidence 0.591 (right) vs 0.65 (wrong) |

## 6. Results

| Metric | Value on practice_tickets |
|---|---|
| solvability_accuracy | 1.0 |
| clarity_f1 | 0.9091 |
| technical_routing_f1 | 1.0 |
| citation_hit_rate | 1.0 |
| avg_cost_usd_per_ticket | 0.0013 |
| p95 latency | 2.547 s, against the 15 s target |
| how latency was measured | Per-ticket latency is timed inside predict from receipt to output (covering retrieval, LLM call, and checks), excluding free-tier quota waits |

T-20016 (actual miss): Workshop quote routed to manual (good), but marked sales instead of other and clear instead of unclear (0.65 confidence). Causes: LLM ties quotes to sales; "still deciding" wasn't in the clarity floor (removed to avoid tuning on practice data). Drives clarity F1 to 0.9091 and module accuracy to 0.95. Fixes: default manual tickets to other, handle undecided phrasing, test on unseen tickets.

T-20009 (lookalike trap): Shares PRC-GR-055 with T-10009, which kept extra goods instead of returning them. Rules baseline picked T-10009; the LLM evidence check rejected it and cited MOD-PROCUREMENT. Fix: add a reranker or lower error-code boost weight when text conflicts.

T-20019 (near miss): Store total 63 vs. shelf sum 59 has no documented fix. v1 guessed a stock-value run; final run's evidence check still kept T-10012, but the no-guessing rule blocked it (guess_blocked: True). Fix: stricter fact-matching in evidence checks.

Extra test set: 28 self-written dev tickets (tests/devset.json, 6 traps); invented fixes dropped from 3/6 to 0/6, dev clarity F1 rose 0.4615 -> 1.0 (optimistic since tuned on dev).

## 7. Limitations and next steps

Limits: Practice scores are optimistic; confidence is uncalibrated (0.591 right vs 0.65 wrong). T-20016 missed undecided clarity and chose sales. Evidence checks can be fooled (T-20019), per-sentence queries add noise (T-20007), KB is small (60 tickets), English-only regexes, no MCP tests, single provider (Groq), and free-tier rate limits hit 380s of wait in one batch.

Next week: Calibrate confidence, add a reranker, downweight sentence queries, tighten evidence matching, default manual tickets to other, build an untuned test set + MCP tests, cache/route easy tickets to gpt-oss-20b, and add human review gates.

Assumptions: Cost uses Groq list rates ($0.33/$0.71 per 1M) despite $0 paid; latency excludes quota_wait_s; dev-only is post-"Assigned developer only:"; exact case-sensitive dev match; MCP gets support view; unclear tickets give partial answers + rewrites; analyse input module and change if needed.
