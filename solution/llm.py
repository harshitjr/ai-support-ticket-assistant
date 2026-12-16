"""Groq client with a hard time budget, rate-limit handling, pacing and token/cost accounting."""
from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass

from . import config


class LLMError(RuntimeError):
    pass


@dataclass
class LLMResult:
    text: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    cached: bool = False

    @property
    def cost_usd(self) -> float:
        return cost(self.input_tokens, self.output_tokens)


def cost(input_tokens: int, output_tokens: int) -> float:
    return (input_tokens * config.PRICE_IN_PER_M + output_tokens * config.PRICE_OUT_PER_M) / 1_000_000


def _duration_s(v: str | None) -> float:
    """Parses Groq reset headers such as '3.9s', '1m2.5s', '250ms'."""
    if not v:
        return 0.0
    total = 0.0
    for num, unit in re.findall(r"([\d.]+)(ms|h|m|s)", v):
        total += float(num) * {"ms": 0.001, "s": 1, "m": 60, "h": 3600}[unit]
    return total


class GroqLLM:
    def __init__(self, model: str = config.LLM_MODEL, api_keys: list[str] | None = None):
        keys = api_keys if api_keys is not None else config.GROQ_API_KEYS
        if not keys:
            raise LLMError("GROQ_API_KEY is not set")
        from groq import Groq

        self.model = model
        self.clients = [Groq(api_key=k, max_retries=0, timeout=config.LLM_TIMEOUT_S) for k in keys]
        self.active = 0
        self.client = self.clients[0]
        self.remaining_tokens: int | None = None
        self.token_limit: int | None = None
        self.tokens_reset_at = 0.0
        self.cache_dir = config.CACHE_DIR / "llm"

    # --- pacing: called BEFORE a ticket's clock starts -------------------------
    def pace(self, expected_tokens: int) -> float:
        """Sleeps until the per-minute token budget likely has room. Returns seconds waited."""
        if not config.LLM_PACE or self.remaining_tokens is None:
            return 0.0
        if self.remaining_tokens >= expected_tokens:
            return 0.0
        limit = self.token_limit or 8000
        refill_per_s = limit / 60.0
        need = expected_tokens - self.remaining_tokens
        wait = max(need / refill_per_s, self.tokens_reset_at - time.monotonic() if need > 0 else 0)
        wait = min(wait, 65.0)
        time.sleep(wait)
        self.remaining_tokens = None        # unknown until the next response
        return wait

    def _next_key(self) -> bool:
        """Switches to the next API key, if there is one that has not been tried yet."""
        if self.active + 1 >= len(self.clients):
            return False
        self.active += 1
        self.client = self.clients[self.active]
        self.remaining_tokens = None
        return True

    def _remember_limits(self, headers) -> None:
        try:
            self.remaining_tokens = int(headers.get("x-ratelimit-remaining-tokens"))
            self.token_limit = int(headers.get("x-ratelimit-limit-tokens"))
            self.tokens_reset_at = time.monotonic() + _duration_s(headers.get("x-ratelimit-reset-tokens"))
        except (TypeError, ValueError):
            pass

    # --- the call ------------------------------------------------------------------
    def chat_json(self, system: str, user: str, deadline: float, max_tokens: int = 2500) -> LLMResult:
        """One JSON-mode chat call. Retries rate limits / transient errors while time remains."""
        import groq

        key = hashlib.sha256(json.dumps([self.model, config.LLM_REASONING_EFFORT, system, user]).encode()).hexdigest()
        cache_file = self.cache_dir / f"{key}.json"
        if config.LLM_CACHE and cache_file.exists():
            d = json.loads(cache_file.read_text(encoding="utf-8"))
            return LLMResult(d["text"], d["input_tokens"], d["output_tokens"], 0.0, cached=True)

        extra = {"reasoning_effort": config.LLM_REASONING_EFFORT} if "gpt-oss" in self.model else {}
        attempt = 0
        while True:
            attempt += 1
            remaining = deadline - time.monotonic()
            if remaining < 1.0:
                raise LLMError("time budget exhausted before the LLM answered")
            t0 = time.monotonic()
            try:
                raw = self.client.chat.completions.with_raw_response.create(
                    model=self.model,
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                    temperature=0,
                    max_tokens=max_tokens,
                    response_format={"type": "json_object"},
                    timeout=min(config.LLM_TIMEOUT_S, remaining),
                    **extra,
                )
            except groq.RateLimitError as e:
                wait = _retry_after(e) or 2.0 * attempt
                if time.monotonic() + wait + 1.0 > deadline and self._next_key():
                    continue                       # this key is exhausted for now: try the next one
                if attempt >= 4 or time.monotonic() + wait + 1.0 > deadline:
                    raise LLMError(f"rate limited (retry after {wait:.1f}s)") from e
                time.sleep(wait)
                continue
            except (groq.APITimeoutError, groq.APIConnectionError, groq.InternalServerError) as e:
                if attempt >= 2:
                    raise LLMError(f"LLM unavailable: {type(e).__name__}") from e
                continue
            except groq.APIStatusError as e:
                raise LLMError(f"LLM error {e.status_code}: {str(e)[:200]}") from e
            self._remember_limits(raw.headers)
            resp = raw.parse()
            usage = resp.usage
            result = LLMResult(
                text=resp.choices[0].message.content or "",
                input_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
                output_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
                latency_ms=(time.monotonic() - t0) * 1000,
            )
            if config.LLM_CACHE:
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                cache_file.write_text(json.dumps({"text": result.text, "input_tokens": result.input_tokens,
                                                  "output_tokens": result.output_tokens}), encoding="utf-8")
            return result


def _retry_after(e) -> float | None:
    try:
        v = e.response.headers.get("retry-after")
        return float(v) if v else None
    except Exception:
        return None
