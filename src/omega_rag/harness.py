"""The agent harness: 

Responsibilities:
  * Structured output  - strict JSON Schema sent to the API, Pydantic validation of the reply.
  * Retries            - exponential backoff with jitter on transient errors (429, 5xx,
                         timeouts, connection drops), honoring Retry-After.
  * Budget             - pre-call worst-case cost/token check against the session budget,
                         post-call accounting from the API's usage numbers.
  * Accounting         - attempts, latency, tokens and cost recorded per call (CallRecord).

"""
from __future__ import annotations

import random
import re
import threading
import time
from dataclasses import dataclass
from typing import TypeVar

import openai
from pydantic import BaseModel, ValidationError
from tenacity import RetryCallState, Retrying, retry_if_exception, stop_after_attempt

from .config import Settings
from .schemas import strict_json_schema

T = TypeVar("T", bound=BaseModel)

TRANSIENT_ERRORS = (openai.RateLimitError, openai.APITimeoutError,
                    openai.APIConnectionError, openai.InternalServerError)


class BudgetExceeded(Exception):
    pass


class ContentFiltered(Exception):
    """The provider's content filter blocked the prompt or the completion."""


def _retry_after(exc: BaseException) -> float | None:
    headers = getattr(getattr(exc, "response", None), "headers", None) or {}
    for h in ("retry-after-ms", "retry-after"):
        if h in headers:
            try:
                v = float(headers[h])
                return v / 1000 if h.endswith("ms") else v
            except ValueError:
                pass
    return None


# client
@dataclass
class Completion:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    finish_reason: str = "stop"
    model: str = ""


class AzureChatClient:
    """Azure AI Foundry deployment through the OpenAI-compatible /openai/v1/ endpoint.
    """

    def __init__(self, settings: Settings):
        if not settings.azure_endpoint or not settings.azure_api_key:
            raise RuntimeError("AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_API_KEY must be set in .env.")
        self.s = settings
        self.model_name = settings.chat_deployment
        self.client = openai.OpenAI(base_url=settings.azure_base_url(), api_key=settings.azure_api_key,
                                    max_retries=0, timeout=settings.request_timeout_s)

    def complete(self, system: str, user: str, schema_name: str, schema: dict,
                 max_output_tokens: int) -> Completion:
        kwargs: dict = {"model": self.s.chat_deployment, "max_completion_tokens": max_output_tokens}
        if self.s.temperature is not None:
            kwargs["temperature"] = self.s.temperature
        if self.s.reasoning_effort:
            kwargs["reasoning_effort"] = self.s.reasoning_effort
        try:
            resp = self.client.chat.completions.create(
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                response_format={"type": "json_schema",
                                 "json_schema": {"name": schema_name, "schema": schema, "strict": True}},
                **kwargs)
        except openai.BadRequestError as e:
            msg = str(e).lower()
            if "content_filter" in msg or "content management policy" in msg:
                raise ContentFiltered(str(e)) from e
            raise
        choice = resp.choices[0]
        if choice.finish_reason == "content_filter":
            raise ContentFiltered("completion blocked by content filter")
        u = resp.usage
        details = getattr(u, "completion_tokens_details", None)
        return Completion(text=choice.message.content or "",
                          input_tokens=getattr(u, "prompt_tokens", 0) or 0,
                          output_tokens=getattr(u, "completion_tokens", 0) or 0,
                          reasoning_tokens=(getattr(details, "reasoning_tokens", 0) or 0) if details else 0,
                          finish_reason=choice.finish_reason or "", model=resp.model or self.model_name)


# budget
class Budget:
    """Session-level spend and token limits."""

    def __init__(self, settings: Settings, limit_usd: float | None = None, token_limit: int = 2_000_000):
        self.price_in = settings.price_input_per_1m / 1e6
        self.price_out = settings.price_output_per_1m / 1e6
        self.limit_usd = settings.session_budget_usd if limit_usd is None else limit_usd
        self.token_limit = token_limit
        self.spent_usd = 0.0
        self.tokens = 0
        self.calls = 0
        self._lock = threading.Lock()

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return input_tokens * self.price_in + output_tokens * self.price_out

    def check(self, prompt_chars: int, max_output_tokens: int) -> float:
        """Raise BudgetExceeded if the worst case for this call would cross a limit."""
        est_in = int(prompt_chars / 3.5) + 1
        worst = self.cost(est_in, max_output_tokens)
        with self._lock:
            if self.spent_usd + worst > self.limit_usd:
                raise BudgetExceeded(f"Session budget ${self.limit_usd:.2f} would be exceeded "
                                     f"(spent ${self.spent_usd:.4f}, this call up to ${worst:.4f}).")
            if self.tokens + est_in + max_output_tokens > self.token_limit:
                raise BudgetExceeded(f"Session token limit {self.token_limit:,} would be exceeded.")
        return worst

    def record(self, input_tokens: int, output_tokens: int) -> float:
        c = self.cost(input_tokens, output_tokens)
        with self._lock:
            self.spent_usd += c
            self.tokens += input_tokens + output_tokens
            self.calls += 1
        return c

    @property
    def remaining_usd(self) -> float:
        return max(0.0, self.limit_usd - self.spent_usd)


@dataclass
class CallRecord:
    kind: str
    model: str
    status: str = "ok"            # ok | schema_error | budget_exceeded | content_filtered | error
    attempts: int = 0             
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    cost_usd: float = 0.0
    error: str = ""



# harness
class Harness:
    def __init__(self, client: AzureChatClient, settings: Settings, budget: Budget | None = None,
                 sleep=time.sleep):
        self.client = client
        self.s = settings
        self.budget = budget or Budget(settings)
        self._sleep = sleep

    def call(self, kind: str, system: str, user: str, schema: type[T],
             max_output_tokens: int | None = None) -> tuple[T | None, CallRecord]:
        """One logical model call: budget check, retried transport, schema validation."""
        max_out = max_output_tokens or self.s.max_output_tokens
        rec = CallRecord(kind=kind, model=self.client.model_name)
        t0 = time.perf_counter()
        try:
            self.budget.check(len(system) + len(user), max_out)
            comp = self._send(rec, system, user, schema.__name__, strict_json_schema(schema), max_out)
            parsed, err = self._parse(comp, schema)
            if parsed is None:
                rec.status, rec.error = "schema_error", err
            return parsed, rec
        except BudgetExceeded as e:
            rec.status, rec.error = "budget_exceeded", str(e)
            return None, rec
        except ContentFiltered as e:
            rec.status, rec.error = "content_filtered", str(e)[:300]
            return None, rec
        except Exception as e:  # transport error after retries, auth error, bad request, etc.
            rec.status, rec.error = "error", f"{type(e).__name__}: {str(e)[:300]}"
            return None, rec
        finally:
            rec.latency_ms = round((time.perf_counter() - t0) * 1000, 1)

    def _send(self, rec: CallRecord, system, user, name, json_schema, max_out) -> Completion:
        def wait(state: RetryCallState) -> float:
            exc = state.outcome.exception() if state.outcome else None
            backoff = min(30.0, 1.0 * 2 ** (state.attempt_number - 1))
            jitter = random.uniform(0, backoff * 0.25)
            ra = _retry_after(exc) if exc else None
            return min(60.0, max(backoff + jitter, ra or 0.0))

        retrying = Retrying(stop=stop_after_attempt(self.s.max_attempts), wait=wait,
                            retry=retry_if_exception(lambda e: isinstance(e, TRANSIENT_ERRORS)),
                            reraise=True, sleep=self._sleep)
        for attempt in retrying:
            with attempt:
                rec.attempts += 1
                comp = self.client.complete(system, user, name, json_schema, max_out)
        rec.input_tokens += comp.input_tokens
        rec.output_tokens += comp.output_tokens
        rec.reasoning_tokens += comp.reasoning_tokens
        rec.cost_usd += self.budget.record(comp.input_tokens, comp.output_tokens)
        rec.model = comp.model or rec.model
        return comp

    @staticmethod
    def _parse(comp: Completion, schema: type[T]) -> tuple[T | None, str]:
        if comp.finish_reason == "length":
            return None, "output was cut off at MAX_OUTPUT_TOKENS"
        text = comp.text.strip()
        fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, flags=re.S)
        if fence:
            text = fence.group(1)
        try:
            return schema.model_validate_json(text), ""
        except ValidationError as e:
            return None, f"schema validation failed: {e.errors()[0].get('msg', 'invalid')}"[:300]

