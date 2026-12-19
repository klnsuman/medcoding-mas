"""Pluggable LLM layer.

    MEDCODING_LLM=mock       (default) offline, deterministic, no network. Agents use heuristic paths.
    MEDCODING_LLM=anthropic  Claude via the official `anthropic` SDK (ANTHROPIC_API_KEY or `ant auth login`).
    MEDCODING_LLM=azure      Azure OpenAI via the official `openai` SDK.

Every call goes through `complete_json`, which returns (dict, Usage). A shared Budget
caps calls/tokens per chart so one hard note cannot run up an unbounded bill.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from dataclasses import dataclass


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    calls: int = 0
    seconds: float = 0.0
    offline_equiv_calls: int = 0   # offline mode: model calls the LLM path would have made on the same branch

    def add(self, other: "Usage"):
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.calls += other.calls
        self.seconds += other.seconds
        self.offline_equiv_calls += other.offline_equiv_calls


class BudgetExceeded(RuntimeError):
    pass


class Budget:
    """Per-chart spend guard shared by all agents working on one note (thread-safe)."""

    def __init__(self, max_calls: int = 40, max_tokens: int = 200_000):
        self.max_calls, self.max_tokens = max_calls, max_tokens
        self.used = Usage()
        self._lock = threading.Lock()

    def check(self):
        with self._lock:
            if self.used.calls >= self.max_calls or self.used.input_tokens + self.used.output_tokens >= self.max_tokens:
                raise BudgetExceeded(f"budget exhausted: {self.used}")

    def charge(self, u: Usage):
        with self._lock:
            self.used.add(u)

    def count_offline(self, n: int):
        """Offline heuristics make no model calls; record how many the LLM path would have made."""
        with self._lock:
            self.used.offline_equiv_calls += n

    def model_calls(self) -> int:
        return self.used.calls or self.used.offline_equiv_calls


def parse_json(text: str) -> dict:
    """Tolerant JSON extraction: fenced block, or first {...} / [...] span."""
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if m:
        text = m.group(1).strip()
    try:
        v = json.loads(text)
        return v if isinstance(v, dict) else {"items": v}
    except json.JSONDecodeError:
        pass
    for open_, close in (("{", "}"), ("[", "]")):
        s, e = text.find(open_), text.rfind(close)
        if s != -1 and e > s:
            try:
                v = json.loads(text[s:e + 1])
                return v if isinstance(v, dict) else {"items": v}
            except json.JSONDecodeError:
                continue
    raise ValueError(f"model did not return JSON: {text[:200]}")


class BaseLLM:
    name = "base"
    offline = False

    def _call(self, system: str, user: str, effort: str, max_tokens: int) -> tuple[str, Usage]:
        raise NotImplementedError

    def complete_json(self, system: str, user: str, *, budget: Budget | None = None, effort: str = "medium",
                      max_tokens: int = 8000, retries: int = 1) -> tuple[dict, Usage]:
        total = Usage()
        last_err = None
        for _ in range(retries + 1):
            if budget:
                budget.check()
            t0 = time.time()
            text, u = self._call(system + "\n\nRespond with a single JSON object only.", user, effort, max_tokens)
            u.seconds = time.time() - t0
            total.add(u)
            if budget:
                budget.charge(u)
            try:
                return parse_json(text), total
            except ValueError as e:
                last_err = e
                user = user + "\n\nYour previous reply was not valid JSON. Reply with JSON only."
        raise last_err


class MockLLM(BaseLLM):
    """Offline mode. Agents check `llm.offline` and run their deterministic heuristics instead."""
    name = "mock"
    offline = True

    def _call(self, system, user, effort, max_tokens):
        raise RuntimeError("MockLLM is offline: agents must use their heuristic path")


class AnthropicLLM(BaseLLM):
    name = "anthropic"

    def __init__(self, model: str | None = None, client=None):
        import anthropic  # optional dependency
        self.client = client or anthropic.Anthropic()  # ANTHROPIC_API_KEY, or a profile from `ant auth login`
        self.model = model or os.getenv("MEDCODING_MODEL")
        if not self.model:
            raise ValueError("Set MEDCODING_MODEL to the Claude model ID to use (or pass model=...)")

    def _call(self, system, user, effort, max_tokens):
        # Adaptive thinking is always on for this model family; `effort` is the depth/cost dial.
        # Server-side fallback re-runs a refused request on a fallback model inside the same call.
        resp = self.client.beta.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={"effort": effort},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if resp.stop_reason == "refusal":
            raise RuntimeError(f"model declined: {getattr(resp, 'stop_details', None)}")
        text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
        u = Usage(resp.usage.input_tokens, resp.usage.output_tokens, 1)
        return text, u


class AzureOpenAILLM(BaseLLM):
    name = "azure"

    def __init__(self, client=None):
        from openai import AzureOpenAI  # optional dependency
        self.client = client or AzureOpenAI(
            azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
            api_key=os.environ["AZURE_OPENAI_API_KEY"],
            api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21"),
        )
        self.deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT", "")

    def _call(self, system, user, effort, max_tokens):
        resp = self.client.chat.completions.create(
            model=self.deployment,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            response_format={"type": "json_object"},
            max_completion_tokens=max_tokens,
        )
        text = resp.choices[0].message.content or ""
        u = Usage(resp.usage.prompt_tokens, resp.usage.completion_tokens, 1)
        return text, u


def get_llm(kind: str | None = None) -> BaseLLM:
    kind = (kind or os.getenv("MEDCODING_LLM", "mock")).lower()
    if kind == "mock":
        return MockLLM()
    if kind == "anthropic":
        return AnthropicLLM()
    if kind == "azure":
        return AzureOpenAILLM()
    raise ValueError(f"unknown MEDCODING_LLM={kind}")
