"""Async OpenAI-compatible inference client with concurrency and usage tracking."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Optional, Protocol

from openai import AsyncOpenAI

from ttc.config import EndpointConfig, ModelConfig


@dataclass
class GenerationResult:
    """Single completion response with token usage and wall-clock latency."""

    text: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_sec: float
    finish_reason: Optional[str] = None


class LLMClient(Protocol):
    """Protocol for async LLM generation clients (enables easy test mocking)."""

    async def generate(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_tokens: Optional[int] = None,
    ) -> GenerationResult:
        """Generate a single chat completion."""
        ...


class AsyncTTCClient:
    """Async OpenAI-compatible client gated by a concurrency semaphore."""

    def __init__(
        self,
        endpoint: EndpointConfig,
        model_config: ModelConfig,
    ) -> None:
        self.endpoint = endpoint
        self.model_config = model_config
        self._client = AsyncOpenAI(
            base_url=endpoint.base_url,
            api_key=endpoint.api_key,
            timeout=endpoint.timeout_sec,
            max_retries=endpoint.max_retries,
        )
        # Store one semaphore per running event loop so consecutive asyncio.run()
        # calls never collide on loop-bound primitives.
        self._semaphores: dict[int, asyncio.Semaphore] = {}

    def _get_semaphore(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        loop_id = id(loop)
        if loop_id not in self._semaphores:
            self._semaphores[loop_id] = asyncio.Semaphore(
                max(1, self.endpoint.max_concurrency)
            )
        return self._semaphores[loop_id]

    async def generate(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_tokens: Optional[int] = None,
    ) -> GenerationResult:
        """Send a chat completion request under the concurrency semaphore."""
        semaphore = self._get_semaphore()
        effective_max_tokens = (
            max_tokens if max_tokens is not None else self.model_config.max_tokens
        )

        async with semaphore:
            t0 = time.perf_counter()
            response = await self._client.chat.completions.create(
                model=self.model_config.model,
                messages=messages,  # type: ignore[arg-type]
                temperature=temperature,
                top_p=top_p,
                max_tokens=effective_max_tokens,
            )
            latency_sec = time.perf_counter() - t0

        choice = response.choices[0]
        text = choice.message.content or ""
        usage = response.usage
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0) if usage else 0
        completion_tokens = (
            int(getattr(usage, "completion_tokens", 0) or 0) if usage else 0
        )
        total_tokens = int(getattr(usage, "total_tokens", 0) or 0) if usage else 0
        if total_tokens == 0 and (prompt_tokens or completion_tokens):
            total_tokens = prompt_tokens + completion_tokens

        return GenerationResult(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            latency_sec=latency_sec,
            finish_reason=choice.finish_reason,
        )

    async def close(self) -> None:
        """Close the underlying HTTP client."""
        await self._client.close()

    async def __aenter__(self) -> AsyncTTCClient:
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        await self.close()
