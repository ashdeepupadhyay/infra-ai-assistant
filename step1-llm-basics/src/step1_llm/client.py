"""OpenAI-compatible LLM client with SSE streaming, timing, retries, and strict JSON output."""

from __future__ import annotations

import logging
import random
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any, Generic, Literal, TypeVar

import httpx
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    BadRequestError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)
from pydantic import BaseModel, ValidationError

from step1_llm.config import Settings, get_settings
from step1_llm.schemas import GenerationMetrics, StreamEvent, extract_json_object
from step1_llm.thinking import (
    ThinkingStreamParser,
    extract_reasoning_field,
    split_thinking_text,
)

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

_RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
Message = dict[str, str]


@dataclass(slots=True)
class StructuredResult(Generic[T]):
    """Result envelope returned by ``LLMClient.generate_structured``."""

    parsed: T
    raw_content: str
    reasoning: str
    metrics: GenerationMetrics
    schema_attempts: int
    used_json_object_fallback: bool = False


def estimate_tokens(text: str) -> int:
    """Rough ~4 chars/token fallback when a server omits usage counts."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def _is_retryable(exc: Exception) -> bool:
    if isinstance(exc, (APIConnectionError, APITimeoutError, RateLimitError, InternalServerError)):
        return True
    if isinstance(exc, APIStatusError):
        return exc.status_code in _RETRYABLE_STATUS_CODES
    return False


def _strict_json_schema(schema_cls: type[BaseModel]) -> dict[str, Any]:
    """Generate a JSON schema compatible with OpenAI-style strict structured outputs."""
    schema = schema_cls.model_json_schema()

    def _tighten(node: Any) -> Any:
        if not isinstance(node, dict):
            return node
        if node.get("type") == "object" and isinstance(node.get("properties"), dict):
            node.setdefault("additionalProperties", False)
            node["required"] = list(node["properties"].keys())
        for value in node.values():
            if isinstance(value, dict):
                _tighten(value)
            elif isinstance(value, list):
                for item in value:
                    _tighten(item)
        return node

    return _tighten(schema)


class LLMClient:
    """Thin production-minded wrapper over the OpenAI Python SDK.

    Works out of the box with local Ollama (``http://localhost:11434/v1``) and
    any OpenAI-compatible provider (Gemini API, Groq, OpenRouter, vLLM).
    """

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        sdk_client: OpenAI | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.settings = settings or get_settings()
        self._sleep = sleep_fn
        self._clock = clock_fn

        timeout = httpx.Timeout(
            timeout=self.settings.request_timeout_s,
            connect=min(10.0, self.settings.request_timeout_s),
        )
        # Disable hidden SDK retries so retries_used and backoff are explicit and observable.
        self._client = sdk_client or OpenAI(
            base_url=self.settings.base_url,
            api_key=self.settings.api_key,
            timeout=timeout,
            max_retries=0,
        )

    def _call_with_retry(self, fn: Callable[[], Any]) -> tuple[Any, int]:
        """Execute ``fn`` with exponential backoff + jitter on transient errors."""
        attempts = self.settings.max_retries + 1
        last_exc: Exception | None = None

        for attempt in range(attempts):
            try:
                return fn(), attempt
            except Exception as exc:
                last_exc = exc
                if not _is_retryable(exc) or attempt == attempts - 1:
                    raise
                delay = self.settings.retry_backoff_s * (2**attempt)
                jitter = random.uniform(0.0, delay * 0.25) if delay > 0 else 0.0
                sleep_s = delay + jitter
                logger.warning(
                    "Transient LLM error (attempt %d/%d): %s; retrying in %.2fs",
                    attempt + 1,
                    attempts,
                    exc,
                    sleep_s,
                )
                self._sleep(sleep_s)

        assert last_exc is not None
        raise last_exc

    def _build_thinking_kwargs(self, thinking_mode: Literal["none", "on"]) -> dict[str, Any]:
        # Verified against local Ollama /v1/chat/completions:
        # reasoning_effort='none' cleanly disables qwen3 reasoning and is accepted by
        # non-thinking models (gemma3, llama3.2), whereas extra_body={'think': False} is ignored.
        if thinking_mode == "none":
            return {"reasoning_effort": "none"}
        return {}

    def _compute_metrics(
        self,
        *,
        model: str,
        start_s: float,
        end_s: float,
        first_any_s: float | None,
        first_answer_s: float | None,
        prompt_text: str,
        answer_text: str,
        reasoning_text: str,
        usage: Any | None,
        finish_reason: str | None,
        retries_used: int,
    ) -> GenerationMetrics:
        total_s = max(end_s - start_s, 1e-6)
        ttft_any_ms = (first_any_s - start_s) * 1000.0 if first_any_s is not None else None
        ttft_ms = (first_answer_s - start_s) * 1000.0 if first_answer_s is not None else None

        if usage is not None and getattr(usage, "completion_tokens", None) is not None:
            prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
            completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
            usage_source: Literal["api", "estimated"] = "api"
        else:
            prompt_tokens = estimate_tokens(prompt_text)
            completion_tokens = estimate_tokens(answer_text + reasoning_text)
            usage_source = "estimated"

        tokens_per_sec: float | None = None
        if first_any_s is not None and completion_tokens > 1:
            decode_s = end_s - first_any_s
            if decode_s > 0.001:
                tokens_per_sec = (completion_tokens - 1) / decode_s
        elif completion_tokens > 0 and total_s > 0.001:
            tokens_per_sec = completion_tokens / total_s

        e2e_tok_s = completion_tokens / total_s if completion_tokens > 0 else None

        return GenerationMetrics(
            model=model,
            base_url=self.settings.base_url,
            ttft_ms=round(ttft_ms, 2) if ttft_ms is not None else None,
            ttft_any_ms=round(ttft_any_ms, 2) if ttft_any_ms is not None else None,
            total_ms=round(total_s * 1000.0, 2),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            reasoning_chars=len(reasoning_text),
            answer_chars=len(answer_text),
            tokens_per_sec=round(tokens_per_sec, 2) if tokens_per_sec is not None else None,
            e2e_tokens_per_sec=round(e2e_tok_s, 2) if e2e_tok_s is not None else None,
            usage_source=usage_source,
            finish_reason=finish_reason,
            retries_used=retries_used,
        )

    def stream_chat(
        self,
        messages: list[Message],
        *,
        model: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 512,
        thinking_mode: Literal["none", "on"] | None = None,
        include_reasoning: bool = False,
    ) -> Iterator[StreamEvent]:
        """Stream chat completion chunks as typed SSE events with TTFT & throughput metrics."""
        target_model = model or self.settings.model
        effective_thinking = thinking_mode or self.settings.resolved_thinking_mode(structured=False)
        extra_kwargs = self._build_thinking_kwargs(effective_thinking)
        prompt_text = "\n".join(m.get("content", "") for m in messages)

        start_s = self._clock()
        emitted_any = False

        def _open_stream(include_usage: bool) -> Any:
            kwargs: dict[str, Any] = {
                "model": target_model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "stream": True,
                **extra_kwargs,
            }
            if include_usage:
                kwargs["stream_options"] = {"include_usage": True}
            return self._client.chat.completions.create(**kwargs)

        try:
            try:
                stream, retries_used = self._call_with_retry(lambda: _open_stream(True))
            except BadRequestError:
                # Some OpenAI-compatible providers reject stream_options.
                stream, retries_used = self._call_with_retry(lambda: _open_stream(False))
        except Exception as exc:
            yield StreamEvent(
                event="error",
                data={"type": type(exc).__name__, "message": str(exc), "retryable": False},
            )
            return

        parser = ThinkingStreamParser()
        first_any_s: float | None = None
        first_answer_s: float | None = None
        answer_parts: list[str] = []
        reasoning_parts: list[str] = []
        usage: Any | None = None
        finish_reason: str | None = None

        try:
            for chunk in stream:
                chunk_usage = getattr(chunk, "usage", None)
                if chunk_usage is not None:
                    usage = chunk_usage

                choices = getattr(chunk, "choices", None) or []
                if not choices:
                    continue

                choice = choices[0]
                if getattr(choice, "finish_reason", None):
                    finish_reason = choice.finish_reason

                delta = getattr(choice, "delta", None)
                if delta is None:
                    continue

                delta_reasoning = extract_reasoning_field(delta)
                if delta_reasoning:
                    if first_any_s is None:
                        first_any_s = self._clock()
                    reasoning_parts.append(delta_reasoning)
                    emitted_any = True
                    if include_reasoning:
                        yield StreamEvent(event="reasoning", data={"text": delta_reasoning})

                delta_content = getattr(delta, "content", None)
                if delta_content:
                    for channel, text in parser.feed(delta_content):
                        if not text:
                            continue
                        now_s = self._clock()
                        if first_any_s is None:
                            first_any_s = now_s
                        emitted_any = True
                        if channel == "reasoning":
                            reasoning_parts.append(text)
                            if include_reasoning:
                                yield StreamEvent(event="reasoning", data={"text": text})
                        else:
                            if first_answer_s is None:
                                first_answer_s = now_s
                            answer_parts.append(text)
                            yield StreamEvent(event="token", data={"text": text})

            for channel, text in parser.flush():
                now_s = self._clock()
                if first_any_s is None:
                    first_any_s = now_s
                if channel == "reasoning":
                    reasoning_parts.append(text)
                    if include_reasoning:
                        yield StreamEvent(event="reasoning", data={"text": text})
                else:
                    if first_answer_s is None:
                        first_answer_s = now_s
                    answer_parts.append(text)
                    yield StreamEvent(event="token", data={"text": text})
        except Exception as exc:
            yield StreamEvent(
                event="error",
                data={
                    "type": type(exc).__name__,
                    "message": str(exc),
                    "partial_stream": emitted_any,
                },
            )
            return

        end_s = self._clock()
        metrics = self._compute_metrics(
            model=target_model,
            start_s=start_s,
            end_s=end_s,
            first_any_s=first_any_s,
            first_answer_s=first_answer_s,
            prompt_text=prompt_text,
            answer_text="".join(answer_parts),
            reasoning_text="".join(reasoning_parts),
            usage=usage,
            finish_reason=finish_reason,
            retries_used=retries_used,
        )
        yield StreamEvent(event="metrics", data=metrics.model_dump())
        yield StreamEvent(event="done", data={"finish_reason": finish_reason})

    def chat(
        self,
        messages: list[Message],
        *,
        model: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 512,
        thinking_mode: Literal["none", "on"] | None = None,
    ) -> tuple[str, str, GenerationMetrics]:
        """Non-streaming completion returning ``(clean_answer, reasoning, metrics)``."""
        target_model = model or self.settings.model
        effective_thinking = thinking_mode or self.settings.resolved_thinking_mode(structured=False)
        extra_kwargs = self._build_thinking_kwargs(effective_thinking)
        prompt_text = "\n".join(m.get("content", "") for m in messages)

        start_s = self._clock()
        response, retries_used = self._call_with_retry(
            lambda: self._client.chat.completions.create(
                model=target_model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=False,
                **extra_kwargs,
            )
        )
        end_s = self._clock()

        choice = response.choices[0]
        message = choice.message
        raw_content = message.content or ""
        field_reasoning = extract_reasoning_field(message)
        clean_answer, inline_reasoning = split_thinking_text(raw_content)
        reasoning = "\n\n".join(part for part in (field_reasoning, inline_reasoning) if part)

        metrics = self._compute_metrics(
            model=target_model,
            start_s=start_s,
            end_s=end_s,
            first_any_s=None,
            first_answer_s=None,
            prompt_text=prompt_text,
            answer_text=clean_answer,
            reasoning_text=reasoning,
            usage=getattr(response, "usage", None),
            finish_reason=getattr(choice, "finish_reason", None),
            retries_used=retries_used,
        )
        return clean_answer, reasoning, metrics

    def generate_structured(
        self,
        messages: list[Message],
        schema: type[T],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
        thinking_mode: Literal["none", "on"] | None = None,
        max_schema_retries: int = 2,
    ) -> StructuredResult[T]:
        """Generate and strictly validate JSON conforming to a Pydantic model.

        Uses ``response_format=json_schema`` first, falls back to ``json_object``
        if a provider rejects strict JSON schema mode, strips thinking tokens,
        and feeds exact Pydantic validation errors back on repair retries.
        """
        target_model = model or self.settings.model
        effective_thinking = thinking_mode or self.settings.resolved_thinking_mode(structured=True)
        extra_kwargs = self._build_thinking_kwargs(effective_thinking)

        schema_json = _strict_json_schema(schema)
        system_guard = (
            "Return ONLY a single valid JSON object matching this schema. "
            "No markdown fences, no prose, no extra keys.\n"
            f"JSON Schema: {schema_json}"
        )

        conversation: list[Message] = [{"role": "system", "content": system_guard}, *messages]
        used_fallback = False
        last_error: Exception | None = None
        total_prompt_tokens = 0
        total_completion_tokens = 0
        total_retries_used = 0
        total_reasoning: list[str] = []
        last_raw = ""
        last_finish: str | None = None
        start_s = self._clock()

        for attempt in range(1, max_schema_retries + 2):
            response_format: dict[str, Any] = (
                {"type": "json_object"}
                if used_fallback
                else {
                    "type": "json_schema",
                    "json_schema": {
                        "name": schema.__name__,
                        "schema": schema_json,
                        "strict": True,
                    },
                }
            )

            try:
                response, retries_used = self._call_with_retry(
                    lambda rf=response_format: self._client.chat.completions.create(
                        model=target_model,
                        messages=conversation,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        response_format=rf,
                        stream=False,
                        **extra_kwargs,
                    )
                )
            except BadRequestError:
                if used_fallback:
                    raise
                used_fallback = True
                response, retries_used = self._call_with_retry(
                    lambda: self._client.chat.completions.create(
                        model=target_model,
                        messages=conversation,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        response_format={"type": "json_object"},
                        stream=False,
                        **extra_kwargs,
                    )
                )

            total_retries_used += retries_used
            choice = response.choices[0]
            last_finish = getattr(choice, "finish_reason", None)
            usage = getattr(response, "usage", None)
            if usage is not None:
                total_prompt_tokens += int(getattr(usage, "prompt_tokens", 0) or 0)
                total_completion_tokens += int(getattr(usage, "completion_tokens", 0) or 0)

            message = choice.message
            raw_content = message.content or ""
            field_reasoning = extract_reasoning_field(message)
            clean_answer, inline_reasoning = split_thinking_text(raw_content)
            for part in (field_reasoning, inline_reasoning):
                if part:
                    total_reasoning.append(part)
            last_raw = clean_answer

            try:
                json_text = extract_json_object(clean_answer)
                parsed = schema.model_validate_json(json_text)
                end_s = self._clock()
                total_s = max(end_s - start_s, 1e-6)
                metrics = GenerationMetrics(
                    model=target_model,
                    base_url=self.settings.base_url,
                    total_ms=round(total_s * 1000.0, 2),
                    prompt_tokens=total_prompt_tokens,
                    completion_tokens=total_completion_tokens,
                    reasoning_chars=sum(len(r) for r in total_reasoning),
                    answer_chars=len(clean_answer),
                    tokens_per_sec=(
                        round(total_completion_tokens / total_s, 2)
                        if total_completion_tokens > 0
                        else None
                    ),
                    e2e_tokens_per_sec=(
                        round(total_completion_tokens / total_s, 2)
                        if total_completion_tokens > 0
                        else None
                    ),
                    usage_source="api" if total_completion_tokens > 0 else "estimated",
                    finish_reason=last_finish,
                    retries_used=total_retries_used,
                )
                return StructuredResult(
                    parsed=parsed,
                    raw_content=clean_answer,
                    reasoning="\n\n".join(total_reasoning),
                    metrics=metrics,
                    schema_attempts=attempt,
                    used_json_object_fallback=used_fallback,
                )
            except (ValueError, ValidationError) as exc:
                last_error = exc
                if attempt <= max_schema_retries:
                    logger.warning(
                        "Structured output validation failed (attempt %d/%d): %s",
                        attempt,
                        max_schema_retries + 1,
                        exc,
                    )
                    conversation.append({"role": "assistant", "content": raw_content or "{}"})
                    conversation.append(
                        {
                            "role": "user",
                            "content": (
                                "Your previous response failed strict schema validation:\n"
                                f"{exc}\n"
                                "Fix every error and return ONLY the corrected JSON object."
                            ),
                        }
                    )

        raise ValueError(
            f"Failed to produce valid {schema.__name__} after {max_schema_retries + 1} attempts. "
            f"Last raw output: {last_raw!r}. Last error: {last_error}"
        )

    def check_health(self) -> dict[str, Any]:
        """Verify endpoint reachability by listing available models."""
        start_s = self._clock()
        models = self._client.models.list()
        elapsed_ms = (self._clock() - start_s) * 1000.0
        ids = [m.id for m in getattr(models, "data", [])]
        return {
            "ok": True,
            "base_url": self.settings.base_url,
            "default_model": self.settings.model,
            "latency_ms": round(elapsed_ms, 2),
            "available_models": ids,
        }
