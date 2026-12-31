"""FastAPI service exposing SSE streaming and strict structured extraction endpoints."""

from __future__ import annotations

from collections.abc import Iterator
from functools import lru_cache
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from step1_llm.client import LLMClient
from step1_llm.config import get_settings
from step1_llm.schemas import GenerationMetrics, InfraDiagnostic

SYSTEM_PROMPT = (
    "You are a concise senior infrastructure engineer. Answer accurately using concrete "
    "flags, ports, and commands when relevant."
)


class StreamChatRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=4000)
    model: str | None = None
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int = Field(default=256, ge=1, le=2048)
    thinking_mode: Literal["none", "on"] | None = None
    include_reasoning: bool = False


class StructuredRequest(BaseModel):
    incident: str = Field(min_length=5, max_length=4000)
    model: str | None = None
    max_tokens: int = Field(default=512, ge=32, le=2048)
    thinking_mode: Literal["none", "on"] | None = None
    max_schema_retries: int = Field(default=2, ge=0, le=4)


class StructuredResponse(BaseModel):
    diagnostic: InfraDiagnostic
    schema_attempts: int
    used_json_object_fallback: bool
    metrics: GenerationMetrics


@lru_cache(maxsize=1)
def get_client() -> LLMClient:
    return LLMClient(settings=get_settings())


app = FastAPI(
    title="Infra Docs AI Assistant — Step 1",
    version="0.1.0",
    description="OpenAI-compatible SSE streaming and strict Pydantic structured output API.",
)


ClientDep = Annotated[LLMClient, Depends(get_client)]


@app.get("/health")
def health(client: ClientDep) -> dict:
    try:
        return client.check_health()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"LLM backend unreachable: {exc}") from exc


@app.post("/chat/stream")
def chat_stream(
    req: StreamChatRequest,
    client: ClientDep,
) -> StreamingResponse:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": req.prompt},
    ]

    def event_generator() -> Iterator[str]:
        for event in client.stream_chat(
            messages,
            model=req.model,
            temperature=req.temperature,
            max_tokens=req.max_tokens,
            thinking_mode=req.thinking_mode,
            include_reasoning=req.include_reasoning,
        ):
            yield event.to_sse()

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            # Prevents Nginx reverse proxies from buffering SSE chunks.
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/chat/structured", response_model=StructuredResponse)
def chat_structured(
    req: StructuredRequest,
    client: ClientDep,
) -> StructuredResponse:
    try:
        result = client.generate_structured(
            [{"role": "user", "content": req.incident}],
            InfraDiagnostic,
            model=req.model,
            max_tokens=req.max_tokens,
            thinking_mode=req.thinking_mode,
            max_schema_retries=req.max_schema_retries,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"LLM call failed: {exc}") from exc

    return StructuredResponse(
        diagnostic=result.parsed,
        schema_attempts=result.schema_attempts,
        used_json_object_fallback=result.used_json_object_fallback,
        metrics=result.metrics,
    )
