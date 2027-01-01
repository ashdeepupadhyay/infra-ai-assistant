"""Grounded answer generator using retrieved chunks and exact [file:start-end] citations."""

from __future__ import annotations

import re
import time
from typing import Any

import httpx
from openai import OpenAI
from pydantic import BaseModel

from step2_rag.config import Settings, get_settings
from step2_rag.retriever import HybridRetriever, SearchHit, SearchMode

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)

SYSTEM_PROMPT = (
    "You are an infrastructure documentation assistant. Answer ONLY using the provided "
    "context snippets. Cite sources inline as [source_path:start-end]. If the context "
    "does not contain the answer, say clearly that the docs do not cover it."
)


class AskResponse(BaseModel):
    question: str
    mode: SearchMode
    model: str
    answer: str
    citations: list[str]
    retrieval_ms: float
    generation_ms: float
    hits: list[SearchHit]


def format_context(hits: list[SearchHit]) -> str:
    blocks: list[str] = []
    for idx, hit in enumerate(hits, start=1):
        header = f"[{idx}] [{hit.citation}]"
        if hit.heading:
            header += f" ({hit.heading})"
        blocks.append(f"{header}\n{hit.content}")
    return "\n\n---\n\n".join(blocks)


def answer_question(
    question: str,
    retriever: HybridRetriever,
    *,
    settings: Settings | None = None,
    mode: SearchMode = "hybrid",
    top_k: int | None = None,
    model: str | None = None,
    max_tokens: int = 384,
) -> AskResponse:
    cfg = settings or get_settings()
    target_model = model or cfg.model

    search_res = retriever.search(question, mode=mode, top_k=top_k)
    context = format_context(search_res.hits)

    client = OpenAI(
        base_url=cfg.base_url,
        api_key=cfg.api_key,
        timeout=httpx.Timeout(timeout=cfg.request_timeout_s, connect=10.0),
        max_retries=1,
    )
    extra_kwargs: dict[str, Any] = (
        {"reasoning_effort": "none"} if cfg.thinking_mode == "none" else {}
    )

    t0 = time.perf_counter()
    resp = client.chat.completions.create(
        model=target_model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {question}",
            },
        ],
        temperature=0.0,
        max_tokens=max_tokens,
        stream=False,
        **extra_kwargs,
    )
    gen_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    raw = resp.choices[0].message.content or ""
    clean = _THINK_RE.sub("", raw).strip()

    return AskResponse(
        question=question,
        mode=mode,
        model=target_model,
        answer=clean,
        citations=[h.citation for h in search_res.hits],
        retrieval_ms=search_res.latency_ms,
        generation_ms=gen_ms,
        hits=search_res.hits,
    )
