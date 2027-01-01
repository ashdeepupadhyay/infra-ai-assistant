"""Standalone incremental Markdown indexer for Step 5 Docker/local setups."""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

import httpx
import psycopg
from openai import OpenAI
from pgvector.psycopg import register_vector

from step5_prod.config import get_settings

EXCLUDED_DIRS = frozenset({".git", ".terraform", ".venv", "venv", "node_modules", "__pycache__"})
_HEADING_RE = re.compile(r"^(#{1,4})\s+(.*\S)\s*$")
_FENCE_RE = re.compile(r"^\s*```")


def chunk_file(path: Path, rel: str, max_chars: int = 1200, overlap: int = 2) -> list[dict]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    sections: list[tuple[str, list[tuple[int, str]]]] = []
    stack: dict[int, str] = {}
    heading = ""
    buf: list[tuple[int, str]] = []
    in_fence = False

    for ln, line in enumerate(lines, start=1):
        if _FENCE_RE.match(line):
            in_fence = not in_fence
            buf.append((ln, line))
            continue
        m = None if in_fence else _HEADING_RE.match(line)
        if m:
            if buf:
                sections.append((heading, buf))
                buf = []
            lvl = len(m.group(1))
            stack = {k: v for k, v in stack.items() if k < lvl}
            stack[lvl] = m.group(2).strip()
            heading = " > ".join(stack[k] for k in sorted(stack))
        buf.append((ln, line))
    if buf:
        sections.append((heading, buf))

    out: list[dict] = []
    for sec_h, sec_lines in sections:
        chunk_buf: list[tuple[int, str]] = []
        length = 0
        for item in sec_lines:
            if chunk_buf and length + len(item[1]) + 1 > max_chars:
                out.append(_pack(rel, sec_h, chunk_buf))
                chunk_buf = chunk_buf[-overlap:] if overlap else []
                length = sum(len(x[1]) + 1 for x in chunk_buf)
            chunk_buf.append(item)
            length += len(item[1]) + 1
        if chunk_buf:
            out.append(_pack(rel, sec_h, chunk_buf))
    return [c for c in out if c is not None]


def _pack(rel: str, heading: str, lines: list[tuple[int, str]]) -> dict | None:
    s, e = 0, len(lines)
    while s < e and not lines[s][1].strip():
        s += 1
    while e > s and not lines[e - 1][1].strip():
        e -= 1
    if s == e:
        return None
    trimmed = lines[s:e]
    content = "\n".join(x[1] for x in trimmed)
    digest = hashlib.sha256(f"{rel}\n{heading}\n{content}".encode()).hexdigest()
    return {
        "source_path": rel,
        "heading": heading,
        "start_line": trimmed[0][0],
        "end_line": trimmed[-1][0],
        "content": content,
        "content_hash": digest,
        "token_est": max(1, (len(content) + 3) // 4),
    }


def main() -> int:
    cfg = get_settings()
    t0 = time.perf_counter()
    root = cfg.docs_dir.resolve()
    files = [
        p
        for p in sorted(root.rglob("*.md"))
        if not any(part in EXCLUDED_DIRS for part in p.relative_to(root).parts)
    ]
    chunks: list[dict] = []
    for f in files:
        chunks.extend(chunk_file(f, f.relative_to(root).as_posix()))

    with psycopg.connect(cfg.database_url) as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            cur.execute("SELECT source_path, start_line, end_line, content_hash FROM doc_chunks")
            existing = {(r[0], r[1], r[2]): r[3] for r in cur.fetchall()}

    todo = [
        c
        for c in chunks
        if existing.get((c["source_path"], c["start_line"], c["end_line"])) != c["content_hash"]
    ]
    if todo:
        client = OpenAI(
            base_url=cfg.embed_base_url,
            api_key=cfg.embed_api_key,
            timeout=httpx.Timeout(timeout=cfg.request_timeout_s, connect=10.0),
        )
        vecs: list[list[float]] = []
        for i in range(0, len(todo), 32):
            batch = [
                f"File: {c['source_path']}\nSection: {c['heading']}\n\n{c['content']}"
                for c in todo[i : i + 32]
            ]
            resp = client.embeddings.create(model=cfg.embed_model, input=batch)
            vecs.extend(list(item.embedding) for item in sorted(resp.data, key=lambda x: x.index))

        with psycopg.connect(cfg.database_url) as conn:
            register_vector(conn)
            with conn.cursor() as cur:
                cur.executemany(
                    """
                    INSERT INTO doc_chunks (
                        source_path, heading, start_line, end_line,
                        content, content_hash, token_est, embedding
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (source_path, start_line, end_line) DO UPDATE SET
                        heading = EXCLUDED.heading,
                        content = EXCLUDED.content,
                        content_hash = EXCLUDED.content_hash,
                        token_est = EXCLUDED.token_est,
                        embedding = EXCLUDED.embedding,
                        updated_at = now()
                    """,
                    [
                        (
                            c["source_path"],
                            c["heading"],
                            c["start_line"],
                            c["end_line"],
                            c["content"],
                            c["content_hash"],
                            c["token_est"],
                            v,
                        )
                        for c, v in zip(todo, vecs, strict=True)
                    ],
                )
            conn.commit()

    valid = {(c["source_path"], c["start_line"], c["end_line"]) for c in chunks}
    with psycopg.connect(cfg.database_url) as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT id, source_path, start_line, end_line FROM doc_chunks")
            stale = [r[0] for r in cur.fetchall() if (r[1], r[2], r[3]) not in valid]
            if stale:
                cur.execute("DELETE FROM doc_chunks WHERE id = ANY(%s)", (stale,))
        conn.commit()

    print(
        json.dumps(
            {
                "files": len(files),
                "chunks_total": len(chunks),
                "embedded": len(todo),
                "skipped": len(chunks) - len(todo),
                "deleted": len(stale),
                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 2),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
