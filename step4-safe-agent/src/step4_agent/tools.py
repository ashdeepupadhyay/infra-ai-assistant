"""Read-only allowlisted tools with strict path-traversal and SSRF protection.

ZERO arbitrary shell execution: there is no bash/subprocess/eval tool anywhere.
"""

from __future__ import annotations

import re
import socket
from pathlib import Path
from typing import Any

import httpx

from step4_agent.schemas import (
    GetServiceHealthArgs,
    ReadDocSectionArgs,
    SearchDocsArgs,
)

EXCLUDED_DIRS = frozenset(
    {
        ".git",
        ".terraform",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
    }
)

# Hardcoded SSRF-safe target map — the LLM can NEVER pass an arbitrary URL/host.
SERVICE_TARGETS: dict[str, dict[str, Any]] = {
    "ollama": {"kind": "http", "url": "http://127.0.0.1:11434/api/tags"},
    "postgres": {"kind": "tcp", "host": "127.0.0.1", "port": 5434},
    "api": {"kind": "http", "url": "http://127.0.0.1:8001/health"},
}

_STOPWORDS = frozenset(
    {"a", "an", "and", "the", "to", "of", "in", "on", "for", "is", "are", "what", "how", "why"}
)


def resolve_safe_markdown_path(docs_dir: Path, relative_path: str) -> Path:
    """Resolve ``relative_path`` strictly inside ``docs_dir`` as a readable ``.md`` file.

    Blocks:
    - absolute paths (e.g. ``/etc/passwd``)
    - ``..`` traversal segments (e.g. ``../../.ssh/id_ed25519``)
    - symlinks pointing outside ``docs_dir`` (verified after ``resolve()``)
    - excluded vendor/hidden dirs (``.git``, ``.terraform``, ``.venv``)
    - non-Markdown extensions (``.env``, ``.tfstate``, ``.key``, etc.)
    """
    root = docs_dir.resolve()
    raw = relative_path.strip()
    if "\x00" in raw:
        raise PermissionError("Blocked: null byte in path")

    candidate = Path(raw)
    if candidate.is_absolute():
        raise PermissionError("Blocked: absolute paths are not allowed")
    if ".." in candidate.parts:
        raise PermissionError("Blocked: parent-directory traversal ('..') is not allowed")

    resolved = (root / candidate).resolve()
    if not resolved.is_relative_to(root):
        raise PermissionError("Blocked: resolved path escapes DOCS_DIR (symlink traversal)")

    rel_parts = resolved.relative_to(root).parts
    if any(part in EXCLUDED_DIRS for part in rel_parts):
        raise PermissionError("Blocked: access to hidden/vendor directory is forbidden")

    if resolved.suffix.lower() != ".md":
        raise PermissionError("Blocked: only .md documentation files may be read")

    if not resolved.is_file():
        raise FileNotFoundError(f"Markdown file not found: {raw}")

    return resolved


def make_tools(docs_dir: Path) -> dict[str, tuple[type, Any]]:
    """Create the closed allowlist mapping tool name -> (Pydantic schema, handler)."""
    root = docs_dir.resolve()

    def search_docs(args: SearchDocsArgs) -> dict[str, Any]:
        terms = [
            tok
            for tok in re.findall(r"[a-z0-9_]+", args.query.lower())
            if tok and tok not in _STOPWORDS
        ]
        if not terms:
            return {"query": args.query, "matches": []}

        hits: list[dict[str, Any]] = []
        for path in sorted(root.rglob("*.md")):
            rel_parts = path.relative_to(root).parts
            if any(part in EXCLUDED_DIRS for part in rel_parts):
                continue
            rel = path.relative_to(root).as_posix()
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            for idx, line in enumerate(lines, start=1):
                low = line.lower()
                matched = sum(1 for t in terms if t in low)
                if matched > 0:
                    start = max(1, idx - 1)
                    end = min(len(lines), idx + 1)
                    hits.append(
                        {
                            "score": matched,
                            "relative_path": rel,
                            "start_line": start,
                            "end_line": end,
                            "citation": f"{rel}:{start}-{end}",
                            "snippet": "\n".join(lines[start - 1 : end])[:300],
                        }
                    )

        hits.sort(key=lambda h: (-h["score"], h["relative_path"], h["start_line"]))
        return {"query": args.query, "matches": hits[: args.max_results]}

    def read_doc_section(args: ReadDocSectionArgs) -> dict[str, Any]:
        safe_path = resolve_safe_markdown_path(root, args.relative_path)
        lines = safe_path.read_text(encoding="utf-8", errors="replace").splitlines()
        end = min(args.end_line, len(lines))
        start = min(args.start_line, max(1, len(lines)))
        numbered = [f"{ln}: {lines[ln - 1]}" for ln in range(start, end + 1)]
        rel = safe_path.relative_to(root).as_posix()
        return {
            "relative_path": rel,
            "start_line": start,
            "end_line": end,
            "citation": f"{rel}:{start}-{end}",
            "content": "\n".join(numbered),
        }

    def get_service_health(args: GetServiceHealthArgs) -> dict[str, Any]:
        target = SERVICE_TARGETS[args.service]
        if target["kind"] == "http":
            try:
                resp = httpx.get(target["url"], timeout=2.0)
                return {
                    "service": args.service,
                    "reachable": resp.status_code < 500,
                    "status_code": resp.status_code,
                }
            except Exception as exc:
                return {"service": args.service, "reachable": False, "detail": type(exc).__name__}

        # TCP check for Postgres
        try:
            with socket.create_connection((target["host"], target["port"]), timeout=2.0):
                return {"service": args.service, "reachable": True, "port": target["port"]}
        except Exception as exc:
            return {"service": args.service, "reachable": False, "detail": type(exc).__name__}

    return {
        "search_docs": (SearchDocsArgs, search_docs),
        "read_doc_section": (ReadDocSectionArgs, read_doc_section),
        "get_service_health": (GetServiceHealthArgs, get_service_health),
    }


TOOL_SPECS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_docs",
            "description": (
                "Search local Markdown infra docs by keywords; returns file:line matches."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Keywords or config flags."},
                    "max_results": {"type": "integer", "minimum": 1, "maximum": 10},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_doc_section",
            "description": (
                "Read a safe bounded line range (max 80 lines) from a .md doc inside DOCS_DIR."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "relative_path": {"type": "string", "description": "e.g. nginx/ARTICLE.md"},
                    "start_line": {"type": "integer", "minimum": 1},
                    "end_line": {"type": "integer", "minimum": 1},
                },
                "required": ["relative_path", "start_line", "end_line"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_service_health",
            "description": "Check reachability of one allowlisted local service.",
            "parameters": {
                "type": "object",
                "properties": {
                    "service": {"type": "string", "enum": ["ollama", "postgres", "api"]},
                },
                "required": ["service"],
                "additionalProperties": False,
            },
        },
    },
]
