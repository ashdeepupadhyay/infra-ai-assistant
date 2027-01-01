"""Heading-aware Markdown chunker preserving exact 1-indexed file line numbers.

Why line numbers matter: every retrieved chunk can be cited as
``nginx/ARTICLE.md:192-215`` so engineers can jump straight to the source line.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

# Vendor, VCS, and cache dirs we must NEVER index (e.g. Terraform provider CHANGELOG.md).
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
        "dist",
        "build",
    }
)

_HEADING_RE = re.compile(r"^(#{1,4})\s+(.*\S)\s*$")
_FENCE_RE = re.compile(r"^\s*```")


@dataclass(frozen=True, slots=True)
class DocChunk:
    """A single indexable section of a Markdown document with exact line bounds."""

    source_path: str
    heading: str
    start_line: int
    end_line: int
    content: str
    content_hash: str
    token_est: int

    @property
    def citation(self) -> str:
        return f"{self.source_path}:{self.start_line}-{self.end_line}"

    @property
    def embed_text(self) -> str:
        """Context-enriched text sent to the embedding model."""
        if self.heading:
            return f"File: {self.source_path}\nSection: {self.heading}\n\n{self.content}"
        return f"File: {self.source_path}\n\n{self.content}"


def _hash_text(source_path: str, heading: str, content: str) -> str:
    payload = f"{source_path}\n{heading}\n{content}".encode()
    return hashlib.sha256(payload).hexdigest()


def _estimate_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4)


def discover_markdown_files(docs_dir: Path) -> list[Path]:
    """Recursively list ``*.md`` files while skipping vendor/cache directories."""
    root = docs_dir.resolve()
    if not root.exists():
        raise FileNotFoundError(f"DOCS_DIR does not exist: {root}")

    files: list[Path] = []
    for path in sorted(root.rglob("*.md")):
        rel_parts = path.relative_to(root).parts
        if any(part in EXCLUDED_DIRS for part in rel_parts):
            continue
        if path.is_file():
            files.append(path)
    return files


def _make_chunk(source_path: str, heading: str, lines: list[tuple[int, str]]) -> DocChunk | None:
    # Trim leading/trailing blank lines while preserving exact original line numbers.
    start = 0
    end = len(lines)
    while start < end and not lines[start][1].strip():
        start += 1
    while end > start and not lines[end - 1][1].strip():
        end -= 1
    if start == end:
        return None

    trimmed = lines[start:end]
    start_line = trimmed[0][0]
    end_line = trimmed[-1][0]
    content = "\n".join(line for _, line in trimmed)
    return DocChunk(
        source_path=source_path,
        heading=heading,
        start_line=start_line,
        end_line=end_line,
        content=content,
        content_hash=_hash_text(source_path, heading, content),
        token_est=_estimate_tokens(content),
    )


def chunk_markdown(
    text: str,
    source_path: str,
    *,
    max_chars: int = 1200,
    overlap_lines: int = 2,
) -> list[DocChunk]:
    """Split Markdown by headings first, then pack/split lines within ``max_chars``.

    Tracks fenced code blocks so ``# comments`` inside bash/YAML snippets are
    never mistaken for Markdown headings.
    """
    raw_lines = text.splitlines()
    if not raw_lines:
        return []

    sections: list[tuple[str, list[tuple[int, str]]]] = []
    heading_stack: dict[int, str] = {}
    current_heading = ""
    current_lines: list[tuple[int, str]] = []
    in_fence = False

    for line_no, line in enumerate(raw_lines, start=1):
        if _FENCE_RE.match(line):
            in_fence = not in_fence
            current_lines.append((line_no, line))
            continue

        heading_match = None if in_fence else _HEADING_RE.match(line)
        if heading_match:
            if current_lines:
                sections.append((current_heading, current_lines))
                current_lines = []
            level = len(heading_match.group(1))
            title = heading_match.group(2).strip()
            heading_stack = {lvl: val for lvl, val in heading_stack.items() if lvl < level}
            heading_stack[level] = title
            current_heading = " > ".join(heading_stack[lvl] for lvl in sorted(heading_stack))
            current_lines.append((line_no, line))
        else:
            current_lines.append((line_no, line))

    if current_lines:
        sections.append((current_heading, current_lines))

    chunks: list[DocChunk] = []
    for heading, sec_lines in sections:
        total_len = sum(len(line) + 1 for _, line in sec_lines)
        if total_len <= max_chars:
            chunk = _make_chunk(source_path, heading, sec_lines)
            if chunk:
                chunks.append(chunk)
            continue

        buf: list[tuple[int, str]] = []
        buf_len = 0
        for item in sec_lines:
            line_len = len(item[1]) + 1
            if buf and buf_len + line_len > max_chars:
                chunk = _make_chunk(source_path, heading, buf)
                if chunk:
                    chunks.append(chunk)
                tail = buf[-overlap_lines:] if overlap_lines > 0 else []
                buf = list(tail)
                buf_len = sum(len(line) + 1 for _, line in buf)
            buf.append(item)
            buf_len += line_len

        if buf:
            chunk = _make_chunk(source_path, heading, buf)
            if chunk:
                chunks.append(chunk)

    return chunks
