"""CLI for Step 2: index docs, run hybrid search, and ask cited questions."""

from __future__ import annotations

import argparse
import json
import time

from step2_rag.answer import answer_question
from step2_rag.chunker import chunk_markdown, discover_markdown_files
from step2_rag.config import Settings
from step2_rag.embeddings import EmbeddingClient
from step2_rag.retriever import HybridRetriever
from step2_rag.store import PgVectorStore


def cmd_index(settings: Settings, *, force: bool = False) -> dict:
    t0 = time.perf_counter()
    files = discover_markdown_files(settings.docs_dir)
    root = settings.docs_dir.resolve()

    all_chunks = []
    for path in files:
        rel = str(path.relative_to(root))
        text = path.read_text(encoding="utf-8", errors="replace")
        chunks = chunk_markdown(
            text,
            rel,
            max_chars=settings.chunk_max_chars,
            overlap_lines=settings.chunk_overlap_lines,
        )
        all_chunks.extend(chunks)

    store = PgVectorStore(settings.database_url)
    existing = {} if force else store.existing_hashes()
    valid_keys = {(c.source_path, c.start_line, c.end_line) for c in all_chunks}

    to_embed = [
        c
        for c in all_chunks
        if force or existing.get((c.source_path, c.start_line, c.end_line)) != c.content_hash
    ]
    skipped = len(all_chunks) - len(to_embed)

    if to_embed:
        embedder = EmbeddingClient(settings)
        vectors = embedder.embed_texts([c.embed_text for c in to_embed], batch_size=32)
        upserted = store.upsert_chunks(to_embed, vectors)
    else:
        upserted = 0

    deleted = store.delete_stale_chunks(valid_keys)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return {
        "docs_dir": str(root),
        "files_found": len(files),
        "chunks_total": len(all_chunks),
        "chunks_embedded": upserted,
        "chunks_skipped_unchanged": skipped,
        "chunks_deleted_stale": deleted,
        "elapsed_ms": elapsed_ms,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="step2-rag")
    sub = parser.add_subparsers(dest="command", required=True)

    p_idx = sub.add_parser("index", help="Chunk, embed, and upsert Markdown docs into pgvector.")
    p_idx.add_argument("--force", action="store_true", help="Re-embed all chunks ignoring hashes.")

    p_search = sub.add_parser("search", help="Run vector, FTS, or hybrid RRF search.")
    p_search.add_argument("query")
    p_search.add_argument("--mode", choices=("hybrid", "vector", "fts"), default="hybrid")
    p_search.add_argument("--top-k", type=int, default=5)

    p_ask = sub.add_parser("ask", help="Retrieve docs and answer with [file:start-end] citations.")
    p_ask.add_argument("question")
    p_ask.add_argument("--mode", choices=("hybrid", "vector", "fts"), default="hybrid")
    p_ask.add_argument("--top-k", type=int, default=4)
    p_ask.add_argument("--model", default=None)

    args = parser.parse_args(argv)
    settings = Settings()

    if args.command == "index":
        stats = cmd_index(settings, force=args.force)
        print(json.dumps(stats, indent=2))
        return 0

    retriever = HybridRetriever(settings=settings)
    if args.command == "search":
        res = retriever.search(args.query, mode=args.mode, top_k=args.top_k)
        print(f"mode={res.mode} latency={res.latency_ms}ms hits={len(res.hits)}\n")
        for idx, hit in enumerate(res.hits, start=1):
            ranks = f"vec={hit.vector_rank or '-'} fts={hit.fts_rank or '-'}"
            print(f"{idx}. [{hit.citation}] score={hit.score} ({ranks})")
            if hit.heading:
                print(f"   heading: {hit.heading}")
            preview = hit.content.replace("\n", " ")[:180]
            print(f"   {preview}...\n")
        return 0

    if args.command == "ask":
        res = answer_question(
            args.question,
            retriever,
            settings=settings,
            mode=args.mode,
            top_k=args.top_k,
            model=args.model,
        )
        print(res.answer)
        print(f"\n[citations] {', '.join(res.citations)}")
        print(
            f"[metrics] model={res.model} mode={res.mode} "
            f"retrieval={res.retrieval_ms}ms gen={res.generation_ms}ms"
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
