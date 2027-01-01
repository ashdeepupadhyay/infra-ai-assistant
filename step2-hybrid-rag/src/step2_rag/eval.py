"""Deterministic retrieval evaluation: Hit@k, Recall@k, and MRR.

Compares vector-only (pgvector cosine), FTS-only (Postgres 'simple' tsvector),
and Hybrid RRF (k=60) across exact, conceptual, and mixed infra questions.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import statistics
from pathlib import Path
from typing import Any

from step2_rag.config import Settings
from step2_rag.retriever import HybridRetriever, SearchHit, SearchMode

MODES: tuple[SearchMode, ...] = ("vector", "fts", "hybrid")


def is_relevant(hit: SearchHit, expected_paths: list[str], must_contain: list[str]) -> bool:
    """A hit is relevant if its file matches AND (when specified) contains key terms."""
    path_ok = hit.source_path in expected_paths
    if not path_ok:
        return False
    if not must_contain:
        return True
    haystack = f"{hit.heading}\n{hit.content}".lower()
    return any(term.lower() in haystack for term in must_contain)


def score_query(
    hits: list[SearchHit],
    expected_paths: list[str],
    must_contain: list[str],
    *,
    k: int = 5,
) -> dict[str, Any]:
    """Compute Hit@1, Hit@3, Hit@k, Recall@k (unique expected files hit), and RR."""
    top_hits = hits[:k]
    rel_flags = [is_relevant(h, expected_paths, must_contain) for h in top_hits]

    first_rank: int | None = None
    for idx, rel in enumerate(rel_flags, start=1):
        if rel:
            first_rank = idx
            break

    matched_paths = {h.source_path for h, rel in zip(top_hits, rel_flags, strict=True) if rel}
    recall_k = len(matched_paths) / max(len(set(expected_paths)), 1)

    return {
        "hit_at_1": 1.0 if (first_rank is not None and first_rank <= 1) else 0.0,
        "hit_at_3": 1.0 if (first_rank is not None and first_rank <= 3) else 0.0,
        "hit_at_k": 1.0 if first_rank is not None else 0.0,
        "recall_at_k": round(recall_k, 4),
        "reciprocal_rank": round(1.0 / first_rank, 4) if first_rank is not None else 0.0,
        "first_relevant_rank": first_rank,
        "top_citations": [h.citation for h in top_hits],
    }


def aggregate_scores(records: list[dict[str, Any]]) -> dict[str, float]:
    if not records:
        return {
            "count": 0,
            "hit_at_1": 0.0,
            "hit_at_3": 0.0,
            "hit_at_5": 0.0,
            "recall_at_5": 0.0,
            "mrr": 0.0,
        }
    return {
        "count": len(records),
        "hit_at_1": round(statistics.mean(r["hit_at_1"] for r in records), 4),
        "hit_at_3": round(statistics.mean(r["hit_at_3"] for r in records), 4),
        "hit_at_5": round(statistics.mean(r["hit_at_k"] for r in records), 4),
        "recall_at_5": round(statistics.mean(r["recall_at_k"] for r in records), 4),
        "mrr": round(statistics.mean(r["reciprocal_rank"] for r in records), 4),
        "avg_latency_ms": round(statistics.mean(r["latency_ms"] for r in records), 2),
    }


def run_eval(
    retriever: HybridRetriever,
    questions: list[dict[str, Any]],
    *,
    k: int = 5,
) -> dict[str, Any]:
    by_mode: dict[str, dict[str, Any]] = {}

    for mode in MODES:
        records: list[dict[str, Any]] = []
        for item in questions:
            res = retriever.search(item["question"], mode=mode, top_k=k)
            scored = score_query(
                res.hits,
                item["expected_paths"],
                item.get("must_contain", []),
                k=k,
            )
            records.append(
                {
                    "id": item["id"],
                    "category": item["category"],
                    "question": item["question"],
                    "latency_ms": res.latency_ms,
                    **scored,
                }
            )

        categories: dict[str, dict[str, float]] = {}
        for cat in sorted({r["category"] for r in records}):
            categories[cat] = aggregate_scores([r for r in records if r["category"] == cat])

        by_mode[mode] = {
            "overall": aggregate_scores(records),
            "by_category": categories,
            "details": records,
        }

    return {
        "timestamp_utc": dt.datetime.now(dt.UTC).isoformat(),
        "top_k": k,
        "rrf_k": retriever.settings.rrf_k,
        "embed_model": retriever.settings.embed_model,
        "question_count": len(questions),
        "modes": by_mode,
    }


def _print_summary(report: dict[str, Any]) -> None:
    print(
        f"\nRetrieval Eval ({report['question_count']} questions, "
        f"k={report['top_k']}, rrf_k={report['rrf_k']}, embed={report['embed_model']})"
    )
    print("-" * 86)
    header = (
        f"{'Mode':<10} {'Hit@1':>8} {'Hit@3':>8} {'Hit@5':>8} "
        f"{'Recall@5':>10} {'MRR':>8} {'Latency(ms)':>13}"
    )
    print(header)
    print("-" * 86)
    for mode in MODES:
        s = report["modes"][mode]["overall"]
        print(
            f"{mode:<10} {s['hit_at_1']:>8.3f} {s['hit_at_3']:>8.3f} {s['hit_at_5']:>8.3f} "
            f"{s['recall_at_5']:>10.3f} {s['mrr']:>8.3f} {s['avg_latency_ms']:>13.2f}"
        )
    print("-" * 86)
    for cat in ("exact", "conceptual", "mixed"):
        print(f"\nCategory: {cat}")
        for mode in MODES:
            c = report["modes"][mode]["by_category"].get(cat)
            if c:
                print(
                    f"  {mode:<8} Hit@1={c['hit_at_1']:.3f} Hit@5={c['hit_at_5']:.3f} "
                    f"MRR={c['mrr']:.3f} (n={c['count']})"
                )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run deterministic retrieval evaluation.")
    parser.add_argument("--questions", default="eval/questions.json")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--output", default="results/eval_latest.json")
    args = parser.parse_args(argv)

    settings = Settings()
    retriever = HybridRetriever(settings=settings)
    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    report = run_eval(retriever, questions, k=args.k)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _print_summary(report)
    print(f"\nSaved eval report to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
