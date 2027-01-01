from step2_rag.eval import aggregate_scores, score_query
from step2_rag.retriever import SearchHit


def _hit(hit_id: int, path: str, content: str) -> SearchHit:
    return SearchHit(
        id=hit_id,
        citation=f"{path}:1-10",
        source_path=path,
        heading="Section",
        start_line=1,
        end_line=10,
        content=content,
        score=0.5,
    )


def test_score_query_hit_and_mrr() -> None:
    hits = [
        _hit(1, "other.md", "irrelevant"),
        _hit(2, "nginx/ARTICLE.md", "max_fails=3 fail_timeout=5s"),
        _hit(3, "nginx/notes.md", "max_fails=3"),
    ]
    res = score_query(
        hits,
        expected_paths=["nginx/ARTICLE.md", "nginx/notes.md"],
        must_contain=["max_fails=3"],
        k=5,
    )
    assert res["hit_at_1"] == 0.0
    assert res["hit_at_3"] == 1.0
    assert res["hit_at_k"] == 1.0
    assert res["first_relevant_rank"] == 2
    assert res["reciprocal_rank"] == 0.5
    assert res["recall_at_k"] == 1.0


def test_aggregate_scores_averages_cleanly() -> None:
    agg = aggregate_scores(
        [
            {
                "hit_at_1": 1.0,
                "hit_at_3": 1.0,
                "hit_at_k": 1.0,
                "recall_at_k": 1.0,
                "reciprocal_rank": 1.0,
                "latency_ms": 10.0,
            },
            {
                "hit_at_1": 0.0,
                "hit_at_3": 1.0,
                "hit_at_k": 1.0,
                "recall_at_k": 0.5,
                "reciprocal_rank": 0.5,
                "latency_ms": 30.0,
            },
        ]
    )
    assert agg["hit_at_1"] == 0.5
    assert agg["hit_at_3"] == 1.0
    assert agg["recall_at_5"] == 0.75
    assert agg["mrr"] == 0.75
    assert agg["avg_latency_ms"] == 20.0
