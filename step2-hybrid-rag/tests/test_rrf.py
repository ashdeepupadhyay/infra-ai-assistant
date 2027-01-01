import pytest

from step2_rag.rrf import build_fts_query, reciprocal_rank_fusion


def test_rrf_boosts_document_ranked_well_in_both_lists() -> None:
    # doc 2 is rank 2 in vector AND rank 2 in FTS -> beats single-list rank-1 winners!
    fused = reciprocal_rank_fusion([1, 2, 3], [4, 2, 5], k=60)
    assert fused[0].doc_id == 2
    assert fused[0].vector_rank == 2
    assert fused[0].fts_rank == 2
    expected = round(1 / 62 + 1 / 62, 8)
    assert fused[0].rrf_score == pytest.approx(expected)


def test_rrf_deduplicates_and_respects_top_n() -> None:
    fused = reciprocal_rank_fusion([10, 10, 20], [20, 30], k=60, top_n=2)
    assert len(fused) == 2
    assert fused[0].doc_id == 20
    assert fused[1].doc_id == 10


def test_build_fts_query_preserves_infra_tokens_and_drops_stopwords() -> None:
    q = "What does SEMAPHORE_DB_DIALECT=sqlite do on port 8443?"
    tsq = build_fts_query(q)
    terms = set(tsq.split(" | "))
    assert "semaphore_db_dialect" in terms
    assert "sqlite" in terms
    assert "8443" in terms
    assert "what" not in terms
    assert "does" not in terms
    assert "on" not in terms


def test_build_fts_query_handles_empty_or_stopwords_only() -> None:
    assert build_fts_query("what is the") == ""
