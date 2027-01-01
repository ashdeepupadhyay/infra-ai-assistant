from step3_guardrails.citations import extract_citations, verify_citations


def test_extract_citations_deduplicates_in_order() -> None:
    text = (
        "Nginx used max_fails=3 [nginx/ARTICLE.md:192-203], "
        "see [k8s/README.md:76] and again [nginx/ARTICLE.md:192-203]."
    )
    assert extract_citations(text) == ["nginx/ARTICLE.md:192-203", "k8s/README.md:76"]


def test_verify_citations_flags_hallucinated_source_and_line_range() -> None:
    allowed = ["nginx/ARTICLE.md:192-203"]
    text = (
        "Valid exact [nginx/ARTICLE.md:192-203], "
        "valid file [nginx/ARTICLE.md], "
        "fake lines [nginx/ARTICLE.md:999-1010], "
        "fake file [aws/fake.md:1-5]."
    )
    res = verify_citations(text, allowed)
    assert res.valid == ["nginx/ARTICLE.md:192-203", "nginx/ARTICLE.md"]
    assert res.invalid == ["nginx/ARTICLE.md:999-1010", "aws/fake.md:1-5"]
    assert res.has_citations is True
    assert res.citation_precision == 0.5


def test_verify_citations_when_none_present() -> None:
    res = verify_citations("No citations here.", ["nginx/ARTICLE.md:192-203"])
    assert res.has_citations is False
    assert res.citation_precision == 0.0
    assert res.invalid == []
