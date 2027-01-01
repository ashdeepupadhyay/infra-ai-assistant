from step3_guardrails.faithfulness import check_numeric_grounding


def test_numeric_grounding_passes_when_all_numbers_are_in_context() -> None:
    ctx = "Final balanced config served 35,911 requests with 0 502s and p50 2.02ms."
    ans = "It served 35,911 requests with zero 502s [nginx/ARTICLE.md:192-203]."
    res = check_numeric_grounding(ans, ctx)
    assert res.numeric_grounded is True
    assert res.ungrounded_numbers == []


def test_numeric_grounding_catches_fabricated_port_or_timeout() -> None:
    ctx = "Kubernetes HPA waited 300s before scaling down from 5 to 2."
    ans = "Set initialDelaySeconds to 900s on port 8443."
    res = check_numeric_grounding(ans, ctx)
    assert res.numeric_grounded is False
    assert "8443" in res.ungrounded_numbers


def test_numeric_grounding_ignores_echoed_doc_source_tag() -> None:
    ctx = "Prometheus listens on 9090."
    ans = '<doc source="observability/README.md:20-27"> Prometheus listens on 9090. </doc>'
    res = check_numeric_grounding(ans, ctx)
    assert res.numeric_grounded is True
    assert res.ungrounded_numbers == []
