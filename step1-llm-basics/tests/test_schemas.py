import pytest
from pydantic import ValidationError

from step1_llm.schemas import InfraDiagnostic, extract_json_object


def test_infra_diagnostic_valid_strict() -> None:
    raw = (
        '{"service":"nginx","severity":"critical","root_cause":"Upstream container down",'
        '"affected_ports":[8443],"recommended_actions":["Restart upstream"],"confidence":0.9}'
    )
    parsed = InfraDiagnostic.model_validate_json(raw)
    assert parsed.service == "nginx"
    assert parsed.affected_ports == [8443]


def test_infra_diagnostic_rejects_port_string_coercion() -> None:
    raw = (
        '{"service":"nginx","severity":"high","root_cause":"502 error",'
        '"affected_ports":["8443"],"recommended_actions":["Check logs"],"confidence":0.8}'
    )
    with pytest.raises(ValidationError):
        InfraDiagnostic.model_validate_json(raw)


def test_infra_diagnostic_rejects_extra_keys_and_bad_port() -> None:
    raw = (
        '{"service":"nginx","severity":"high","root_cause":"502 error",'
        '"affected_ports":[70000],"recommended_actions":["Check logs"],"confidence":0.8,"extra":1}'
    )
    with pytest.raises(ValidationError):
        InfraDiagnostic.model_validate_json(raw)


def test_infra_diagnostic_rejects_confidence_out_of_range() -> None:
    raw = (
        '{"service":"docker","severity":"medium","root_cause":"OOMKilled",'
        '"affected_ports":[],"recommended_actions":["Raise limit"],"confidence":1.5}'
    )
    with pytest.raises(ValidationError):
        InfraDiagnostic.model_validate_json(raw)


def test_extract_json_object_from_fenced_and_prose() -> None:
    text = (
        "Here is the result:\n"
        "```json\n"
        '{"root_cause": "brace } inside string", "nested": {"a": 1}}\n'
        "```\nDone."
    )
    expected = '{"root_cause": "brace } inside string", "nested": {"a": 1}}'
    assert extract_json_object(text) == expected


def test_extract_json_object_errors() -> None:
    with pytest.raises(ValueError, match="Empty"):
        extract_json_object("   ")
    with pytest.raises(ValueError, match="No JSON object"):
        extract_json_object("no braces here")
    with pytest.raises(ValueError, match="Unbalanced"):
        extract_json_object('{"a": 1')
