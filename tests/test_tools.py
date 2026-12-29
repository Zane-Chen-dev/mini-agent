import pytest

from app.tools.calculator import CALCULATOR, calculate
from app.tools.registry import Registry, ToolInputError


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        ("(125+75)×38", "7600"),
        ("-2.5 * (4 - 1)", "-7.5"),
        ("0.1+0.2", "0.3"),
        ("（8−1）÷2", "3.5"),
        ("-(+3)", "-3"),
        ("2+3*4", "14"),
        ("0/-1", "0"),
    ],
)
def test_numeric_results(expr, expected):
    assert calculate(expr) == expected


@pytest.mark.parametrize(
    "expr",
    [
        "5/0",
        "1//2",
        "2**8",
        "abs(-1)",
        "1e10",
        "4+",
        "1+2;3",
        "3,4",
        "1" * 161,
        "(" * 17 + "1" + ")" * 17,
        "-" * 21 + "1",
        "9" * 29,
        "1_000",
        " ",
        "0/0",
    ],
)
def test_rejects_unsupported_or_unbounded_calculations(expr):
    with pytest.raises(ToolInputError):
        calculate(expr)


@pytest.mark.parametrize(
    "raw",
    [
        '["1+1"]',
        '""',
        "1",
        "null",
        "true",
        "{}",
        "{",
        '{"expression":1}',
        '{"expression":"1+1","session_id":"another"}',
        '{"expression":"1+1","operation_id":"test"}',
        '{"expression":"1+1","retry":true}',
    ],
)
def test_schema_rejects_untrusted_arguments(raw):
    out = Registry(CALCULATOR).execute("calculator", raw)
    assert out.status == "invalid_arguments"
    assert "another" not in out.content


def test_registry():
    schema = Registry(CALCULATOR).schemas()[0]["function"]
    assert schema["name"] == "calculator"
    assert schema["description"]
    assert schema["parameters"]["required"] == ["expression"]
    assert schema["parameters"]["additionalProperties"] is False
    with pytest.raises(ValueError, match="Duplicate tool"):
        Registry(CALCULATOR, CALCULATOR)
