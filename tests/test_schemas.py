"""Unit tests for StructuredResponse schema validation and JSON parsing."""

from __future__ import annotations

import json
import pytest

from src.schemas import StructuredResponse, parse_structured_response


def test_parse_valid_structured_response() -> None:
    payload = {
        "summary": "Python uses indentation to define code blocks.",
        "detailed_answer": "In Python, whitespace indentation groups statements into blocks.",
        "key_points": ["Uses 4 spaces by convention", "Improves readability"],
        "category": "coding",
        "confidence": "high",
        "follow_up_questions": ["How does PEP 8 recommend formatting long lines?"],
    }
    parsed = parse_structured_response(json.dumps(payload))
    assert isinstance(parsed, StructuredResponse)
    assert parsed.summary == payload["summary"]
    assert parsed.confidence == "high"
    assert len(parsed.key_points) == 2


def test_parse_strips_markdown_code_fences() -> None:
    raw = """```json
    {
      "summary": "  Concise answer. ",
      "detailed_answer": "  Detailed explanation. ",
      "key_points": [" Point 1 ", "   ", "Point 2"],
      "category": "   ",
      "confidence": "medium",
      "follow_up_questions": [" Next question? ", ""]
    }
    ```"""
    parsed = parse_structured_response(raw)
    assert parsed.summary == "Concise answer."
    assert parsed.detailed_answer == "Detailed explanation."
    assert parsed.key_points == ["Point 1", "Point 2"]
    assert parsed.category == "general"
    assert parsed.follow_up_questions == ["Next question?"]


def test_parse_rejects_empty_or_whitespace_payload() -> None:
    with pytest.raises(ValueError, match="empty"):
        parse_structured_response("   ")


def test_parse_rejects_blank_required_fields() -> None:
    bad_payload = json.dumps({"summary": "   ", "detailed_answer": "Valid"})
    with pytest.raises(ValueError, match="validation"):
        parse_structured_response(bad_payload)


def test_parse_rejects_invalid_confidence_level() -> None:
    bad_payload = json.dumps(
        {
            "summary": "Summary",
            "detailed_answer": "Answer",
            "confidence": "certain",
        }
    )
    with pytest.raises(ValueError, match="validation"):
        parse_structured_response(bad_payload)


def test_structured_response_generates_json_schema() -> None:
    schema = StructuredResponse.model_json_schema()
    assert schema["type"] == "object"
    assert "summary" in schema["properties"]
    assert "detailed_answer" in schema["properties"]
