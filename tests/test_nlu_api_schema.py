
import json
import pytest

from unittest.mock import Mock
from pydantic import ValidationError

from src.nlu_schema import NLUExtraction
from src.nlu_api_schema import NLUExtractionAPISchema
from src.nlu_generation import generate_nlu_extraction


# Test 1: API schema excludes unsupported constraint

def test_api_schema_compatibility():

    schema = NLUExtractionAPISchema.model_json_schema()

    assert "additionalProperties" not in schema


# Test 2: Original schema retains strict field validation

def test_original_schema_constraint():

    schema = NLUExtraction.model_json_schema()

    assert schema["additionalProperties"] is False


# Test 3: Both schemas contain identical fields

def test_schema_field_consistency():

    assert set(
        NLUExtraction.model_fields
    ) == set(
        NLUExtractionAPISchema.model_fields
    )


# Test 4: Valid API extraction

def test_valid_api_extraction():

    result = NLUExtractionAPISchema(
        intent="provide_details",
        test_mentions=["CBC"],
        date_expression="tomorrow",
        time_expression="9 AM"
    )

    assert result.test_mentions == ["CBC"]
    assert result.date_expression == "tomorrow"


# Test 5: Original schema rejects unexpected fields

def test_original_schema_rejects_extra_fields():

    with pytest.raises(ValidationError):

        NLUExtraction(
            intent="provide_test",
            test_mentions=["CBC"],
            unexpected_field="invalid"
        )


# Test 6: API schema ignores unexpected fields

def test_api_schema_ignores_extra_fields():

    result = NLUExtractionAPISchema(
        intent="provide_test",
        test_mentions=["CBC"],
        unexpected_field="invalid"
    )

    assert "unexpected_field" not in result.model_dump()


# Test 7: API schema still rejects invalid intents

def test_api_schema_invalid_intent():

    with pytest.raises(ValidationError):

        NLUExtractionAPISchema(
            intent="book_flight"
        )


# Test 8: Successful generation wrapper

def test_generation_success():

    llm = Mock()

    raw_data = {
        "intent": "provide_test",
        "test_mentions": ["CBC"]
    }

    llm.generate_structured.return_value = {
        "status": "success",
        "text": json.dumps(raw_data),
        "data": raw_data,
        "fallback_required": False
    }

    result = generate_nlu_extraction(
        llm,
        "CBC",
        "Extract entities."
    )

    assert result["status"] == "success"
    assert result["data"]["test_mentions"] == ["CBC"]
    assert result["fallback_required"] is False


# Test 9: Wrapper uses API-compatible schema

def test_generation_uses_api_schema():

    llm = Mock()

    llm.generate_structured.return_value = {
        "status": "failed",
        "fallback_required": True
    }

    generate_nlu_extraction(
        llm,
        "CBC",
        "Extract entities."
    )

    arguments = (
        llm.generate_structured.call_args.kwargs
    )

    assert (
        arguments["response_schema"]
        is NLUExtractionAPISchema
    )


# Test 10: Unexpected raw response fields rejected

def test_generation_rejects_extra_fields():

    llm = Mock()

    raw_data = {
        "intent": "provide_test",
        "test_mentions": ["CBC"],
        "unexpected_field": "invalid"
    }

    llm.generate_structured.return_value = {
        "status": "success",
        "text": json.dumps(raw_data),
        "data": {
            "intent": "provide_test",
            "test_mentions": ["CBC"]
        },
        "fallback_required": False
    }

    result = generate_nlu_extraction(
        llm,
        "CBC",
        "Extract entities."
    )

    assert result["status"] == "failed"
    assert result["error_type"] == "nlu_validation_error"
    assert result["fallback_required"] is True
    assert result["data"] is None


# Test 11: API failure propagated correctly

def test_generation_api_failure():

    llm = Mock()

    llm.generate_structured.return_value = {
        "status": "failed",
        "error_code": 503,
        "fallback_required": True
    }

    result = generate_nlu_extraction(
        llm,
        "CBC",
        "Extract entities."
    )

    assert result["status"] == "failed"
    assert result["error_code"] == 503
    assert result["fallback_required"] is True


# Test 12: Invalid raw JSON rejected

def test_generation_invalid_json():

    llm = Mock()

    llm.generate_structured.return_value = {
        "status": "success",
        "text": "invalid JSON",
        "data": {},
        "fallback_required": False
    }

    result = generate_nlu_extraction(
        llm,
        "CBC",
        "Extract entities."
    )

    assert result["status"] == "failed"
    assert result["fallback_required"] is True
