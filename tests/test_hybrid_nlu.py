
import json

import pytest

from unittest.mock import Mock

from src.nlu import HybridNLU

from src.retriever import LabRetriever


# ==========================================
# 1. MOCK LLM RESPONSES
# ==========================================

def successful_response(**overrides):

    data = {
        "intent": "provide_test",
        "test_mentions": ["CBC"],
        "negated_tests": [],
        "date_expression": None,
        "time_expression": None,
        "confirmation": None,
        "preparation_topic": None
    }

    data.update(overrides)

    return {
        "status": "success",
        "model": "mock-gemini",
        "text": json.dumps(data),
        "data": data,
        "latency_ms": 100.0,
        "input_tokens": 100,
        "output_tokens": 30,
        "total_tokens": 130,
        "attempts": 1,
        "retry_count": 0,
        "error_type": None,
        "error_code": None,
        "fallback_required": False
    }


def failed_response(
    error_type="ServiceUnavailable",
    error_code=503
):

    return {
        "status": "failed",
        "model": "mock-gemini",
        "text": None,
        "data": None,
        "latency_ms": 100.0,
        "input_tokens": None,
        "output_tokens": None,
        "total_tokens": None,
        "attempts": 1,
        "retry_count": 0,
        "error_type": error_type,
        "error_code": error_code,
        "fallback_required": True
    }


# ==========================================
# 2. FIXTURES
# ==========================================

@pytest.fixture(scope="module")
def retriever():

    return LabRetriever()


@pytest.fixture
def mock_llm():

    return Mock()


@pytest.fixture
def nlu(retriever, mock_llm):

    return HybridNLU(
        retriever=retriever,
        llm=mock_llm
    )


# ==========================================
# 3. SUCCESSFUL LLM EXECUTION
# ==========================================

def test_llm_success(nlu, mock_llm):

    mock_llm.generate_structured.return_value = (
        successful_response()
    )

    result = nlu.understand("CBC")

    assert result["status"] == "success"

    assert result["source"] == "llm"

    assert result["fallback_used"] is False

    assert result["data"]["test_mentions"] == [
        "CBC"
    ]


def test_llm_metadata(nlu, mock_llm):

    mock_llm.generate_structured.return_value = (
        successful_response()
    )

    result = nlu.understand("CBC")

    metadata = result["llm_metadata"]

    assert metadata["total_tokens"] == 130

    assert metadata["model"] == "mock-gemini"


def test_llm_called_once(nlu, mock_llm):

    mock_llm.generate_structured.return_value = (
        successful_response()
    )

    nlu.understand("CBC")

    mock_llm.generate_structured.assert_called_once()


def test_llm_typo_preserved(nlu, mock_llm):

    mock_llm.generate_structured.return_value = (
        successful_response(
            test_mentions=["vitmin D test"]
        )
    )

    result = nlu.understand(
        "I need a vitmin D test"
    )

    assert result["data"]["test_mentions"] == [
        "vitmin D test"
    ]


# ==========================================
# 4. AUTOMATIC FALLBACK
# ==========================================

@pytest.mark.parametrize(
    "error_type, error_code",
    [
        ("ServiceUnavailable", 503),
        ("RateLimitError", 429),
        ("AuthenticationError", 401),
        ("TimeoutError", None),
        ("ConnectionError", None),
        ("invalid_json", None),
        ("schema_validation_error", None),
        ("llm_disabled", None)
    ]
)
def test_automatic_fallback(
    nlu,
    mock_llm,
    error_type,
    error_code
):

    mock_llm.generate_structured.return_value = (
        failed_response(
            error_type,
            error_code
        )
    )

    result = nlu.understand("CBC")

    assert result["status"] == "success"

    assert result["source"] == "rule_based"

    assert result["fallback_used"] is True

    assert result["fallback_reason"] == (
        error_type
    )

    assert result["data"]["test_mentions"] == [
        "CBC"
    ]


def test_fallback_metadata_preserved(
    nlu,
    mock_llm
):

    mock_llm.generate_structured.return_value = (
        failed_response()
    )

    result = nlu.understand("CBC")

    assert (
        result["llm_metadata"]["error_code"]
        == 503
    )


def test_fallback_typo_recovery(
    nlu,
    mock_llm
):

    mock_llm.generate_structured.return_value = (
        failed_response()
    )

    result = nlu.understand(
        "I need a vitmin D test"
    )

    assert result["data"]["intent"] == (
        "provide_test"
    )

    assert result["data"]["test_mentions"] == [
        "vitmin D test"
    ]


# ==========================================
# 5. EXPLICIT OFFLINE MODE
# ==========================================

def test_offline_mode(retriever):

    nlu = HybridNLU(
        retriever=retriever,
        use_llm=False
    )

    result = nlu.understand("CBC")

    assert result["status"] == "success"

    assert result["source"] == "rule_based"

    assert result["fallback_used"] is False

    assert result["fallback_reason"] == (
        "llm_disabled"
    )

    assert result["llm_metadata"] is None


def test_offline_mode_no_api_call(
    retriever,
    mock_llm
):

    nlu = HybridNLU(
        retriever=retriever,
        llm=mock_llm,
        use_llm=False
    )

    nlu.understand("CBC")

    mock_llm.generate_structured.assert_not_called()


# ==========================================
# 6. INVALID LLM OUTPUT
# ==========================================

def test_invalid_llm_intent(nlu, mock_llm):

    mock_llm.generate_structured.return_value = (
        successful_response(
            intent="invalid_intent"
        )
    )

    result = nlu.understand("CBC")

    assert result["source"] == "rule_based"

    assert result["fallback_used"] is True


def test_unexpected_llm_field(nlu, mock_llm):

    mock_llm.generate_structured.return_value = (
        successful_response(
            unexpected_field="invalid"
        )
    )

    result = nlu.understand("CBC")

    assert result["source"] == "rule_based"

    assert result["fallback_used"] is True


# ==========================================
# 7. COMMON CONSISTENCY VALIDATION
# ==========================================

def test_llm_conflicting_tests(
    nlu,
    mock_llm
):

    mock_llm.generate_structured.return_value = (
        successful_response(
            test_mentions=["CBC"],
            negated_tests=["Complete Blood Count"]
        )
    )

    result = nlu.understand(
        "I need CBC, not Complete Blood Count"
    )

    assert result["status"] == "failed"

    assert result["error_type"] == (
        "conflicting_entities"
    )

    assert result["fallback_used"] is False


def test_fallback_conflicting_tests(
    nlu,
    mock_llm
):

    mock_llm.generate_structured.return_value = (
        failed_response()
    )

    result = nlu.understand(
        "I need CBC, not Complete Blood Count"
    )

    assert result["status"] == "failed"

    assert result["error_type"] == (
        "conflicting_entities"
    )

    assert result["fallback_used"] is True


def test_llm_greeting_cleanup(nlu, mock_llm):

    mock_llm.generate_structured.return_value = (
        successful_response(
            intent="greeting",
            test_mentions=[],
            time_expression="morning"
        )
    )

    result = nlu.understand("Good morning")

    assert result["data"]["time_expression"] is None


def test_llm_out_of_scope_cleanup(
    nlu,
    mock_llm
):

    mock_llm.generate_structured.return_value = (
        successful_response(
            intent="out_of_scope",
            test_mentions=[],
            date_expression="tomorrow"
        )
    )

    result = nlu.understand(
        "Tell me the weather tomorrow"
    )

    assert result["data"]["date_expression"] is None


def test_llm_confirmation_consistency(
    nlu,
    mock_llm
):

    mock_llm.generate_structured.return_value = (
        successful_response(
            confirmation=True
        )
    )

    result = nlu.understand("CBC")

    assert result["data"]["confirmation"] is None



# 8. INPUT VALIDATION


@pytest.mark.parametrize(
    "message",
    [None, 123, [], {}, "", "   "]
)
def test_invalid_input(
    nlu,
    mock_llm,
    message
):

    result = nlu.understand(message)

    assert result["status"] == "failed"

    assert result["error_type"] == "invalid_input"

    mock_llm.generate_structured.assert_not_called()


def test_message_too_long(nlu, mock_llm):

    result = nlu.understand("x" * 2001)

    assert result["status"] == "failed"

    assert result["error_type"] == (
        "message_too_long"
    )

    mock_llm.generate_structured.assert_not_called()


# 9. RESPONSE CONTRACT


def test_common_response_keys(
    nlu,
    mock_llm
):

    mock_llm.generate_structured.return_value = (
        successful_response()
    )

    llm_result = nlu.understand("CBC")

    mock_llm.generate_structured.return_value = (
        failed_response()
    )

    fallback_result = nlu.understand("CBC")

    assert set(llm_result.keys()) == set(
        fallback_result.keys()
    )


def test_common_data_schema(nlu, mock_llm):

    mock_llm.generate_structured.return_value = (
        successful_response()
    )

    llm_result = nlu.understand("CBC")

    mock_llm.generate_structured.return_value = (
        failed_response()
    )

    fallback_result = nlu.understand("CBC")

    assert llm_result["data"] == (
        fallback_result["data"]
    )


def test_latency_recorded(nlu, mock_llm):

    mock_llm.generate_structured.return_value = (
        successful_response()
    )

    result = nlu.understand("CBC")

    assert result["latency_ms"] >= 0
