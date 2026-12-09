
import pytest

from unittest.mock import Mock, patch

from src.llm_resilience import ResilientLLMClient


# -------------------------------------------
# Helper functions
# -------------------------------------------

def success_response():

    return {
        "status": "success",
        "text": "Complete Blood Count",
        "data": None,
        "error_type": None,
        "error_code": None,
        "latency_ms": 100.0
    }


def failure_response(
    error_code=None,
    error_type="ServerError"
):

    return {
        "status": "failed",
        "text": None,
        "data": None,
        "error_type": error_type,
        "error_code": error_code,
        "latency_ms": 100.0
    }


@pytest.fixture
def mock_client():

    return Mock()


@pytest.fixture
def resilient_client(mock_client):

    return ResilientLLMClient(
        client=mock_client,
        max_retries=1,
        base_delay=0
    )


# -------------------------------------------
# Test 1: Immediate success
# -------------------------------------------

def test_immediate_success(
    resilient_client,
    mock_client
):

    mock_client.generate_text.return_value = (
        success_response()
    )

    result = resilient_client.generate_text(
        prompt="Expand CBC"
    )

    assert result["status"] == "success"
    assert result["attempts"] == 1
    assert result["retry_count"] == 0
    assert result["fallback_required"] is False

    mock_client.generate_text.assert_called_once()


# -------------------------------------------
# Test 2: Temporary failure then success
# -------------------------------------------

def test_503_then_success(
    resilient_client,
    mock_client
):

    mock_client.generate_text.side_effect = [
        failure_response(503),
        success_response()
    ]

    result = resilient_client.generate_text(
        prompt="Expand CBC"
    )

    assert result["status"] == "success"
    assert result["attempts"] == 2
    assert result["retry_count"] == 1
    assert result["fallback_required"] is False

    assert mock_client.generate_text.call_count == 2


# -------------------------------------------
# Test 3: Persistent server failure
# -------------------------------------------

def test_persistent_503_failure(
    resilient_client,
    mock_client
):

    mock_client.generate_text.return_value = (
        failure_response(503)
    )

    result = resilient_client.generate_text(
        prompt="Expand CBC"
    )

    assert result["status"] == "failed"
    assert result["attempts"] == 2
    assert result["retry_count"] == 1
    assert result["fallback_required"] is True


# -------------------------------------------
# Tests 4-8: Permanent HTTP failures
# -------------------------------------------

@pytest.mark.parametrize(
    "error_code",
    [400, 401, 403, 404, 429]
)
def test_non_retryable_http_errors(
    resilient_client,
    mock_client,
    error_code
):

    mock_client.generate_text.return_value = (
        failure_response(
            error_code,
            "ClientError"
        )
    )

    result = resilient_client.generate_text(
        prompt="Expand CBC"
    )

    assert result["status"] == "failed"
    assert result["attempts"] == 1
    assert result["retry_count"] == 0
    assert result["fallback_required"] is True

    mock_client.generate_text.assert_called_once()


# -------------------------------------------
# Test 9: Timeout followed by success
# -------------------------------------------

def test_timeout_then_success(
    resilient_client,
    mock_client
):

    mock_client.generate_text.side_effect = [
        failure_response(
            error_type="TimeoutError"
        ),
        success_response()
    ]

    result = resilient_client.generate_text(
        prompt="Expand CBC"
    )

    assert result["status"] == "success"
    assert result["attempts"] == 2


# -------------------------------------------
# Test 10: Disabled LLM
# -------------------------------------------

def test_disabled_llm_no_retry(
    resilient_client,
    mock_client
):

    mock_client.generate_text.return_value = (
        failure_response(
            error_type="llm_disabled"
        )
    )

    result = resilient_client.generate_text(
        prompt="Expand CBC"
    )

    assert result["attempts"] == 1
    assert result["fallback_required"] is True


# -------------------------------------------
# Test 11: Invalid JSON
# -------------------------------------------

def test_invalid_json_no_retry(
    resilient_client,
    mock_client
):

    mock_client.generate_structured.return_value = (
        failure_response(
            error_type="invalid_json"
        )
    )

    result = resilient_client.generate_structured(
        prompt="Extract entities"
    )

    assert result["attempts"] == 1
    assert result["fallback_required"] is True


# -------------------------------------------
# Test 12: Schema validation failure
# -------------------------------------------

def test_schema_validation_no_retry(
    resilient_client,
    mock_client
):

    mock_client.generate_structured.return_value = (
        failure_response(
            error_type="schema_validation_error"
        )
    )

    result = resilient_client.generate_structured(
        prompt="Extract entities"
    )

    assert result["attempts"] == 1
    assert result["fallback_required"] is True


# -------------------------------------------
# Test 13: Retry history
# -------------------------------------------

def test_retry_history(
    resilient_client,
    mock_client
):

    mock_client.generate_text.side_effect = [
        failure_response(503),
        success_response()
    ]

    result = resilient_client.generate_text(
        prompt="Expand CBC"
    )

    history = result["retry_history"]

    assert len(history) == 2
    assert history[0]["error_code"] == 503
    assert history[0]["status"] == "failed"
    assert history[1]["status"] == "success"


# -------------------------------------------
# Test 14: Exponential backoff
# -------------------------------------------

def test_exponential_backoff(mock_client):

    client = ResilientLLMClient(
        client=mock_client,
        max_retries=3,
        base_delay=1
    )

    assert client.calculate_delay(1) == 1
    assert client.calculate_delay(2) == 2
    assert client.calculate_delay(3) == 4


# -------------------------------------------
# Test 15: Verify actual retry delay call
# -------------------------------------------

def test_retry_delay_called(mock_client):

    client = ResilientLLMClient(
        client=mock_client,
        max_retries=1,
        base_delay=1
    )

    mock_client.generate_text.side_effect = [
        failure_response(503),
        success_response()
    ]

    with patch(
        "src.llm_resilience.time.sleep"
    ) as mock_sleep:

        result = client.generate_text(
            prompt="Expand CBC"
        )

        mock_sleep.assert_called_once_with(1)

    assert result["status"] == "success"


# -------------------------------------------
# Test 16: Zero retries
# -------------------------------------------

def test_zero_retries(mock_client):

    client = ResilientLLMClient(
        client=mock_client,
        max_retries=0,
        base_delay=0
    )

    mock_client.generate_text.return_value = (
        failure_response(503)
    )

    result = client.generate_text(
        prompt="Expand CBC"
    )

    assert result["attempts"] == 1
    assert result["retry_count"] == 0
    assert result["fallback_required"] is True


# -------------------------------------------
# Tests 17-18: Invalid retry configuration
# -------------------------------------------

@pytest.mark.parametrize(
    "max_retries",
    [-1, 4]
)
def test_invalid_retry_configuration(
    mock_client,
    max_retries
):

    with pytest.raises(ValueError):

        ResilientLLMClient(
            client=mock_client,
            max_retries=max_retries
        )


# -------------------------------------------
# Test 19: Invalid delay
# -------------------------------------------

def test_invalid_delay(mock_client):

    with pytest.raises(ValueError):

        ResilientLLMClient(
            client=mock_client,
            base_delay=-1
        )


# -------------------------------------------
# Test 20: Structured generation retry
# -------------------------------------------

def test_structured_generation_retry(
    resilient_client,
    mock_client
):

    response = success_response()

    response["data"] = {
        "test_name": "CBC",
        "appointment_date": None,
        "appointment_time": None
    }

    mock_client.generate_structured.side_effect = [
        failure_response(503),
        response
    ]

    result = resilient_client.generate_structured(
        prompt="I have a CBC test"
    )

    assert result["status"] == "success"
    assert result["attempts"] == 2
    assert result["data"]["test_name"] == "CBC"
    assert result["data"]["appointment_date"] is None


# -------------------------------------------
# Test 21: Total latency measurement
# -------------------------------------------

def test_total_latency(
    resilient_client,
    mock_client
):

    mock_client.generate_text.return_value = (
        success_response()
    )

    result = resilient_client.generate_text(
        prompt="Expand CBC"
    )

    assert "total_latency_ms" in result
    assert result["total_latency_ms"] >= 0
