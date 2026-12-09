
import pytest

from datetime import datetime

from zoneinfo import ZoneInfo

from unittest.mock import Mock

from src.understanding_pipeline import (
    UnderstandingPipeline
)


@pytest.fixture(scope="module")
def pipeline():

    # Offline execution ensures that
    # integration tests are deterministic.

    return UnderstandingPipeline(
        use_llm=False
    )


@pytest.fixture(scope="module")
def reference():

    return datetime(
        2026, 12, 8,
        15, 0,
        tzinfo=ZoneInfo("Asia/Kolkata")
    )


# ==========================================
# 1. COMPLETE APPOINTMENT UNDERSTANDING
# ==========================================

@pytest.mark.parametrize(
    "message, expected_id",
    [
        ("CBC tomorrow at 9 AM", "LAB001"),

        ("Lipid profile tomorrow at 9 AM", "LAB004"),

        ("TSH tomorrow at 9 AM", "LAB005"),

        ("LFT tomorrow at 9 AM", "LAB006"),

        ("Vitamin D tomorrow at 9 AM", "LAB008"),

        ("FBS tomorrow at 9 AM", "LAB002")
    ]
)
def test_complete_appointment(
    pipeline,
    reference,
    message,
    expected_id
):

    result = pipeline.understand(
        message,
        reference
    )

    assert result["status"] == "success"

    resolution = result["test_resolution"]

    assert resolution["status"] == "resolved"

    assert resolution["selected_test"][
        "test_id"
    ] == expected_id

    appointment = result[
        "appointment_validation"
    ]

    assert appointment["status"] == "valid"

    assert appointment["normalized_date"] == (
        "2026-12-09"
    )

    assert appointment["normalized_time"] == (
        "09:00"
    )


# ==========================================
# 2. FUZZY TEST RETRIEVAL
# ==========================================

@pytest.mark.parametrize(
    "message, expected_id",
    [
        ("I need a vitmin D test", "LAB008"),

        ("I need a lipd profle", "LAB004")
    ]
)
def test_fuzzy_test_retrieval(
    pipeline,
    reference,
    message,
    expected_id
):

    result = pipeline.understand(
        message,
        reference
    )

    resolution = result["test_resolution"]

    assert resolution["status"] == "resolved"

    assert resolution["selected_test"][
        "test_id"
    ] == expected_id

    assert resolution["requires_confirmation"]

    assert result["requires_clarification"]

    assert "test_confirmation_required" in (
        result["clarification_reasons"]
    )


# ==========================================
# 3. AMBIGUOUS TEST RETRIEVAL
# ==========================================

@pytest.mark.parametrize(
    "message",
    [
        "I need a blood test",

        "I need a vitamin test",

        "I need a glucose test",

        "CBC and LFT"
    ]
)
def test_ambiguous_tests(
    pipeline,
    reference,
    message
):

    result = pipeline.understand(
        message,
        reference
    )

    resolution = result["test_resolution"]

    assert resolution["status"] == "ambiguous"

    assert resolution["selected_test"] is None

    assert len(resolution["candidates"]) >= 2

    assert "ambiguous_test" in (
        result["clarification_reasons"]
    )


def test_duplicate_alias_resolution(pipeline):

    result = pipeline.resolve_tests(
        ["CBC", "Complete Blood Count"]
    )

    assert result["status"] == "resolved"

    assert result["selected_test"][
        "test_id"
    ] == "LAB001"


# ==========================================
# 4. UNSUPPORTED TEST
# ==========================================

def test_unsupported_test(pipeline):

    result = pipeline.resolve_tests(
        ["MRI scan"]
    )

    assert result["status"] == "not_found"

    assert result["selected_test"] is None


# ==========================================
# 5. APPOINTMENT VALIDATION
# ==========================================

@pytest.mark.parametrize(
    "message, expected_reason",
    [
        (
            "CBC tomorrow at 29:00",
            "invalid_time"
        ),

        (
            "CBC on 32 December at 9 AM",
            "invalid_date"
        ),

        (
            "CBC today at 9 AM",
            "invalid_time"
        ),

        (
            "CBC tomorrow morning",
            "ambiguous_time"
        ),

        (
            "CBC tomorrow at 9",
            "ambiguous_time"
        )
    ]
)
def test_invalid_or_ambiguous_appointments(
    pipeline,
    reference,
    message,
    expected_reason
):

    result = pipeline.understand(
        message,
        reference
    )

    assert result["status"] == "success"

    assert result["requires_clarification"]

    assert expected_reason in (
        result["clarification_reasons"]
    )


# ==========================================
# 6. PARTIAL INFORMATION
# ==========================================

def test_test_only(pipeline, reference):

    result = pipeline.understand(
        "CBC",
        reference
    )

    assert result["test_resolution"][
        "status"
    ] == "resolved"

    assert result[
        "appointment_validation"
    ] is None


def test_date_only(pipeline, reference):

    result = pipeline.understand(
        "Tomorrow",
        reference
    )

    assert result["test_resolution"][
        "status"
    ] == "missing"

    appointment = result[
        "appointment_validation"
    ]

    assert appointment["status"] == "incomplete"

    assert appointment["normalized_date"] == (
        "2026-12-09"
    )

    assert appointment["missing_fields"] == [
        "time"
    ]


def test_time_only(pipeline, reference):

    result = pipeline.understand(
        "9 AM",
        reference
    )

    appointment = result[
        "appointment_validation"
    ]

    assert appointment["status"] == "incomplete"

    assert appointment["normalized_time"] == (
        "09:00"
    )

    assert appointment["missing_fields"] == [
        "date"
    ]


def test_valid_date_preserved(
    pipeline,
    reference
):

    result = pipeline.understand(
        "CBC tomorrow at 29:00",
        reference
    )

    appointment = result[
        "appointment_validation"
    ]

    assert appointment["normalized_date"] == (
        "2026-12-09"
    )


# ==========================================
# 7. CORRECTIONS AND NEGATION
# ==========================================

def test_test_correction(
    pipeline,
    reference
):

    result = pipeline.understand(
        "Not CBC, I meant lipid profile",
        reference
    )

    assert result["nlu"]["data"]["intent"] == (
        "correct_test"
    )

    assert result["test_resolution"][
        "selected_test"
    ]["test_id"] == "LAB004"


def test_time_correction(
    pipeline,
    reference
):

    result = pipeline.understand(
        "Change my CBC appointment to 11 AM",
        reference
    )

    assert result["nlu"]["data"]["intent"] == (
        "correct_time"
    )

    assert result["test_resolution"][
        "status"
    ] == "missing"

    assert result["appointment_validation"][
        "normalized_time"
    ] == "11:00"


def test_date_correction(
    pipeline,
    reference
):

    result = pipeline.understand(
        "Actually make it next Monday",
        reference
    )

    assert result["nlu"]["data"]["intent"] == (
        "correct_date"
    )

    assert result["appointment_validation"][
        "normalized_date"
    ] == "2026-12-14"


def test_conflicting_tests(
    pipeline,
    reference
):

    result = pipeline.understand(
        "I need CBC, not Complete Blood Count",
        reference
    )

    assert result["status"] == "failed"

    assert result["error_type"] == (
        "conflicting_entities"
    )

    assert result["test_resolution"] is None


# ==========================================
# 8. CONVERSATIONAL INTENTS
# ==========================================

@pytest.mark.parametrize(
    "message, expected_intent",
    [
        ("Hello", "greeting"),

        ("Yes", "confirm"),

        ("No", "deny"),

        ("Start over", "restart"),

        ("Tell me a joke", "out_of_scope")
    ]
)
def test_conversational_intents(
    pipeline,
    reference,
    message,
    expected_intent
):

    result = pipeline.understand(
        message,
        reference
    )

    assert result["nlu"]["data"]["intent"] == (
        expected_intent
    )

    assert result["test_resolution"] is None

    assert result[
        "appointment_validation"
    ] is None


def test_follow_up(pipeline, reference):

    result = pipeline.understand(
        "Can I drink water before the test?",
        reference
    )

    assert result["nlu"]["data"]["intent"] == (
        "follow_up"
    )

    assert result["nlu"]["data"][
        "preparation_topic"
    ] == "water"

    assert result[
        "appointment_validation"
    ] is None


def test_unknown_intent(pipeline, reference):

    result = pipeline.understand(
        "asdfgh xyz",
        reference
    )

    assert result["requires_clarification"]

    assert "unknown_intent" in (
        result["clarification_reasons"]
    )


# ==========================================
# 9. INVALID INPUT
# ==========================================

@pytest.mark.parametrize(
    "message",
    [None, "", "   ", 123]
)
def test_invalid_input(
    pipeline,
    reference,
    message
):

    result = pipeline.understand(
        message,
        reference
    )

    assert result["status"] == "failed"

    assert result["error_type"] == "invalid_input"


# ==========================================
# 10. SOURCE GROUNDING
# ==========================================

def test_citation_preserved(
    pipeline,
    reference
):

    result = pipeline.understand(
        "CBC",
        reference
    )

    selected = result["test_resolution"][
        "selected_test"
    ]

    assert selected["citation"] == (
        pipeline.retriever.get_source_citation(
            "LAB001"
        )
    )


def test_document_preserved(
    pipeline,
    reference
):

    result = pipeline.understand(
        "CBC",
        reference
    )

    selected = result["test_resolution"][
        "selected_test"
    ]

    assert selected["document"] == (
        pipeline.retriever.get_test_by_id(
            "LAB001"
        )
    )


# ==========================================
# 11. ARCHITECTURAL CONSISTENCY
# ==========================================

def test_stateless_execution(
    pipeline,
    reference
):

    pipeline.understand(
        "CBC tomorrow at 9 AM",
        reference
    )

    result = pipeline.understand(
        "11 AM",
        reference
    )

    assert result["test_resolution"][
        "status"
    ] == "missing"

    assert result["appointment_validation"][
        "normalized_date"
    ] is None


def test_nlu_failure_skips_retrieval():

    mock_nlu = Mock()

    mock_nlu.understand.return_value = {
        "status": "failed",
        "error_type": "invalid_input",
        "message": "Invalid input."
    }

    pipeline = UnderstandingPipeline(
        nlu=mock_nlu,
        use_llm=False
    )

    pipeline.retriever.retrieve_instructions = (
        Mock()
    )

    result = pipeline.understand("")

    assert result["status"] == "failed"

    pipeline.retriever.retrieve_instructions\
        .assert_not_called()


def test_response_contract(
    pipeline,
    reference
):

    result = pipeline.understand(
        "CBC",
        reference
    )

    assert set(result.keys()) == {
        "status",
        "nlu",
        "test_resolution",
        "appointment_validation",
        "requires_clarification",
        "clarification_reasons",
        "latency_ms",
        "error_type",
        "message"
    }


def test_latency_recorded(
    pipeline,
    reference
):

    result = pipeline.understand(
        "CBC",
        reference
    )

    assert result["latency_ms"] >= 0
