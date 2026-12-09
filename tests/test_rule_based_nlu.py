
import pytest

from src.rule_based_nlu import RuleBasedNLU
from src.nlu_schema import NLUExtraction


@pytest.fixture(scope="module")
def nlu():

    return RuleBasedNLU()


# 1. INTENT COVERAGE


@pytest.mark.parametrize(
    "message, expected",
    [
        (
            "CBC tomorrow at 9 AM",
            "provide_details"
        ),
        (
            "How should I prepare for CBC?",
            "request_preparation"
        ),
        ("CBC", "provide_test"),
        ("Tomorrow", "provide_date"),
        ("9 AM", "provide_time"),
        (
            "Not CBC, I need LFT",
            "correct_test"
        ),
        (
            "Actually, tomorrow",
            "correct_date"
        ),
        (
            "Change it to 11 AM",
            "correct_time"
        ),
        (
            "Change it to LFT on Friday",
            "correct_details"
        ),
        ("Yes", "confirm"),
        ("No", "deny"),
        ("Can I drink water?", "follow_up"),
        ("Hello", "greeting"),
        ("Start over", "restart"),
        ("Tell me a joke", "out_of_scope"),
        ("asdfgh xyz", "unknown")
    ]
)
def test_all_intents(nlu, message, expected):

    result = nlu.understand(message)

    assert result["status"] == "success"

    assert result["data"]["intent"] == expected


# 2. COMPLETE APPOINTMENT EXTRACTION


def test_complete_appointment(nlu):

    result = nlu.understand(
        "I have a lipid profile tomorrow at 9 AM"
    )

    data = result["data"]

    assert data["test_mentions"] == [
        "lipid profile"
    ]

    assert data["date_expression"] == "tomorrow"

    assert data["time_expression"] == "9 AM"

    assert data["confirmation"] is None


# 3. NEGATION AND CORRECTIONS


def test_test_correction(nlu):

    result = nlu.understand(
        "Not CBC, I need LFT"
    )

    data = result["data"]

    assert data["intent"] == "correct_test"

    assert data["test_mentions"] == ["LFT"]

    assert data["negated_tests"] == ["CBC"]


def test_time_correction_cleanup(nlu):

    result = nlu.understand(
        "Change my CBC appointment to 11 AM"
    )

    data = result["data"]

    assert data["intent"] == "correct_time"

    assert data["test_mentions"] == []

    assert data["time_expression"] == "11 AM"


def test_date_correction_cleanup(nlu):

    result = nlu.understand(
        "Change my CBC appointment to tomorrow"
    )

    data = result["data"]

    assert data["intent"] == "correct_date"

    assert data["test_mentions"] == []

    assert data["date_expression"] == "tomorrow"


def test_multiple_corrections(nlu):

    result = nlu.understand(
        "Not CBC, I need LFT tomorrow"
    )

    data = result["data"]

    assert data["intent"] == "correct_details"

    assert data["test_mentions"] == ["LFT"]

    assert data["negated_tests"] == ["CBC"]

    assert data["date_expression"] == "tomorrow"


# 4. CONFLICT DETECTION

def test_same_test_conflict(nlu):

    result = nlu.understand(
        "I need CBC, not CBC"
    )

    assert result["status"] == "failed"

    assert (
        result["error_type"]
        == "conflicting_entities"
    )


def test_alias_conflict(nlu):

    result = nlu.understand(
        "I need CBC, not Complete Blood Count"
    )

    assert result["status"] == "failed"

    assert (
        result["error_type"]
        == "conflicting_entities"
    )


def test_different_tests_no_conflict(nlu):

    result = nlu.understand(
        "I need CBC, not LFT"
    )

    assert result["status"] == "success"


# 5. ENTITY CLEANING


def test_greeting_cleanup(nlu):

    result = nlu.understand("Good morning")

    data = result["data"]

    assert data["intent"] == "greeting"

    assert data["time_expression"] is None


def test_out_of_scope_cleanup(nlu):

    result = nlu.understand(
        "Tell me the weather tomorrow"
    )

    data = result["data"]

    assert data["intent"] == "out_of_scope"

    assert data["date_expression"] is None


def test_restart_cleanup(nlu):

    result = nlu.understand(
        "Start over, forget CBC"
    )

    data = result["data"]

    assert data["intent"] == "restart"

    assert data["test_mentions"] == []

    assert data["negated_tests"] == []


def test_fasting_test_topic_cleanup(nlu):

    result = nlu.understand(
        "I have fasting blood glucose tomorrow"
    )

    data = result["data"]

    assert data["intent"] == "provide_details"

    assert data["preparation_topic"] is None


def test_preparation_topic_retained(nlu):

    result = nlu.understand(
        "Can I drink water?"
    )

    assert (
        result["data"]["preparation_topic"]
        == "water"
    )


# 6. CONFIRMATION VALUES


@pytest.mark.parametrize(
    "message, expected",
    [
        ("Yes", True),
        ("No", False),
        ("CBC", None),
        ("Tomorrow", None),
        ("Change it to 9 AM", None)
    ]
)
def test_confirmation_values(
    nlu,
    message,
    expected
):

    result = nlu.understand(message)

    assert (
        result["data"]["confirmation"]
        is expected
    )


# 7. INVALID INPUT
@pytest.mark.parametrize(
    "message",
    [None, 123, [], {}, "", "   "]
)
def test_invalid_input(nlu, message):

    result = nlu.understand(message)

    assert result["status"] == "failed"

    assert result["error_type"] == "invalid_input"

    assert result["data"] is None


def test_message_length_limit(nlu):

    result = nlu.understand("x" * 2001)

    assert result["status"] == "failed"

    assert (
        result["error_type"]
        == "message_too_long"
    )


# 8. SCHEMA COMPATIBILITY

def test_schema_validation(nlu):

    result = nlu.understand(
        "CBC tomorrow at 9 AM"
    )

    validated = NLUExtraction.model_validate(
        result["data"]
    )

    assert validated.test_mentions == ["CBC"]


def test_output_source(nlu):

    result = nlu.understand("CBC")

    assert result["source"] == "rule_based"


def test_latency_recorded(nlu):

    result = nlu.understand("CBC")

    assert result["latency_ms"] >= 0


def test_invalid_appointment_preserved(nlu):

    result = nlu.understand(
        "My appointment is on 32 December at 29:00"
    )

    data = result["data"]

    assert data["date_expression"] == "32 December"

    assert data["time_expression"] == "29:00"


def test_multiple_tests_preserved(nlu):

    result = nlu.understand("CBC and LFT")

    assert result["data"]["test_mentions"] == [
        "CBC", "LFT"
    ]


def test_missing_entities_not_invented(nlu):

    result = nlu.understand("CBC")

    data = result["data"]

    assert data["date_expression"] is None

    assert data["time_expression"] is None


def test_deterministic_output(nlu):

    message = "CBC tomorrow at 9 AM"

    first = nlu.understand(message)

    second = nlu.understand(message)

    assert first["data"] == second["data"]
