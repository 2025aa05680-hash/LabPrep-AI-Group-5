
import pytest

from src.rule_based_nlu import RuleBasedNLU


@pytest.fixture(scope="module")
def nlu():

    return RuleBasedNLU()


def test_misspelled_vitamin_test(nlu):

    result = nlu.understand(
        "I need a vitmin D test."
    )

    assert result["status"] == "success"

    assert result["data"]["intent"] == (
        "provide_test"
    )

    assert result["data"]["test_mentions"] == [
        "vitmin D test"
    ]


def test_misspelled_lipid_profile(nlu):

    result = nlu.understand(
        "I need a lipd profle"
    )

    assert result["data"]["test_mentions"] == [
        "lipd profle"
    ]


def test_typo_with_appointment(nlu):

    result = nlu.understand(
        "I have a lipd profile tomorrow at 9 AM"
    )

    data = result["data"]

    assert data["intent"] == "provide_details"

    assert data["test_mentions"] == [
        "lipd profile"
    ]

    assert data["date_expression"] == "tomorrow"

    assert data["time_expression"] == "9 AM"


def test_exact_alias_unchanged(nlu):

    result = nlu.understand("I need CBC")

    assert result["data"]["test_mentions"] == [
        "CBC"
    ]


def test_generic_test_unchanged(nlu):

    result = nlu.understand(
        "I need a blood test"
    )

    assert result["data"]["test_mentions"] == [
        "blood test"
    ]


def test_negation_not_recovered(nlu):

    result = nlu.understand(
        "I do not want a lipd profle"
    )

    assert result["data"]["test_mentions"] == []


def test_unrelated_request(nlu):

    result = nlu.understand(
        "Tell me a joke"
    )

    assert result["data"]["intent"] == (
        "out_of_scope"
    )

    assert result["data"]["test_mentions"] == []


def test_unknown_input(nlu):

    result = nlu.understand(
        "asdfgh xyz"
    )

    assert result["data"]["intent"] == "unknown"


def test_unsupported_test(nlu):

    result = nlu.understand(
        "I need an MRI scan"
    )

    assert result["data"]["test_mentions"] == []


def test_conflict_detection_preserved(nlu):

    result = nlu.understand(
        "I need CBC, not Complete Blood Count"
    )

    assert result["status"] == "failed"

    assert result["error_type"] == (
        "conflicting_entities"
    )


def test_multiple_exact_tests_preserved(nlu):

    result = nlu.understand(
        "CBC and LFT"
    )

    assert result["data"]["test_mentions"] == [
        "CBC", "LFT"
    ]


def test_original_expression_preserved(nlu):

    result = nlu.understand(
        "I need a vitmin D test"
    )

    assert result["data"]["test_mentions"] != [
        "Vitamin D Test"
    ]

    assert result["data"]["test_mentions"] == [
        "vitmin D test"
    ]
