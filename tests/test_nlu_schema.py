
import pytest

from pydantic import ValidationError

from src.nlu_schema import (
    Intent,
    PreparationTopic,
    NLUExtraction
)


# Test 1: Complete appointment information

def test_complete_extraction():

    result = NLUExtraction(
        intent="provide_details",
        test_mentions=["lipid profile"],
        date_expression="tomorrow",
        time_expression="9 AM"
    )

    assert result.intent == Intent.PROVIDE_DETAILS
    assert result.test_mentions == ["lipid profile"]
    assert result.date_expression == "tomorrow"
    assert result.time_expression == "9 AM"


# Test 2: Missing optional entities

def test_missing_entities():

    result = NLUExtraction(
        intent="provide_test",
        test_mentions=["CBC"]
    )

    assert result.date_expression is None
    assert result.time_expression is None
    assert result.confirmation is None
    assert result.preparation_topic is None


# Test 3: Multiple test mentions

def test_multiple_test_mentions():

    result = NLUExtraction(
        intent="provide_test",
        test_mentions=["CBC", "LFT"]
    )

    assert len(result.test_mentions) == 2


# Test 4: Negation and correction

def test_negation_and_correction():

    result = NLUExtraction(
        intent="correct_test",
        test_mentions=["lipid profile"],
        negated_tests=["CBC"]
    )

    assert result.intent == Intent.CORRECT_TEST
    assert result.test_mentions == ["lipid profile"]
    assert result.negated_tests == ["CBC"]


# Test 5: Negated test only

def test_negated_test_only():

    result = NLUExtraction(
        intent="deny",
        negated_tests=["CBC"],
        confirmation=False
    )

    assert result.test_mentions == []
    assert result.negated_tests == ["CBC"]
    assert result.confirmation is False


# Test 6: Positive confirmation

def test_positive_confirmation():

    result = NLUExtraction(
        intent="confirm",
        confirmation=True
    )

    assert result.confirmation is True


# Test 7: Negative confirmation

def test_negative_confirmation():

    result = NLUExtraction(
        intent="deny",
        confirmation=False
    )

    assert result.confirmation is False


# Test 8: Follow-up question

def test_follow_up_question():

    result = NLUExtraction(
        intent="follow_up",
        preparation_topic="water"
    )

    assert result.intent == Intent.FOLLOW_UP

    assert (
        result.preparation_topic
        == PreparationTopic.WATER
    )


# Test 9: Unsupported intent

def test_invalid_intent():

    with pytest.raises(ValidationError):

        NLUExtraction(
            intent="book_flight"
        )


# Test 10: Unsupported preparation topic

def test_invalid_preparation_topic():

    with pytest.raises(ValidationError):

        NLUExtraction(
            intent="follow_up",
            preparation_topic="weather"
        )


# Test 11: Missing mandatory intent

def test_missing_intent():

    with pytest.raises(ValidationError):

        NLUExtraction(
            test_mentions=["CBC"]
        )


# Test 12: Unexpected fields

def test_unexpected_field():

    with pytest.raises(ValidationError):

        NLUExtraction(
            intent="provide_test",
            test_mentions=["CBC"],
            patient_diagnosis="Diabetes"
        )


# Test 13: Incorrect entity data type

def test_invalid_test_mentions_type():

    with pytest.raises(ValidationError):

        NLUExtraction(
            intent="provide_test",
            test_mentions="CBC"
        )


# Test 14: Invalid date data type

def test_invalid_date_type():

    with pytest.raises(ValidationError):

        NLUExtraction(
            intent="provide_date",
            date_expression=["Monday"]
        )


# Test 15: JSON serialization

def test_json_serialization():

    result = NLUExtraction(
        intent="provide_test",
        test_mentions=["CBC"]
    )

    data = result.model_dump(mode="json")

    assert data["intent"] == "provide_test"
    assert data["test_mentions"] == ["CBC"]
    assert data["date_expression"] is None


# Test 16: JSON deserialization

def test_json_deserialization():

    raw_json = """
    {
        "intent": "provide_time",
        "time_expression": "10 AM"
    }
    """

    result = NLUExtraction.model_validate_json(
        raw_json
    )

    assert result.intent == Intent.PROVIDE_TIME
    assert result.time_expression == "10 AM"


# Test 17: Independent default lists

def test_independent_default_lists():

    result_1 = NLUExtraction(
        intent="unknown"
    )

    result_2 = NLUExtraction(
        intent="unknown"
    )

    result_1.test_mentions.append("CBC")

    assert result_2.test_mentions == []


# Test 18: All supported intents

def test_all_supported_intents():

    assert len(Intent) == 16

    for intent in Intent:

        result = NLUExtraction(
            intent=intent.value
        )

        assert result.intent == intent


# Test 19: All supported preparation topics

def test_all_preparation_topics():

    assert len(PreparationTopic) == 11

    for topic in PreparationTopic:

        result = NLUExtraction(
            intent="follow_up",
            preparation_topic=topic.value
        )

        assert result.preparation_topic == topic


# Test 20: Schema generation

def test_json_schema_generation():

    schema = NLUExtraction.model_json_schema()

    assert "properties" in schema
    assert "intent" in schema["properties"]
    assert "test_mentions" in schema["properties"]
    assert "intent" in schema["required"]
