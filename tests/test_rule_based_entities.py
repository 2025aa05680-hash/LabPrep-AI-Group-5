
import pytest

from src.rule_based_entities import (
    RuleBasedEntityExtractor
)

from src.nlu_schema import PreparationTopic


@pytest.fixture(scope="module")
def extractor():

    return RuleBasedEntityExtractor()


# ==========================================
# TEST EXTRACTION
# ==========================================

def test_cbc_extraction(extractor):

    result = extractor.extract("I need CBC")

    assert result["test_mentions"] == ["CBC"]


def test_canonical_name(extractor):

    result = extractor.extract(
        "I need Complete Blood Count"
    )

    assert result["test_mentions"] == [
        "Complete Blood Count"
    ]


def test_multiple_tests(extractor):

    result = extractor.extract("CBC and LFT")

    assert result["test_mentions"] == [
        "CBC", "LFT"
    ]


def test_longest_alias(extractor):

    result = extractor.extract(
        "Vitamin B12 test"
    )

    assert result["test_mentions"] == [
        "Vitamin B12 test"
    ]


def test_duplicate_tests(extractor):

    result = extractor.extract(
        "CBC CBC cbc"
    )

    assert result["test_mentions"] == ["CBC"]


def test_case_insensitive(extractor):

    result = extractor.extract("cbc")

    assert result["test_mentions"] == ["cbc"]


def test_word_boundary(extractor):

    result = extractor.extract("abcCBCxyz")

    assert result["test_mentions"] == []


def test_generic_test(extractor):

    result = extractor.extract(
        "I need a blood test"
    )

    assert result["test_mentions"] == [
        "blood test"
    ]


# ==========================================
# NEGATION EXTRACTION
# ==========================================

def test_negated_test(extractor):

    result = extractor.extract("Not CBC")

    assert result["test_mentions"] == []

    assert result["negated_tests"] == ["CBC"]


def test_test_correction(extractor):

    result = extractor.extract(
        "Not CBC, I need LFT"
    )

    assert result["test_mentions"] == ["LFT"]

    assert result["negated_tests"] == ["CBC"]


def test_do_not_want(extractor):

    result = extractor.extract(
        "I do not want CBC"
    )

    assert result["test_mentions"] == []

    assert result["negated_tests"] == ["CBC"]


def test_forget_test(extractor):

    result = extractor.extract(
        "Forget CBC, actually I need LFT"
    )

    assert result["test_mentions"] == ["LFT"]

    assert result["negated_tests"] == ["CBC"]


def test_instead_of(extractor):

    result = extractor.extract(
        "LFT instead of CBC"
    )

    assert result["test_mentions"] == ["LFT"]

    assert result["negated_tests"] == ["CBC"]


# ==========================================
# DATE EXTRACTION
# ==========================================

@pytest.mark.parametrize(
    "message, expected",
    [

        ("CBC tomorrow", "tomorrow"),

        ("CBC today", "today"),

        ("CBC next Monday", "next Monday"),

        ("CBC on Friday", "Friday"),

        ("CBC on 15 December", "15 December"),

        ("CBC on 15/12/2026", "15/12/2026"),

        ("CBC on 2026-12-15", "2026-12-15"),

        ("CBC on December 15", "December 15"),

        ("CBC on 32 December", "32 December"),

        ("CBC day after tomorrow",
         "day after tomorrow"),

        ("CBC", None)
    ]
)
def test_date_extraction(
    extractor,
    message,
    expected
):

    assert (
        extractor.extract_date(message)
        == expected
    )


# ==========================================
# TIME EXTRACTION
# ==========================================

@pytest.mark.parametrize(
    "message, expected",
    [

        ("CBC at 9 AM", "9 AM"),

        ("CBC at 9:30 PM", "9:30 PM"),

        ("CBC at 14:30", "14:30"),

        ("CBC at noon", "noon"),

        ("CBC at midnight", "midnight"),

        ("CBC at 29:00", "29:00"),

        ("CBC at 9", "9"),

        ("CBC tomorrow morning", "morning"),

        ("CBC", None)
    ]
)
def test_time_extraction(
    extractor,
    message,
    expected
):

    assert (
        extractor.extract_time(message)
        == expected
    )


# ==========================================
# PREPARATION TOPICS
# ==========================================

@pytest.mark.parametrize(
    "message, expected",
    [

        ("Do I need fasting?",
         PreparationTopic.FASTING),

        ("Can I drink water?",
         PreparationTopic.WATER),

        ("Can I take medication?",
         PreparationTopic.MEDICATION),

        ("Can I eat breakfast?",
         PreparationTopic.FOOD),

        ("Can I exercise?",
         PreparationTopic.EXERCISE),

        ("Can I drink alcohol?",
         PreparationTopic.ALCOHOL),

        ("Can I smoke?",
         PreparationTopic.SMOKING),

        ("What sample type is required?",
         PreparationTopic.SAMPLE_TYPE),

        ("What precautions should I take?",
         PreparationTopic.PRECAUTIONS),

        ("How should I prepare?",
         PreparationTopic.GENERAL),

        ("CBC tomorrow", None)
    ]
)
def test_preparation_topics(
    extractor,
    message,
    expected
):

    assert (
        extractor.extract_preparation_topic(
            message
        )
        == expected
    )


# ==========================================
# COMPLETE EXTRACTION
# ==========================================

def test_complete_extraction(extractor):

    result = extractor.extract(
        "I have a lipid profile tomorrow at 9 AM"
    )

    assert result["test_mentions"] == [
        "lipid profile"
    ]

    assert result["date_expression"] == (
        "tomorrow"
    )

    assert result["time_expression"] == "9 AM"

    assert result["negated_tests"] == []


def test_unrelated_message(extractor):

    result = extractor.extract(
        "Tell me a joke"
    )

    assert result["test_mentions"] == []

    assert result["date_expression"] is None

    assert result["time_expression"] is None


def test_empty_message(extractor):

    result = extractor.extract("")

    assert result["test_mentions"] == []

    assert result["negated_tests"] == []


@pytest.mark.parametrize(
    "message",
    [None, 123, [], {}]
)
def test_invalid_input(extractor, message):

    with pytest.raises(ValueError):

        extractor.extract(message)
@pytest.mark.parametrize(
    "message, expected",
    [
        ("CBC tomorrow at 8 AM.", "8 AM"),

        ("Change it to 11 AM.", "11 AM"),

        ("CBC at 9:30 PM.", "9:30 PM"),

        ("CBC at 14:30.", "14:30"),

        ("CBC at noon.", "noon")
    ]
)
def test_time_trailing_punctuation(
    extractor,
    message,
    expected
):

    assert (
        extractor.extract_time(message)
        == expected
    )