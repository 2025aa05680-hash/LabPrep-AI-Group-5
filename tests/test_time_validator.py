
import pytest

from src.time_validator import TimeValidator


@pytest.fixture(scope="module")
def validator():

    return TimeValidator()


# ==========================================
# 1. VALID 12-HOUR CLOCK EXPRESSIONS
# ==========================================

@pytest.mark.parametrize(
    "expression, expected",
    [
        ("9 AM", "09:00"),
        ("8 AM", "08:00"),
        ("11 AM", "11:00"),
        ("2 PM", "14:00"),
        ("9 PM", "21:00"),
        ("9:30 AM", "09:30"),
        ("9:30 PM", "21:30"),
        ("12 AM", "00:00"),
        ("12 PM", "12:00"),
        ("12:30 AM", "00:30"),
        ("12:30 PM", "12:30"),
        ("1:05 PM", "13:05"),
        ("11:59 PM", "23:59"),
        ("12:01 AM", "00:01")
    ]
)
def test_12_hour_clock(
    validator,
    expression,
    expected
):

    result = validator.validate(expression)

    assert result["status"] == "valid"

    assert result["normalized_time"] == expected


# ==========================================
# 2. VALID 24-HOUR CLOCK EXPRESSIONS
# ==========================================

@pytest.mark.parametrize(
    "expression, expected",
    [
        ("00:00", "00:00"),
        ("09:00", "09:00"),
        ("9:30", "09:30"),
        ("12:00", "12:00"),
        ("14:30", "14:30"),
        ("18:45", "18:45"),
        ("23:59", "23:59"),
        ("00:01", "00:01")
    ]
)
def test_24_hour_clock(
    validator,
    expression,
    expected
):

    result = validator.validate(expression)

    assert result["status"] == "valid"

    assert result["normalized_time"] == expected


# ==========================================
# 3. INPUT NORMALIZATION
# ==========================================

@pytest.mark.parametrize(
    "expression, expected",
    [
        ("9 am", "09:00"),
        ("9AM", "09:00"),
        ("9 a.m.", "09:00"),
        ("9 A.M.", "09:00"),
        ("9 p.m.", "21:00"),
        ("  9 AM  ", "09:00"),
        ("9 AM.", "09:00"),
        ("9 AM!", "09:00"),
        ("at 9 AM", "09:00"),
        ("9   PM", "21:00")
    ]
)
def test_time_normalization(
    validator,
    expression,
    expected
):

    result = validator.validate(expression)

    assert result["status"] == "valid"

    assert result["normalized_time"] == expected


# ==========================================
# 4. SPECIAL TIME EXPRESSIONS
# ==========================================

@pytest.mark.parametrize(
    "expression, expected",
    [
        ("noon", "12:00"),
        ("midnight", "00:00"),
        ("Noon.", "12:00"),
        ("MIDNIGHT", "00:00")
    ]
)
def test_special_times(
    validator,
    expression,
    expected
):

    result = validator.validate(expression)

    assert result["status"] == "valid"

    assert result["normalized_time"] == expected


# ==========================================
# 5. INVALID CLOCK TIMES
# ==========================================

@pytest.mark.parametrize(
    "expression",
    [
        "29:00",
        "24:00",
        "25:30",
        "23:60",
        "09:99",
        "9:75 AM",
        "13 PM",
        "15 AM",
        "0 AM",
        "00 PM",
        "12:60 PM",
        "99:99",
        "99"
    ]
)
def test_invalid_times(
    validator,
    expression
):

    result = validator.validate(expression)

    assert result["status"] == "invalid"

    assert result["error_type"] == (
        "invalid_clock_time"
    )

    assert result["normalized_time"] is None


# ==========================================
# 6. AMBIGUOUS HOURS
# ==========================================

@pytest.mark.parametrize(
    "expression",
    [
        "9",
        "8",
        "12",
        "11",
        "14",
        "09"
    ]
)
def test_ambiguous_hours(
    validator,
    expression
):

    result = validator.validate(expression)

    assert result["status"] == "ambiguous"

    assert result["error_type"] == (
        "ambiguous_hour"
    )

    assert result["normalized_time"] is None


# ==========================================
# 7. VAGUE TIME EXPRESSIONS
# ==========================================

@pytest.mark.parametrize(
    "expression",
    [
        "morning",
        "afternoon",
        "evening",
        "night",
        "early morning",
        "late evening",
        "after lunch",
        "sometime tomorrow",
        "9 AM or 10 AM",
        "asdfgh"
    ]
)
def test_unresolved_times(
    validator,
    expression
):

    result = validator.validate(expression)

    assert result["status"] == "ambiguous"

    assert result["error_type"] == (
        "unresolved_time"
    )

    assert result["normalized_time"] is None


# ==========================================
# 8. MISSING INPUT
# ==========================================

@pytest.mark.parametrize(
    "expression",
    [None, "", "   "]
)
def test_missing_time(
    validator,
    expression
):

    result = validator.validate(expression)

    assert result["status"] == "missing"

    assert result["error_type"] == "missing_time"


# ==========================================
# 9. INVALID INPUT TYPES
# ==========================================

@pytest.mark.parametrize(
    "expression",
    [9, 9.5, [], {}, True]
)
def test_invalid_input_types(
    validator,
    expression
):

    result = validator.validate(expression)

    assert result["status"] == "invalid"

    assert result["error_type"] == "invalid_input"


# ==========================================
# 10. RESPONSE CONSISTENCY
# ==========================================

def test_original_expression_preserved(validator):

    result = validator.validate("9 A.M.")

    assert result["original_expression"] == (
        "9 A.M."
    )


def test_deterministic_output(validator):

    first = validator.validate("9:30 PM")

    second = validator.validate("9:30 PM")

    assert first == second


def test_response_keys(validator):

    result = validator.validate("9 AM")

    assert set(result.keys()) == {
        "status",
        "original_expression",
        "normalized_time",
        "error_type",
        "message"
    }


def test_date_time_contract_consistency(validator):

    from src.date_validator import DateValidator

    from datetime import date

    date_result = DateValidator().validate(
        "tomorrow",
        date(2026, 12, 8)
    )

    time_result = validator.validate("9 AM")

    assert date_result["status"] == (
        time_result["status"]
    )

    date_keys = set(date_result.keys())

    time_keys = set(time_result.keys())

    date_keys.remove("normalized_date")

    time_keys.remove("normalized_time")

    assert date_keys == time_keys
