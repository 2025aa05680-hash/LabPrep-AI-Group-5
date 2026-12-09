
import pytest

from datetime import date, datetime, timezone

from src.date_validator import DateValidator


@pytest.fixture(scope="module")
def validator():

    return DateValidator()


@pytest.fixture(scope="module")
def reference():

    # Tuesday, 8 December 2026

    return date(2026, 12, 8)


# ==========================================
# 1. RELATIVE DATES
# ==========================================

@pytest.mark.parametrize(
    "expression, expected",
    [
        ("today", "2026-12-08"),

        ("tomorrow", "2026-12-09"),

        ("day after tomorrow", "2026-12-10"),

        ("Tomorrow.", "2026-12-09"),

        ("  TOMORROW  ", "2026-12-09"),

        ("in 3 days", "2026-12-11"),

        ("3 days from now", "2026-12-11")
    ]
)
def test_relative_dates(
    validator,
    reference,
    expression,
    expected
):

    result = validator.validate(
        expression,
        reference
    )

    assert result["status"] == "valid"

    assert result["normalized_date"] == expected


# ==========================================
# 2. WEEKDAY EXPRESSIONS
# ==========================================

@pytest.mark.parametrize(
    "expression, expected",
    [
        ("Tuesday", "2026-12-08"),

        ("Friday", "2026-12-11"),

        ("Monday", "2026-12-14"),

        ("next Monday", "2026-12-14"),

        ("next Tuesday", "2026-12-15"),

        ("next Friday", "2026-12-18"),

        ("this Friday", "2026-12-11"),

        ("Sunday", "2026-12-13")
    ]
)
def test_weekday_dates(
    validator,
    reference,
    expression,
    expected
):

    result = validator.validate(
        expression,
        reference
    )

    assert result["status"] == "valid"

    assert result["normalized_date"] == expected


# ==========================================
# 3. NUMERIC DATE FORMATS
# ==========================================

@pytest.mark.parametrize(
    "expression, expected",
    [
        ("15/12/2026", "2026-12-15"),

        ("15-12-2026", "2026-12-15"),

        ("15.12.2026", "2026-12-15"),

        ("2026-12-15", "2026-12-15"),

        ("1/2/2027", "2027-02-01"),

        ("29/02/2028", "2028-02-29")
    ]
)
def test_numeric_dates(
    validator,
    reference,
    expression,
    expected
):

    result = validator.validate(
        expression,
        reference
    )

    assert result["status"] == "valid"

    assert result["normalized_date"] == expected


# ==========================================
# 4. NAMED MONTH DATES
# ==========================================

@pytest.mark.parametrize(
    "expression, expected",
    [
        ("15 December", "2026-12-15"),

        ("15th December", "2026-12-15"),

        ("December 15", "2026-12-15"),

        ("December 15th", "2026-12-15"),

        ("15 December 2026", "2026-12-15"),

        ("December 15, 2026", "2026-12-15"),

        ("5 January", "2027-01-05"),

        ("1 December", "2027-12-01"),

        ("29 February", "2028-02-29")
    ]
)
def test_named_dates(
    validator,
    reference,
    expression,
    expected
):

    result = validator.validate(
        expression,
        reference
    )

    assert result["status"] == "valid"

    assert result["normalized_date"] == expected


# ==========================================
# 5. INVALID CALENDAR DATES
# ==========================================

@pytest.mark.parametrize(
    "expression",
    [
        "32 December",

        "31 February",

        "31 April",

        "30 February",

        "0 December",

        "29 February 2027",

        "32/12/2026",

        "15/13/2026",

        "2026-02-30",

        "2027-02-29"
    ]
)
def test_invalid_calendar_dates(
    validator,
    reference,
    expression
):

    result = validator.validate(
        expression,
        reference
    )

    assert result["status"] == "invalid"

    assert result["error_type"] == (
        "invalid_calendar_date"
    )

    assert result["normalized_date"] is None


# ==========================================
# 6. PAST DATE DETECTION
# ==========================================

@pytest.mark.parametrize(
    "expression",
    [
        "yesterday",

        "last Monday",

        "last Friday",

        "this Monday",

        "1 December 2026",

        "01/12/2026",

        "2025-12-15"
    ]
)
def test_past_dates(
    validator,
    reference,
    expression
):

    result = validator.validate(
        expression,
        reference
    )

    assert result["status"] == "invalid"

    assert result["error_type"] == "past_date"


# ==========================================
# 7. AMBIGUOUS DATE EXPRESSIONS
# ==========================================

@pytest.mark.parametrize(
    "expression",
    [
        "December",

        "next week",

        "next month",

        "sometime next week",

        "soon",

        "later",

        "2027",

        "15 December or 16 December",

        "asdfgh"
    ]
)
def test_ambiguous_dates(
    validator,
    reference,
    expression
):

    result = validator.validate(
        expression,
        reference
    )

    assert result["status"] == "ambiguous"

    assert result["normalized_date"] is None


def test_two_digit_year(
    validator,
    reference
):

    result = validator.validate(
        "15/12/26",
        reference
    )

    assert result["status"] == "ambiguous"

    assert result["error_type"] == (
        "ambiguous_year"
    )


# ==========================================
# 8. MISSING INPUT
# ==========================================

@pytest.mark.parametrize(
    "expression",
    [None, "", "   "]
)
def test_missing_date(
    validator,
    reference,
    expression
):

    result = validator.validate(
        expression,
        reference
    )

    assert result["status"] == "missing"

    assert result["error_type"] == "missing_date"


# ==========================================
# 9. INVALID INPUT TYPES
# ==========================================

@pytest.mark.parametrize(
    "expression",
    [123, [], {}, True]
)
def test_invalid_input_types(
    validator,
    reference,
    expression
):

    result = validator.validate(
        expression,
        reference
    )

    assert result["status"] == "invalid"

    assert result["error_type"] == "invalid_input"


# ==========================================
# 10. YEAR BOUNDARY
# ==========================================

def test_year_boundary(validator):

    result = validator.validate(
        "tomorrow",
        date(2026, 12, 31)
    )

    assert result["normalized_date"] == (
        "2027-01-01"
    )


def test_leap_year_boundary(validator):

    result = validator.validate(
        "tomorrow",
        date(2028, 2, 28)
    )

    assert result["normalized_date"] == (
        "2028-02-29"
    )


# ==========================================
# 11. TIMEZONE VALIDATION
# ==========================================

def test_timezone_conversion(validator):

    # 8 December, 9 PM UTC
    # corresponds to 9 December in India.

    reference = datetime(
        2026, 12, 8,
        21, 0,
        tzinfo=timezone.utc
    )

    result = validator.validate(
        "today",
        reference
    )

    assert result["normalized_date"] == (
        "2026-12-09"
    )


def test_naive_datetime(validator):

    reference = datetime(
        2026, 12, 8,
        10, 0
    )

    result = validator.validate(
        "tomorrow",
        reference
    )

    assert result["normalized_date"] == (
        "2026-12-09"
    )


# ==========================================
# 12. RESPONSE CONSISTENCY
# ==========================================

def test_original_expression_preserved(
    validator,
    reference
):

    result = validator.validate(
        "Tomorrow",
        reference
    )

    assert result["original_expression"] == (
        "Tomorrow"
    )


def test_deterministic_result(
    validator,
    reference
):

    first = validator.validate(
        "next Tuesday",
        reference
    )

    second = validator.validate(
        "next Tuesday",
        reference
    )

    assert first == second


def test_response_keys(
    validator,
    reference
):

    result = validator.validate(
        "tomorrow",
        reference
    )

    assert set(result.keys()) == {
        "status",
        "original_expression",
        "normalized_date",
        "error_type",
        "message"
    }
