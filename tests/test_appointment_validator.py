
import pytest

from datetime import datetime, timezone

from zoneinfo import ZoneInfo

from src.appointment_validator import (
    AppointmentValidator
)


@pytest.fixture(scope="module")
def validator():

    return AppointmentValidator()


@pytest.fixture(scope="module")
def reference():

    # Fixed reference:
    # 8 December 2026, 3 PM IST.

    return datetime(
        2026, 12, 8,
        15, 0,
        tzinfo=ZoneInfo("Asia/Kolkata")
    )


# ==========================================
# 1. VALID APPOINTMENTS
# ==========================================

@pytest.mark.parametrize(
    "date_expression, time_expression, expected",
    [
        (
            "tomorrow", "9 AM",
            "2026-12-09T09:00:00+05:30"
        ),
        (
            "today", "5 PM",
            "2026-12-08T17:00:00+05:30"
        ),
        (
            "next Tuesday", "8 AM",
            "2026-12-15T08:00:00+05:30"
        ),
        (
            "15 December", "14:30",
            "2026-12-15T14:30:00+05:30"
        ),
        (
            "15/12/2026", "noon",
            "2026-12-15T12:00:00+05:30"
        ),
        (
            "tomorrow", "midnight",
            "2026-12-09T00:00:00+05:30"
        ),
        (
            "2027-01-01", "9:30 PM",
            "2027-01-01T21:30:00+05:30"
        ),
        (
            "today", "15:01",
            "2026-12-08T15:01:00+05:30"
        )
    ]
)
def test_valid_appointments(
    validator,
    reference,
    date_expression,
    time_expression,
    expected
):

    result = validator.validate(
        date_expression,
        time_expression,
        reference
    )

    assert result["status"] == "valid"

    assert result["appointment_datetime"] == (
        expected
    )


# ==========================================
# 2. PAST APPOINTMENTS
# ==========================================

@pytest.mark.parametrize(
    "time_expression",
    [
        "9 AM",
        "noon",
        "14:59",
        "midnight",
        "2 PM"
    ]
)
def test_same_day_past_appointments(
    validator,
    reference,
    time_expression
):

    result = validator.validate(
        "today",
        time_expression,
        reference
    )

    assert result["status"] == "invalid"

    assert result["error_type"] == (
        "past_appointment"
    )

    assert result["appointment_datetime"] is None

    assert result["invalid_fields"] == ["time"]


def test_past_date(validator, reference):

    result = validator.validate(
        "yesterday",
        "9 AM",
        reference
    )

    assert result["status"] == "invalid"

    assert result["invalid_fields"] == ["date"]

    assert (
        result["date_validation"]["error_type"]
        == "past_date"
    )


def test_exact_reference_time(
    validator,
    reference
):

    result = validator.validate(
        "today",
        "15:00",
        reference
    )

    assert result["status"] == "valid"


# ==========================================
# 3. INVALID APPOINTMENT FIELDS
# ==========================================

@pytest.mark.parametrize(
    "date_expression, time_expression, fields",
    [
        ("32 December", "9 AM", ["date"]),

        ("31 February", "9 AM", ["date"]),

        ("tomorrow", "29:00", ["time"]),

        ("tomorrow", "9:75 AM", ["time"]),

        (
            "32 December",
            "29:00",
            ["date", "time"]
        )
    ]
)
def test_invalid_fields(
    validator,
    reference,
    date_expression,
    time_expression,
    fields
):

    result = validator.validate(
        date_expression,
        time_expression,
        reference
    )

    assert result["status"] == "invalid"

    assert result["invalid_fields"] == fields

    assert result["appointment_datetime"] is None


# ==========================================
# 4. MISSING APPOINTMENT FIELDS
# ==========================================

@pytest.mark.parametrize(
    "date_expression, time_expression, fields",
    [
        (None, "9 AM", ["date"]),

        ("tomorrow", None, ["time"]),

        (None, None, ["date", "time"]),

        ("", "9 AM", ["date"]),

        ("tomorrow", "", ["time"])
    ]
)
def test_missing_fields(
    validator,
    reference,
    date_expression,
    time_expression,
    fields
):

    result = validator.validate(
        date_expression,
        time_expression,
        reference
    )

    assert result["status"] == "incomplete"

    assert result["missing_fields"] == fields


# ==========================================
# 5. AMBIGUOUS APPOINTMENT FIELDS
# ==========================================

@pytest.mark.parametrize(
    "date_expression, time_expression, fields",
    [
        ("next week", "9 AM", ["date"]),

        ("tomorrow", "morning", ["time"]),

        ("tomorrow", "9", ["time"]),

        (
            "next week",
            "morning",
            ["date", "time"]
        ),

        ("December", "9 AM", ["date"])
    ]
)
def test_ambiguous_fields(
    validator,
    reference,
    date_expression,
    time_expression,
    fields
):

    result = validator.validate(
        date_expression,
        time_expression,
        reference
    )

    assert result["status"] == "ambiguous"

    assert result["ambiguous_fields"] == fields


# ==========================================
# 6. PARTIAL INFORMATION PRESERVATION
# ==========================================

def test_valid_date_preserved(
    validator,
    reference
):

    result = validator.validate(
        "tomorrow",
        "29:00",
        reference
    )

    assert result["normalized_date"] == (
        "2026-12-09"
    )

    assert result["normalized_time"] is None


def test_valid_time_preserved(
    validator,
    reference
):

    result = validator.validate(
        "32 December",
        "9 AM",
        reference
    )

    assert result["normalized_date"] is None

    assert result["normalized_time"] == "09:00"


def test_date_preserved_when_time_missing(
    validator,
    reference
):

    result = validator.validate(
        "tomorrow",
        None,
        reference
    )

    assert result["normalized_date"] == (
        "2026-12-09"
    )


def test_time_preserved_when_date_missing(
    validator,
    reference
):

    result = validator.validate(
        None,
        "9 AM",
        reference
    )

    assert result["normalized_time"] == "09:00"


# ==========================================
# 7. MIXED VALIDATION PROBLEMS
# ==========================================

def test_invalid_and_missing(
    validator,
    reference
):

    result = validator.validate(
        "32 December",
        None,
        reference
    )

    assert result["status"] == "invalid"

    assert result["invalid_fields"] == ["date"]

    assert result["missing_fields"] == ["time"]


def test_invalid_and_ambiguous(
    validator,
    reference
):

    result = validator.validate(
        "32 December",
        "morning",
        reference
    )

    assert result["status"] == "invalid"

    assert result["invalid_fields"] == ["date"]

    assert result["ambiguous_fields"] == ["time"]


def test_ambiguous_and_missing(
    validator,
    reference
):

    result = validator.validate(
        "next week",
        None,
        reference
    )

    assert result["status"] == "ambiguous"

    assert result["ambiguous_fields"] == ["date"]

    assert result["missing_fields"] == ["time"]


# ==========================================
# 8. TIMEZONE VALIDATION
# ==========================================

def test_utc_reference_conversion(validator):

    reference = datetime(
        2026, 12, 8,
        21, 0,
        tzinfo=timezone.utc
    )

    result = validator.validate(
        "today",
        "9 AM",
        reference
    )

    assert result["status"] == "valid"

    assert result["normalized_date"] == (
        "2026-12-09"
    )


def test_naive_reference_datetime(validator):

    reference = datetime(
        2026, 12, 8,
        15, 0
    )

    result = validator.validate(
        "today",
        "5 PM",
        reference
    )

    assert result["status"] == "valid"


def test_timezone_offset(
    validator,
    reference
):

    result = validator.validate(
        "tomorrow",
        "9 AM",
        reference
    )

    assert result["appointment_datetime"].endswith(
        "+05:30"
    )

    assert result["timezone"] == "Asia/Kolkata"


# ==========================================
# 9. CALENDAR BOUNDARIES
# ==========================================

def test_year_boundary(validator):

    reference = datetime(
        2026, 12, 31,
        23, 0
    )

    result = validator.validate(
        "tomorrow",
        "9 AM",
        reference
    )

    assert result["normalized_date"] == (
        "2027-01-01"
    )


def test_leap_year_boundary(validator):

    reference = datetime(
        2028, 2, 28,
        15, 0
    )

    result = validator.validate(
        "tomorrow",
        "9 AM",
        reference
    )

    assert result["normalized_date"] == (
        "2028-02-29"
    )


# ==========================================
# 10. RESPONSE CONTRACT
# ==========================================

def test_response_keys(
    validator,
    reference
):

    result = validator.validate(
        "tomorrow",
        "9 AM",
        reference
    )

    assert set(result.keys()) == {
        "status",
        "normalized_date",
        "normalized_time",
        "appointment_datetime",
        "timezone",
        "date_validation",
        "time_validation",
        "missing_fields",
        "invalid_fields",
        "ambiguous_fields",
        "error_type",
        "message"
    }


def test_nested_validation_results(
    validator,
    reference
):

    result = validator.validate(
        "tomorrow",
        "9 AM",
        reference
    )

    assert result["date_validation"]["status"] == (
        "valid"
    )

    assert result["time_validation"]["status"] == (
        "valid"
    )


def test_deterministic_result(
    validator,
    reference
):

    first = validator.validate(
        "tomorrow",
        "9 AM",
        reference
    )

    second = validator.validate(
        "tomorrow",
        "9 AM",
        reference
    )

    assert first == second


def test_no_problem_fields_for_valid_result(
    validator,
    reference
):

    result = validator.validate(
        "tomorrow",
        "9 AM",
        reference
    )

    assert result["missing_fields"] == []

    assert result["invalid_fields"] == []

    assert result["ambiguous_fields"] == []


def test_invalid_reference_type(validator):

    with pytest.raises(ValueError):

        validator.validate(
            "tomorrow",
            "9 AM",
            "2026-12-08"
        )
