
import re

from datetime import (
    datetime,
    date,
    timedelta
)

from zoneinfo import ZoneInfo

import dateparser


class DateValidator:
    """
    Deterministic appointment date validation.

    Supports:
    - Relative dates
    - Weekday expressions
    - Numeric dates
    - Named month dates
    - Invalid and past date detection
    """

    WEEKDAYS = {
        "monday": 0,
        "tuesday": 1,
        "wednesday": 2,
        "thursday": 3,
        "friday": 4,
        "saturday": 5,
        "sunday": 6
    }

    MONTHS = {
        "january": 1,
        "february": 2,
        "march": 3,
        "april": 4,
        "may": 5,
        "june": 6,
        "july": 7,
        "august": 8,
        "september": 9,
        "october": 10,
        "november": 11,
        "december": 12
    }

    def __init__(
        self,
        timezone="Asia/Kolkata"
    ):

        self.timezone = ZoneInfo(timezone)

    # ======================================
    # 1. STANDARD RESULT FORMAT
    # ======================================

    @staticmethod
    def build_result(
        status,
        original_expression,
        normalized_date=None,
        error_type=None,
        message=None
    ):

        return {
            "status": status,

            "original_expression": (
                original_expression
            ),

            "normalized_date": (
                normalized_date
            ),

            "error_type": error_type,

            "message": message
        }

    # ======================================
    # 2. REFERENCE DATE
    # ======================================

    def get_reference_date(
        self,
        reference_datetime=None
    ):

        if reference_datetime is None:

            return datetime.now(
                self.timezone
            ).date()

        if isinstance(
            reference_datetime,
            datetime
        ):

            if reference_datetime.tzinfo is None:

                reference_datetime = (
                    reference_datetime.replace(
                        tzinfo=self.timezone
                    )
                )

            return reference_datetime.astimezone(
                self.timezone
            ).date()

        if isinstance(
            reference_datetime,
            date
        ):

            return reference_datetime

        raise ValueError(
            "Invalid reference date."
        )

    # ======================================
    # 3. RELATIVE DATE RESOLUTION
    # ======================================

    @staticmethod
    def parse_relative_date(
        expression,
        reference_date
    ):

        relative_offsets = {
            "today": 0,
            "tomorrow": 1,
            "day after tomorrow": 2,
            "yesterday": -1
        }

        if expression in relative_offsets:

            return reference_date + timedelta(
                days=relative_offsets[
                    expression
                ]
            )

        return None

    # ======================================
    # 4. WEEKDAY RESOLUTION
    # ======================================

    def parse_weekday(
        self,
        expression,
        reference_date
    ):

        pattern = (
            r"(?:(next|this|last)\s+)?"
            r"(monday|tuesday|wednesday|"
            r"thursday|friday|saturday|sunday)"
        )

        match = re.fullmatch(
            pattern,
            expression
        )

        if not match:

            return None

        qualifier = match.group(1)

        weekday_name = match.group(2)

        target_weekday = self.WEEKDAYS[
            weekday_name
        ]

        current_weekday = (
            reference_date.weekday()
        )

        week_start = (
            reference_date
            - timedelta(days=current_weekday)
        )

        if qualifier == "next":

            return week_start + timedelta(
                days=7 + target_weekday
            )

        if qualifier == "last":

            return week_start + timedelta(
                days=target_weekday - 7
            )

        if qualifier == "this":

            return week_start + timedelta(
                days=target_weekday
            )

        # No qualifier:
        # nearest occurrence, including today.

        days_ahead = (
            target_weekday - current_weekday
        ) % 7

        return reference_date + timedelta(
            days=days_ahead
        )

    # ======================================
    # 5. NUMERIC DATE PARSING
    # ======================================

    @staticmethod
    def parse_numeric_date(expression):

        # ISO format: YYYY-MM-DD

        if re.fullmatch(
            r"\d{4}-\d{2}-\d{2}",
            expression
        ):

            return date.fromisoformat(
                expression
            )

        # Indian format: DD/MM/YYYY
        # Also support hyphens and dots.

        match = re.fullmatch(
            r"(\d{1,2})([/.-])"
            r"(\d{1,2})\2(\d{4})",
            expression
        )

        if match:

            day = int(match.group(1))

            month = int(match.group(3))

            year = int(match.group(4))

            return date(
                year,
                month,
                day
            )

        return None

    # ======================================
    # 6. NAMED MONTH DATE PARSING
    # ======================================

    def parse_named_date(
        self,
        expression,
        reference_date
    ):

        month_pattern = "|".join(
            self.MONTHS.keys()
        )

        # Example: 15 December 2026

        day_first = re.fullmatch(
            rf"(\d{{1,2}})"
            rf"(?:st|nd|rd|th)?\s+"
            rf"({month_pattern})"
            rf"(?:\s+(\d{{4}}))?",
            expression
        )

        # Example: December 15, 2026

        month_first = re.fullmatch(
            rf"({month_pattern})\s+"
            rf"(\d{{1,2}})"
            rf"(?:st|nd|rd|th)?"
            rf"(?:,?\s+(\d{{4}}))?",
            expression
        )

        if day_first:

            day = int(
                day_first.group(1)
            )

            month = self.MONTHS[
                day_first.group(2)
            ]

            year = day_first.group(3)

        elif month_first:

            month = self.MONTHS[
                month_first.group(1)
            ]

            day = int(
                month_first.group(2)
            )

            year = month_first.group(3)

        else:

            return None

        # Explicit year:
        # preserve the user's intended year.

        if year is not None:

            return date(
                int(year),
                month,
                day
            )

        # Validate month/day using a leap year.
        # This allows 29 February but rejects
        # impossible dates such as 31 February.

        date(2000, month, day)

        # No year provided:
        # find the next valid occurrence.
        # The search includes leap-year dates.

        for offset in range(9):

            candidate_year = (
                reference_date.year + offset
            )

            try:

                candidate = date(
                    candidate_year,
                    month,
                    day
                )

            except ValueError:

                continue

            if candidate >= reference_date:

                return candidate

        raise ValueError(
            "No valid calendar date found."
        )

    # ======================================
    # 7. ADDITIONAL DATEPARSER SUPPORT
    # ======================================

    @staticmethod
    def parse_additional_date(
        expression,
        reference_date
    ):

        # Only allow explicitly quantified
        # relative-day expressions.
        # Do not allow dateparser to invent
        # missing days or months.

        if not re.fullmatch(
            r"(?:in\s+\d{1,3}\s+days?"
            r"|\d{1,3}\s+days?\s+from now)",
            expression
        ):

            return None

        parsed = dateparser.parse(
            expression,
            languages=["en"],
            settings={
                "DATE_ORDER": "DMY",

                "RELATIVE_BASE": (
                    datetime.combine(
                        reference_date,
                        datetime.min.time()
                    )
                ),

                "RETURN_AS_TIMEZONE_AWARE": False
            }
        )

        if parsed is None:

            return None

        return parsed.date()

    # ======================================
    # 8. MAIN VALIDATION METHOD
    # ======================================

    def validate(
        self,
        expression,
        reference_datetime=None
    ):

        # Missing input is not an invalid date.
        # The dialogue manager must ask for it.

        if expression is None:

            return self.build_result(
                status="missing",
                original_expression=None,
                error_type="missing_date",
                message="Appointment date is required."
            )

        if not isinstance(expression, str):

            return self.build_result(
                status="invalid",
                original_expression=expression,
                error_type="invalid_input",
                message="Date must be a string."
            )

        if not expression.strip():

            return self.build_result(
                status="missing",
                original_expression=expression,
                error_type="missing_date",
                message="Appointment date is required."
            )

        normalized = " ".join(
            expression.lower().strip().split()
        )

        # Expand abbreviated month names.
        month_aliases = {
            "jan": "january",
            "feb": "february",
            "mar": "march",
            "apr": "april",
            "jun": "june",
            "jul": "july",
            "aug": "august",
            "sep": "september",
            "sept": "september",
            "oct": "october",
            "nov": "november",
            "dec": "december"
        }

        for short, full in month_aliases.items():
            normalized = re.sub(
                rf"\b{short}\b\.?",
                full,
                normalized
            )

        # Remove ordinal suffixes.
        normalized = re.sub(
            r"\b(\d{1,2})(st|nd|rd|th)\b",
            r"\1",
            normalized
        )


        normalized = normalized.rstrip(".").strip()

        reference_date = self.get_reference_date(
            reference_datetime
        )

        # Two-digit years are ambiguous.

        if re.fullmatch(
            r"\d{1,2}[/.-]\d{1,2}[/.-]\d{2}",
            normalized
        ):

            return self.build_result(
                status="ambiguous",
                original_expression=expression,
                error_type="ambiguous_year",
                message="Please provide a four-digit year."
            )

        try:

            # Try the supported date formats
            # in a deterministic order.

            parsed_date = (
                self.parse_relative_date(
                    normalized,
                    reference_date
                )
            )

            if parsed_date is None:

                parsed_date = self.parse_weekday(
                    normalized,
                    reference_date
                )

            if parsed_date is None:

                parsed_date = (
                    self.parse_numeric_date(
                        normalized
                    )
                )

            if parsed_date is None:

                parsed_date = (
                    self.parse_named_date(
                        normalized,
                        reference_date
                    )
                )

            if parsed_date is None:

                parsed_date = (
                    self.parse_additional_date(
                        normalized,
                        reference_date
                    )
                )

        except (ValueError, OverflowError):

            return self.build_result(
                status="invalid",
                original_expression=expression,
                error_type="invalid_calendar_date",
                message="Enter a valid calendar date."
            )

        # Unsupported or incomplete expression.

        if parsed_date is None:

            return self.build_result(
                status="ambiguous",
                original_expression=expression,
                error_type="unresolved_date",
                message=(
                    "Please provide an exact "
                    "appointment date."
                )
            )

        # Past appointment dates are rejected.

        if parsed_date < reference_date:

            return self.build_result(
                status="invalid",
                original_expression=expression,
                error_type="past_date",
                message=(
                    "Appointment date cannot "
                    "be in the past."
                )
            )

        return self.build_result(
            status="valid",
            original_expression=expression,
            normalized_date=(
                parsed_date.isoformat()
            ),
            message="Appointment date is valid."
        )
