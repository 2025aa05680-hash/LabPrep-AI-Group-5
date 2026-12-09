
import re

from datetime import time


class TimeValidator:
    """
    Deterministic appointment time validation.

    Supports:
    - 12-hour clock
    - 24-hour clock
    - Noon and midnight
    - Invalid hour and minute detection
    - Ambiguous time detection
    """

    # ======================================
    # 1. STANDARD RESULT FORMAT
    # ======================================

    @staticmethod
    def build_result(
        status,
        original_expression,
        normalized_time=None,
        error_type=None,
        message=None
    ):

        return {
            "status": status,
            "original_expression": original_expression,
            "normalized_time": normalized_time,
            "error_type": error_type,
            "message": message
        }

    # ======================================
    # 2. NORMALIZE INPUT EXPRESSION
    # ======================================

    @staticmethod
    def normalize_expression(expression):

        normalized = " ".join(
            expression.lower().strip().split()
        )

        # Standardize AM/PM representations.

        normalized = re.sub(
            r"\b([ap])\s*\.?\s*m\.?(?!\w)",
            r"\1m",
            normalized
        )

        # Remove trailing sentence punctuation.

        normalized = normalized.rstrip(".!?").strip()

        # Remove optional leading connector.

        normalized = re.sub(
            r"^at\s+",
            "",
            normalized
        )

        return normalized

    # ======================================
    # 3. PARSE 12-HOUR CLOCK
    # ======================================

    @staticmethod
    def parse_12_hour(expression):

        pattern = (
            r"(\d{1,2})"
            r"(?::(\d{2}))?"
            r"\s*(am|pm)"
        )

        match = re.fullmatch(
            pattern,
            expression
        )

        if not match:

            return None

        hour = int(match.group(1))

        minute = (
            int(match.group(2))
            if match.group(2) is not None
            else 0
        )

        period = match.group(3)

        # Validate 12-hour clock range.

        if not 1 <= hour <= 12:

            raise ValueError("Invalid hour.")

        if not 0 <= minute <= 59:

            raise ValueError("Invalid minute.")

        # Convert AM/PM to 24-hour clock.

        if period == "am":

            hour = hour % 12

        else:

            hour = (hour % 12) + 12

        return time(hour, minute)

    # ======================================
    # 4. PARSE 24-HOUR CLOCK
    # ======================================

    @staticmethod
    def parse_24_hour(expression):

        match = re.fullmatch(
            r"(\d{1,2}):(\d{2})",
            expression
        )

        if not match:

            return None

        hour = int(match.group(1))

        minute = int(match.group(2))

        # datetime.time automatically validates
        # hour and minute ranges.

        return time(hour, minute)

    # ======================================
    # 5. PARSE SPECIAL EXPRESSIONS
    # ======================================

    @staticmethod
    def parse_special_time(expression):

        special_times = {
            "noon": time(12, 0),
            "midnight": time(0, 0)
        }

        return special_times.get(expression)

    # ======================================
    # 6. MAIN VALIDATION METHOD
    # ======================================

    def validate(self, expression):

        # Handle missing input.

        if expression is None:

            return self.build_result(
                status="missing",
                original_expression=None,
                error_type="missing_time",
                message="Appointment time is required."
            )

        # Reject unsupported input types.

        if not isinstance(expression, str):

            return self.build_result(
                status="invalid",
                original_expression=expression,
                error_type="invalid_input",
                message="Time must be a string."
            )

        if not expression.strip():

            return self.build_result(
                status="missing",
                original_expression=expression,
                error_type="missing_time",
                message="Appointment time is required."
            )

        normalized = self.normalize_expression(
            expression
        )

        # A standalone hour is ambiguous
        # unless AM/PM is explicitly provided.

        if re.fullmatch(r"\d{1,2}", normalized):

            hour = int(normalized)

            if not 0 <= hour <= 23:

                return self.build_result(
                    status="invalid",
                    original_expression=expression,
                    error_type="invalid_clock_time",
                    message="Enter a valid appointment time."
                )

            return self.build_result(
                status="ambiguous",
                original_expression=expression,
                error_type="ambiguous_hour",
                message=(
                    "Please specify AM or PM, "
                    "or enter time in HH:MM format."
                )
            )

        try:

            # Try special expressions first.

            parsed_time = self.parse_special_time(
                normalized
            )

            # Try 12-hour clock.

            if parsed_time is None:

                parsed_time = self.parse_12_hour(
                    normalized
                )

            # Try 24-hour clock.

            if parsed_time is None:

                parsed_time = self.parse_24_hour(
                    normalized
                )

        except ValueError:

            return self.build_result(
                status="invalid",
                original_expression=expression,
                error_type="invalid_clock_time",
                message="Enter a valid appointment time."
            )

        # Unresolved or vague expressions.

        if parsed_time is None:

            return self.build_result(
                status="ambiguous",
                original_expression=expression,
                error_type="unresolved_time",
                message=(
                    "Please provide an exact "
                    "appointment time."
                )
            )

        # Return normalized 24-hour time.

        return self.build_result(
            status="valid",
            original_expression=expression,
            normalized_time=parsed_time.strftime(
                "%H:%M"
            ),
            message="Appointment time is valid."
        )
