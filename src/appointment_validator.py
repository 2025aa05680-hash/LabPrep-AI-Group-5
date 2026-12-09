
from datetime import datetime, date, time

from zoneinfo import ZoneInfo

from src.date_validator import DateValidator
from src.time_validator import TimeValidator


class AppointmentValidator:
    """
    Combined appointment date and time validation.

    Responsibilities:
    - Validate individual date and time expressions.
    - Preserve partially valid information.
    - Construct timezone-aware appointments.
    - Reject appointments in the past.
    - Identify fields requiring clarification.
    """

    def __init__(
        self,
        timezone="Asia/Kolkata"
    ):

        self.timezone = ZoneInfo(timezone)

        self.date_validator = DateValidator(
            timezone=timezone
        )

        self.time_validator = TimeValidator()

    # ======================================
    # 1. REFERENCE DATETIME
    # ======================================

    def get_reference_datetime(
        self,
        reference_datetime=None
    ):

        if reference_datetime is None:

            return datetime.now(
                self.timezone
            )

        if not isinstance(
            reference_datetime,
            datetime
        ):

            raise ValueError(
                "Reference must be a datetime object."
            )

        # Interpret naive datetime as local time.

        if reference_datetime.tzinfo is None:

            return reference_datetime.replace(
                tzinfo=self.timezone
            )

        # Convert timezone-aware reference
        # to the application's timezone.

        return reference_datetime.astimezone(
            self.timezone
        )

    # ======================================
    # 2. STANDARD RESPONSE FORMAT
    # ======================================

    def build_result(
        self,
        status,
        date_result,
        time_result,
        appointment_datetime=None,
        missing_fields=None,
        invalid_fields=None,
        ambiguous_fields=None,
        error_type=None,
        message=None
    ):

        return {
            "status": status,

            "normalized_date": date_result.get(
                "normalized_date"
            ),

            "normalized_time": time_result.get(
                "normalized_time"
            ),

            "appointment_datetime": (
                appointment_datetime
            ),

            "timezone": str(self.timezone),

            "date_validation": date_result,

            "time_validation": time_result,

            "missing_fields": (
                missing_fields
                if missing_fields is not None
                else []
            ),

            "invalid_fields": (
                invalid_fields
                if invalid_fields is not None
                else []
            ),

            "ambiguous_fields": (
                ambiguous_fields
                if ambiguous_fields is not None
                else []
            ),

            "error_type": error_type,

            "message": message
        }

    # ======================================
    # 3. IDENTIFY FIELD-LEVEL PROBLEMS
    # ======================================

    @staticmethod
    def identify_problem_fields(
        date_result,
        time_result
    ):

        missing_fields = []

        invalid_fields = []

        ambiguous_fields = []

        results = {
            "date": date_result,
            "time": time_result
        }

        for field, result in results.items():

            status = result["status"]

            if status == "missing":

                missing_fields.append(field)

            elif status == "invalid":

                invalid_fields.append(field)

            elif status == "ambiguous":

                ambiguous_fields.append(field)

        return (
            missing_fields,
            invalid_fields,
            ambiguous_fields
        )

    # ======================================
    # 4. MAIN APPOINTMENT VALIDATION
    # ======================================

    def validate(
        self,
        date_expression=None,
        time_expression=None,
        reference_datetime=None
    ):

        # Step 1: Establish a common reference.

        reference = self.get_reference_datetime(
            reference_datetime
        )

        # Step 2: Validate date independently.

        date_result = self.date_validator.validate(
            date_expression,
            reference
        )

        # Step 3: Validate time independently.

        time_result = self.time_validator.validate(
            time_expression
        )

        # Step 4: Identify problematic fields.

        (
            missing_fields,
            invalid_fields,
            ambiguous_fields

        ) = self.identify_problem_fields(
            date_result,
            time_result
        )

        # Step 5: Invalid information has
        # the highest priority.

        if invalid_fields:

            return self.build_result(
                status="invalid",
                date_result=date_result,
                time_result=time_result,
                missing_fields=missing_fields,
                invalid_fields=invalid_fields,
                ambiguous_fields=ambiguous_fields,
                error_type="invalid_appointment_fields",
                message=(
                    "One or more appointment "
                    "fields are invalid."
                )
            )

        # Step 6: Handle ambiguous information.

        if ambiguous_fields:

            return self.build_result(
                status="ambiguous",
                date_result=date_result,
                time_result=time_result,
                missing_fields=missing_fields,
                ambiguous_fields=ambiguous_fields,
                error_type="ambiguous_appointment_fields",
                message=(
                    "Appointment information "
                    "requires clarification."
                )
            )

        # Step 7: Handle missing information.

        if missing_fields:

            return self.build_result(
                status="incomplete",
                date_result=date_result,
                time_result=time_result,
                missing_fields=missing_fields,
                error_type="missing_appointment_fields",
                message=(
                    "Additional appointment "
                    "information is required."
                )
            )

        # Step 8: Convert normalized strings
        # into Python date and time objects.

        appointment_date = date.fromisoformat(
            date_result["normalized_date"]
        )

        appointment_time = time.fromisoformat(
            time_result["normalized_time"]
        )

        # Step 9: Construct a timezone-aware
        # appointment datetime.

        appointment = datetime.combine(
            appointment_date,
            appointment_time,
            tzinfo=self.timezone
        )

        # Step 10: Reject past appointments.

        if appointment < reference:

            return self.build_result(
                status="invalid",
                date_result=date_result,
                time_result=time_result,
                invalid_fields=["time"],
                error_type="past_appointment",
                message=(
                    "Appointment date and time "
                    "cannot be in the past."
                )
            )

        # Step 11: Return valid appointment.

        return self.build_result(
            status="valid",
            date_result=date_result,
            time_result=time_result,
            appointment_datetime=(
                appointment.isoformat()
            ),
            message="Appointment is valid."
        )
