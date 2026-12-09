
import json

from datetime import datetime

from zoneinfo import ZoneInfo

from src.appointment_validator import (
    AppointmentValidator
)


def main():

    validator = AppointmentValidator()

    reference = datetime(
        2026, 12, 8,
        15, 0,
        tzinfo=ZoneInfo("Asia/Kolkata")
    )

    cases = [

        ("tomorrow", "9 AM", "valid"),

        ("today", "5 PM", "valid"),

        ("today", "9 AM", "invalid"),

        ("32 December", "9 AM", "invalid"),

        ("tomorrow", "29:00", "invalid"),

        ("32 December", "29:00", "invalid"),

        ("tomorrow", "morning", "ambiguous"),

        ("next week", "9 AM", "ambiguous"),

        ("tomorrow", "9", "ambiguous"),

        ("tomorrow", None, "incomplete"),

        (None, "9 AM", "incomplete"),

        (None, None, "incomplete"),

        ("32 December", None, "invalid"),

        ("next week", None, "ambiguous"),

        ("next Tuesday", "8 AM", "valid")
    ]

    passed = 0

    print("=" * 70)

    print("APPOINTMENT VALIDATION DEMONSTRATION")

    print("External API calls: 0")

    print(
        f"Reference datetime: "
        f"{reference.isoformat()}"
    )

    print("=" * 70)

    for index, case in enumerate(cases, start=1):

        date_expression, time_expression, expected = case

        result = validator.validate(
            date_expression,
            time_expression,
            reference
        )

        actual = result["status"]

        correct = actual == expected

        if correct:

            passed += 1

        print("\n" + "=" * 70)

        print(f"CASE {index}")

        print(f"Date: {date_expression}")

        print(f"Time: {time_expression}")

        print(f"Expected status: {expected}")

        print(f"Actual status: {actual}")

        print(
            "Result: PASS"
            if correct
            else "Result: FAIL"
        )

        print(
            json.dumps(
                result,
                indent=4
            )
        )

    print("\n" + "=" * 70)

    print("FINAL DEMONSTRATION SUMMARY")

    print("=" * 70)

    print(f"Total cases: {len(cases)}")

    print(f"Passed: {passed}")

    print(f"Failed: {len(cases) - passed}")

    print(
        f"Status accuracy: "
        f"{passed / len(cases) * 100:.2f}%"
    )


if __name__ == "__main__":

    main()
