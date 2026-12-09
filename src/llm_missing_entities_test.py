
import json

from src.llm_client import LLMClient
from src.llm_client_demo import DemoExtractionSchema


def run_missing_entities_test():

    llm = LLMClient()

    print("=" * 70)
    print("MISSING ENTITY EXTRACTION - RETEST")
    print("=" * 70)

    result = llm.generate_structured(
        prompt="I have a CBC test.",
        response_schema=DemoExtractionSchema,
        system_instruction=(
            "Extract the laboratory test name, "
            "appointment date and appointment time. "
            "Return null for missing information."
        )
    )

    print(json.dumps(result, indent=4))

    # Verify whether API generation succeeded
    if result["status"] != "success":

        print("\nTEST STATUS: API FAILURE")
        print("Error:", result["error_type"])
        print("Error code:", result["error_code"])

        return False

    data = result["data"]

    # Validate expected extraction
    test_name_valid = (
        data["test_name"].strip().lower()
        in {"cbc", "complete blood count", "cbc test"}
    )

    date_valid = (
        data["appointment_date"] is None
    )

    time_valid = (
        data["appointment_time"] is None
    )

    print("\nVALIDATION RESULTS")
    print("-" * 40)

    print("Test name correct:", test_name_valid)
    print("Missing date handled:", date_valid)
    print("Missing time handled:", time_valid)

    passed = all([
        test_name_valid,
        date_valid,
        time_valid
    ])

    if passed:
        print("\nTEST STATUS: PASSED")
    else:
        print("\nTEST STATUS: FAILED")

    return passed


if __name__ == "__main__":

    success = run_missing_entities_test()

    raise SystemExit(0 if success else 1)
