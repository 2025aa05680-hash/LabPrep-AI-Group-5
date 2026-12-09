
from pydantic import ValidationError

from src.nlu_schema import NLUExtraction
from src.nlu_api_schema import NLUExtractionAPISchema


def generate_nlu_extraction(
    llm,
    prompt,
    system_instruction
):
    """
    Generate structured NLU output using the
    Gemini-compatible API schema.

    Validate the original response against
    the application's stricter schema.
    """

    # Step 1: Generate using compatible schema
    result = llm.generate_structured(
        prompt=prompt,
        response_schema=NLUExtractionAPISchema,
        system_instruction=system_instruction,
        temperature=0.0
    )

    # Step 2: Return API failures unchanged
    if result["status"] != "success":
        return result

    try:

        # Step 3: Validate the ORIGINAL response
        validated = NLUExtraction.model_validate_json(
            result["text"]
        )

        # Step 4: Store validated structured output
        result["data"] = validated.model_dump(
            mode="json"
        )

        result["fallback_required"] = False

        return result

    except ValidationError:

        # Step 5: Handle strict validation failures
        result.update({
            "status": "failed",
            "data": None,
            "error_type": "nlu_validation_error",
            "error_code": None,
            "message": (
                "Generated NLU output failed "
                "application schema validation."
            ),
            "fallback_required": True
        })

        return result
