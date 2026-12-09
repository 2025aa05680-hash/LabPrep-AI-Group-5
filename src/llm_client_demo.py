
import json

from typing import Optional
from pydantic import BaseModel

from src.llm_client import LLMClient


# Temporary schema for demonstration only.
# The complete NLU schema will be created in Part 2C.
class DemoExtractionSchema(BaseModel):

    test_name: str

    appointment_date: Optional[str] = None

    appointment_time: Optional[str] = None


def print_result(title, result):

    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)

    print(
        json.dumps(
            result,
            indent=4,
            ensure_ascii=False
        )
    )


def run_demo():

    llm = LLMClient()

    print("=" * 70)
    print("LLM CLIENT DEMONSTRATION")
    print("=" * 70)

    print(f"Model: {llm.model_name}")
    print(f"LLM enabled: {llm.enabled}")
    print(f"Client configured: {llm.is_available()}")

    # ---------------------------------------
    # DEMO 1: Plain text generation
    # ---------------------------------------

    result_1 = llm.generate_text(
        prompt=(
            "Expand the abbreviation CBC. "
            "Return only the expanded name."
        ),
        system_instruction=(
            "You are a concise academic assistant."
        )
    )

    print_result(
        "DEMO 1 - TEXT GENERATION",
        result_1
    )

    # ---------------------------------------
    # DEMO 2: Structured entity extraction
    # ---------------------------------------

    result_2 = llm.generate_structured(
        prompt=(
            "I have a lipid profile tomorrow at 9 AM."
        ),
        response_schema=DemoExtractionSchema,
        system_instruction=(
            "Extract the laboratory test name, "
            "appointment date expression and "
            "appointment time expression. "
            "Do not invent missing information."
        )
    )

    print_result(
        "DEMO 2 - STRUCTURED GENERATION",
        result_2
    )

    # ---------------------------------------
    # DEMO 3: Missing information
    # ---------------------------------------

    result_3 = llm.generate_structured(
        prompt="I have a CBC test.",
        response_schema=DemoExtractionSchema,
        system_instruction=(
            "Extract the laboratory test name, "
            "appointment date and appointment time. "
            "Return null for missing information."
        )
    )

    print_result(
        "DEMO 3 - MISSING ENTITIES",
        result_3
    )

    # ---------------------------------------
    # DEMO 4: Empty prompt
    # ---------------------------------------

    result_4 = llm.generate_text(
        prompt=""
    )

    print_result(
        "DEMO 4 - INVALID INPUT",
        result_4
    )

    # ---------------------------------------
    # DEMO 5: Disabled LLM
    # ---------------------------------------

    llm.enabled = False

    result_5 = llm.generate_text(
        prompt="Explain CBC."
    )

    print_result(
        "DEMO 5 - DISABLED LLM",
        result_5
    )


if __name__ == "__main__":

    run_demo()
