
import json

from google.genai import types

from src.llm_client import LLMClient
from src.nlu_schema import NLUExtraction
from src.llm_client_demo import DemoExtractionSchema
from src.retriever import LabRetriever

from src.prompts import (
    build_nlu_system_prompt,
    build_nlu_user_prompt
)


def run_diagnostic(
    llm,
    title,
    prompt,
    schema,
    system_instruction
):

    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)

    try:

        config = types.GenerateContentConfig(
            temperature=0.0,
            max_output_tokens=2048,
            system_instruction=system_instruction,
            response_mime_type="application/json",
            response_schema=schema
        )

        response = llm.client.models.generate_content(
            model=llm.model_name,
            contents=prompt,
            config=config
        )

        print("STATUS: SUCCESS")
        print("Response:", response.text)

        return True

    except Exception as error:

        print("STATUS: FAILED")
        print("Error type:", type(error).__name__)

        print(
            "Error code:",
            getattr(error, "code", None)
        )

        # Print detailed error for local debugging
        print("Detailed error:")
        print(str(error))

        return False


def run_diagnostics():

    llm = LLMClient()

    retriever = LabRetriever()

    if not llm.is_available():

        print("LLM client is unavailable.")
        return

    print("=" * 70)
    print("NLU SCHEMA COMPATIBILITY DIAGNOSTICS")
    print("=" * 70)

    print("Model:", llm.model_name)

    # Inspect the generated Pydantic schema

    print("\nGENERATED NLU JSON SCHEMA:")

    print(
        json.dumps(
            NLUExtraction.model_json_schema(),
            indent=4
        )
    )

    # Diagnostic 1:
    # Previously successful simple schema

    result_1 = run_diagnostic(

        llm=llm,

        title="TEST 1 - SIMPLE SCHEMA + SIMPLE PROMPT",

        prompt="I have a CBC tomorrow at 9 AM.",

        schema=DemoExtractionSchema,

        system_instruction=(
            "Extract the laboratory test name, "
            "appointment date and appointment time."
        )
    )

    # Diagnostic 2:
    # New schema with a short system prompt

    result_2 = run_diagnostic(

        llm=llm,

        title="TEST 2 - NLU SCHEMA + SIMPLE PROMPT",

        prompt="I have a CBC tomorrow at 9 AM.",

        schema=NLUExtraction,

        system_instruction=(
            "Extract the user intent and entities "
            "according to the supplied schema."
        )
    )

    # Diagnostic 3:
    # Full NLU schema and full system prompt

    result_3 = run_diagnostic(

        llm=llm,

        title="TEST 3 - NLU SCHEMA + FULL PROMPT",

        prompt=build_nlu_user_prompt(
            "My cholesterol panel is next Tuesday at 8 AM."
        ),

        schema=NLUExtraction,

        system_instruction=build_nlu_system_prompt(
            retriever
        )
    )

    print("\n" + "=" * 70)
    print("DIAGNOSTIC SUMMARY")
    print("=" * 70)

    print("Simple schema:", result_1)

    print(
        "NLU schema with simple prompt:",
        result_2
    )

    print(
        "NLU schema with full prompt:",
        result_3
    )


if __name__ == "__main__":

    run_diagnostics()
