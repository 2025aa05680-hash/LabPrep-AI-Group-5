
import os
import time

from dotenv import load_dotenv
from google import genai
from google.genai import types


def test_llm_connection():
    """
    Verify Gemini API connectivity.

    This script checks:
    1. Environment configuration
    2. API key availability
    3. Model accessibility
    4. Response generation
    5. API response latency
    """

    # Load environment variables from .env
    load_dotenv()

    api_key = os.getenv("GEMINI_API_KEY")

    model_name = os.getenv(
        "GEMINI_MODEL",
        "gemini-2.5-flash"
    )

    timeout_seconds = int(
        os.getenv("LLM_TIMEOUT_SECONDS", "30")
    )

    print("=" * 65)
    print("GEMINI LLM CONNECTIVITY TEST")
    print("=" * 65)

    # Validate API key configuration
    if not api_key or api_key in {
        "YOUR_ACTUAL_API_KEY",
        "your_api_key_here"
    }:

        print("Status: FAILED")
        print("Reason: Gemini API key is missing.")
        return False

    print("API key configured: Yes")
    print(f"Selected model: {model_name}")

    try:

        # Initialize Gemini client
        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=timeout_seconds * 1000
            )
        )

        # Simple test prompt
        prompt = (
            "Reply with exactly the following text: "
            "LLM_CONNECTION_SUCCESS"
        )

        # Start latency measurement
        start_time = time.perf_counter()

        # Send request to the LLM
        response = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0,
                max_output_tokens=512
            )
        )

        # Stop latency measurement
        end_time = time.perf_counter()

        latency_ms = (
            end_time - start_time
        ) * 1000

        response_text = (
            response.text or ""
        ).strip()

        print("\nModel response:")
        print(response_text)

        print(
            f"\nResponse latency: "
            f"{latency_ms:.2f} ms"
        )

        if response_text == "LLM_CONNECTION_SUCCESS":

            print("\nStatus: SUCCESS")
            print("Gemini API is accessible.")

            return True

        print("\nStatus: UNEXPECTED RESPONSE")
        print("API responded but output did not match.")

        return False

    except Exception as error:

        print("\nStatus: FAILED")

        # Avoid printing potentially sensitive request data
        print(
            f"Error type: "
            f"{type(error).__name__}"
        )

        error_code = getattr(error, "code", None)

        if error_code is not None:
            print(f"Error code: {error_code}")

        print(
            "Check API configuration, "
            "model availability, quota "
            "and internet connectivity."
        )

        return False


if __name__ == "__main__":

    success = test_llm_connection()

    raise SystemExit(0 if success else 1)
