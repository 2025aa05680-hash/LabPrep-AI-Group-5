
import os
import json
import time

from pathlib import Path
from typing import Optional, Type

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, ValidationError


# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent


class LLMClient:
    """
    Reusable Gemini LLM client.

    Responsibilities:
    - Load environment configuration
    - Initialize Gemini API client
    - Generate text responses
    - Generate structured JSON responses
    - Validate structured output
    - Handle API failures
    - Track latency and token usage
    """

    def __init__(self):

        # Load configuration from project root
        load_dotenv(PROJECT_ROOT / ".env")

        self.api_key = os.getenv("GEMINI_API_KEY")

        self.model_name = os.getenv(
            "GEMINI_MODEL",
            "gemini-3.5-flash-lite"
        )

        self.enabled = (
            os.getenv("LLM_ENABLED", "true")
            .strip()
            .lower() == "true"
        )

        self.client = None
        self.initialization_error = None

        # Initialize only when LLM is enabled
        if not self.enabled:
            return

        # Validate API key
        if not self.api_key or self.api_key in {
            "YOUR_ACTUAL_API_KEY",
            "your_api_key_here"
        }:
            self.initialization_error = (
                "missing_api_key"
            )
            return

        try:

            self.timeout_seconds = int(
                os.getenv(
                    "LLM_TIMEOUT_SECONDS",
                    "30"
                )
            )

            if self.timeout_seconds <= 0:
                raise ValueError(
                    "Timeout must be positive."
                )

            # Initialize Gemini client
            self.client = genai.Client(
                api_key=self.api_key,
                http_options=types.HttpOptions(
                    timeout=self.timeout_seconds * 1000
                )
            )

        except Exception as error:

            self.initialization_error = (
                type(error).__name__
            )

    def is_available(self):
        """
        Check whether the client is locally configured.

        This does not make an API request and does
        not guarantee that the remote service is online.
        """

        return (
            self.enabled
            and self.client is not None
        )

    def _failure_result(
        self,
        error_type,
        message,
        latency_ms=0.0,
        error_code=None
    ):
        """
        Return a consistent failure response.
        """

        return {
            "status": "failed",
            "model": self.model_name,
            "text": None,
            "data": None,
            "latency_ms": round(latency_ms, 4),
            "input_tokens": None,
            "output_tokens": None,
            "total_tokens": None,
            "error_type": error_type,
            "error_code": error_code,
            "message": message
        }

    def _extract_token_usage(self, response):
        """
        Extract token usage when provided by the API.
        """

        usage = getattr(
            response,
            "usage_metadata",
            None
        )

        if usage is None:

            return {
                "input_tokens": None,
                "output_tokens": None,
                "total_tokens": None
            }

        return {
            "input_tokens": getattr(
                usage,
                "prompt_token_count",
                None
            ),
            "output_tokens": getattr(
                usage,
                "candidates_token_count",
                None
            ),
            "total_tokens": getattr(
                usage,
                "total_token_count",
                None
            )
        }

    def _generate(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        response_schema: Optional[Type[BaseModel]] = None,
        temperature: float = 0.0,
        max_output_tokens: int = 2048
    ):
        """
        Internal method for text and structured generation.
        """

        # Validate input
        if not isinstance(prompt, str) or not prompt.strip():

            return self._failure_result(
                "invalid_input",
                "Prompt must be a non-empty string."
            )

        # Check whether LLM is enabled
        if not self.enabled:

            return self._failure_result(
                "llm_disabled",
                "LLM execution is disabled."
            )

        # Check client initialization
        if not self.is_available():

            return self._failure_result(
                "client_unavailable",
                self.initialization_error
                or "LLM client is unavailable."
            )

        start_time = time.perf_counter()

        try:

            # Common generation configuration
            config_parameters = {
                "temperature": temperature,
                "max_output_tokens": max_output_tokens
            }

            # Add system instruction when provided
            if system_instruction:

                config_parameters[
                    "system_instruction"
                ] = system_instruction

            # Enable structured JSON generation
            if response_schema is not None:

                config_parameters[
                    "response_mime_type"
                ] = "application/json"

                config_parameters[
                    "response_schema"
                ] = response_schema

            # Build generation configuration
            config = types.GenerateContentConfig(
                **config_parameters
            )

            # Send request to Gemini
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=config
            )

            # Extract generated text
            response_text = (
                response.text or ""
            ).strip()

            if not response_text:

                return self._failure_result(
                    "empty_response",
                    "The LLM returned no text.",
                    (
                        time.perf_counter() - start_time
                    ) * 1000
                )

            structured_data = None

            # Parse and validate structured output
            if response_schema is not None:

                parsed_json = json.loads(response_text)

                validated_output = (
                    response_schema.model_validate(
                        parsed_json
                    )
                )

                structured_data = (
                    validated_output.model_dump(
                        mode="json"
                    )
                )

            # Extract token usage
            token_usage = self._extract_token_usage(
                response
            )

            latency_ms = (
                time.perf_counter() - start_time
            ) * 1000

            # Standard successful response
            return {
                "status": "success",
                "model": self.model_name,
                "text": response_text,
                "data": structured_data,
                "latency_ms": round(latency_ms, 4),
                **token_usage,
                "error_type": None,
                "error_code": None,
                "message": "Generation successful."
            }

        except json.JSONDecodeError:

            return self._failure_result(
                "invalid_json",
                "LLM output is not valid JSON.",
                (
                    time.perf_counter() - start_time
                ) * 1000
            )

        except ValidationError:

            return self._failure_result(
                "schema_validation_error",
                "LLM output failed schema validation.",
                (
                    time.perf_counter() - start_time
                ) * 1000
            )

        except Exception as error:

            # Do not expose raw API requests or secrets
            return self._failure_result(
                type(error).__name__,
                "LLM generation failed.",
                (
                    time.perf_counter() - start_time
                ) * 1000,
                getattr(error, "code", None)
            )

    def generate_text(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: float = 0.0,
        max_output_tokens: int = 2048
    ):
        """
        Generate an ordinary text response.
        """

        return self._generate(
            prompt=prompt,
            system_instruction=system_instruction,
            temperature=temperature,
            max_output_tokens=max_output_tokens
        )

    def generate_structured(
        self,
        prompt: str,
        response_schema: Type[BaseModel],
        system_instruction: Optional[str] = None,
        temperature: float = 0.0,
        max_output_tokens: int = 2048
    ):
        """
        Generate and validate structured JSON output.
        """

        if (
            not isinstance(response_schema, type)
            or not issubclass(response_schema, BaseModel)
        ):

            return self._failure_result(
                "invalid_schema",
                "Response schema must be a Pydantic model."
            )

        return self._generate(
            prompt=prompt,
            system_instruction=system_instruction,
            response_schema=response_schema,
            temperature=temperature,
            max_output_tokens=max_output_tokens
        )
