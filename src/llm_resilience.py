
import os
import time

from src.llm_client import LLMClient


class ResilientLLMClient:
    """
    Wrapper around the existing LLM client.

    Provides:
    - Configurable retries
    - Exponential backoff
    - Retry history
    - Total execution latency
    - Graceful failure propagation
    """

    # Temporary HTTP errors eligible for retry
    RETRYABLE_ERROR_CODES = {
        408,
        500,
        502,
        503,
        504
    }

    # Temporary network-related exceptions
    RETRYABLE_ERROR_TYPES = {
        "TimeoutError",
        "ConnectTimeout",
        "ReadTimeout",
        "ConnectionError",
        "ConnectError"
    }

    def __init__(
        self,
        client=None,
        max_retries=None,
        base_delay=None
    ):

        # Reuse the existing LLM client
        self.client = (
            client if client is not None
            else LLMClient()
        )

        # Load retry configuration
        self.max_retries = (
            max_retries
            if max_retries is not None
            else int(
                os.getenv("LLM_MAX_RETRIES", "0")
            )
        )

        self.base_delay = (
            base_delay
            if base_delay is not None
            else float(
                os.getenv(
                    "LLM_RETRY_DELAY_SECONDS",
                    "1"
                )
            )
        )

        # Validate configuration
        if (
            not isinstance(self.max_retries, int)
            or self.max_retries < 0
            or self.max_retries > 3
        ):
            raise ValueError(
                "Maximum retries must be between 0 and 3."
            )

        if not 0 <= self.base_delay <= 5:
            raise ValueError(
                "Retry delay must be between 0 and 5 seconds."
            )

    def is_retryable(self, result):
        """
        Determine whether a failed request
        is eligible for another attempt.
        """

        if result.get("status") == "success":
            return False

        error_code = result.get("error_code")
        error_type = result.get("error_type")

        # Normalize HTTP error code
        try:
            error_code = int(error_code)

        except (TypeError, ValueError):
            error_code = None

        # If HTTP status is available, prioritize it
        if error_code is not None:

            return (
                error_code
                in self.RETRYABLE_ERROR_CODES
            )

        return (
            error_type
            in self.RETRYABLE_ERROR_TYPES
        )

    def calculate_delay(self, retry_number):
        """
        Calculate exponential backoff delay.

        Retry 1: base_delay
        Retry 2: base_delay * 2
        Retry 3: base_delay * 4
        """

        return min(
            self.base_delay * (2 ** (retry_number - 1)),
            10.0
        )

    def _execute_with_retry(
        self,
        generation_function,
        **kwargs
    ):
        """
        Execute an LLM request with bounded retries.
        """

        start_time = time.perf_counter()

        retry_history = []

        max_attempts = self.max_retries + 1

        for attempt in range(1, max_attempts + 1):

            # Execute the underlying LLM method
            result = generation_function(**kwargs)

            # Record the result of each attempt
            retry_history.append({
                "attempt": attempt,
                "status": result.get("status"),
                "error_type": result.get("error_type"),
                "error_code": result.get("error_code"),
                "latency_ms": result.get("latency_ms")
            })

            # Stop if generation succeeds
            if result.get("status") == "success":
                break

            # Stop for permanent failures
            if not self.is_retryable(result):
                break

            # Stop if retry limit is reached
            if attempt >= max_attempts:
                break

            # Wait before the next attempt
            delay = self.calculate_delay(attempt)

            retry_history[-1][
                "retry_delay_seconds"
            ] = delay

            time.sleep(delay)

        # Measure total time including retry delays
        total_latency_ms = (
            time.perf_counter() - start_time
        ) * 1000

        # Preserve original result fields
        final_result = dict(result)

        # Add resilience-related metadata
        final_result.update({
            "attempts": len(retry_history),
            "retry_count": len(retry_history) - 1,
            "retry_history": retry_history,
            "total_latency_ms": round(
                total_latency_ms,
                4
            ),
            "fallback_required": (
                result.get("status") != "success"
            )
        })

        return final_result

    def generate_text(self, **kwargs):
        """
        Generate text with retry support.
        """

        return self._execute_with_retry(
            self.client.generate_text,
            **kwargs
        )

    def generate_structured(self, **kwargs):
        """
        Generate structured output with retry support.
        """

        return self._execute_with_retry(
            self.client.generate_structured,
            **kwargs
        )
