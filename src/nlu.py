
import time

from pydantic import ValidationError

from src.retriever import LabRetriever

from src.llm_client import LLMClient

from src.llm_resilience import ResilientLLMClient

from src.nlu_schema import NLUExtraction, Intent

from src.prompts import (
    build_nlu_system_prompt,
    build_nlu_user_prompt
)

from src.nlu_generation import (
    generate_nlu_extraction
)

from src.rule_based_nlu import RuleBasedNLU


class HybridNLU:
    """
    Unified Natural Language Understanding engine.

    Primary engine:
        Gemini LLM

    Secondary engine:
        Deterministic rule-based NLU

    Both engines return the same application schema.
    """

    MAX_MESSAGE_LENGTH = 2000

    def __init__(
        self,
        retriever=None,
        llm=None,
        fallback=None,
        use_llm=True
    ):

        # Reuse Member 1's retriever.

        self.retriever = (
            retriever
            if retriever is not None
            else LabRetriever()
        )

        self.use_llm = use_llm

        # Initialize the offline engine.

        self.fallback = (
            fallback
            if fallback is not None
            else RuleBasedNLU(
                retriever=self.retriever
            )
        )

        # Initialize the LLM only when enabled.

        self.llm = llm

        if self.use_llm and self.llm is None:

            self.llm = ResilientLLMClient(
                client=LLMClient()
            )

        # Build the system prompt once.

        self.system_prompt = None

        if self.use_llm:

            self.system_prompt = (
                build_nlu_system_prompt(
                    self.retriever
                )
            )

    # ======================================
    # 1. STANDARD RESPONSE FORMAT
    # ======================================

    @staticmethod
    def build_result(
        status,
        source,
        data,
        start_time,
        fallback_used=False,
        fallback_reason=None,
        error_type=None,
        message=None,
        llm_metadata=None
    ):

        latency_ms = (
            time.perf_counter() - start_time
        ) * 1000

        return {
            "status": status,
            "source": source,
            "data": data,

            "latency_ms": round(
                latency_ms,
                4
            ),

            "fallback_used": fallback_used,

            "fallback_reason": fallback_reason,

            "error_type": error_type,

            "message": message,

            "llm_metadata": llm_metadata
        }

    # ======================================
    # 2. LLM EXECUTION METADATA
    # ======================================

    @staticmethod
    def extract_llm_metadata(result):
        """
        Preserve useful evaluation metadata
        without storing the full generated text.
        """

        return {
            "model": result.get("model"),

            "status": result.get("status"),

            "latency_ms": result.get(
                "latency_ms"
            ),

            "total_latency_ms": result.get(
                "total_latency_ms"
            ),

            "input_tokens": result.get(
                "input_tokens"
            ),

            "output_tokens": result.get(
                "output_tokens"
            ),

            "total_tokens": result.get(
                "total_tokens"
            ),

            "attempts": result.get("attempts"),

            "retry_count": result.get(
                "retry_count"
            ),

            "error_type": result.get(
                "error_type"
            ),

            "error_code": result.get(
                "error_code"
            )
        }

    # ======================================
    # 3. COMMON OUTPUT VALIDATION
    # ======================================

    def validate_output(self, data):

        extraction = NLUExtraction.model_validate(
            data
        )

        cleaned = extraction.model_dump(
            mode="python"
        )

        # Check for conflicting positive and
        # negative test mentions.

        if extraction.intent not in {
            Intent.RESTART,
            Intent.OUT_OF_SCOPE
        }:

            if self.fallback.has_conflicting_tests(
                cleaned
            ):

                raise ValueError(
                    "conflicting_entities"
                )

        # Remove irrelevant entities using
        # the existing consistency rules.

        cleaned = self.fallback.clean_entities(
            extraction.intent,
            cleaned
        )

        # Confirmation must agree with intent.

        cleaned["confirmation"] = (
            self.fallback.intent_classifier
            .extract_confirmation(
                extraction.intent
            )
        )

        validated = NLUExtraction.model_validate(
            cleaned
        )

        return validated.model_dump(
            mode="json"
        )

    # ======================================
    # 4. EXECUTE OFFLINE ENGINE
    # ======================================

    def run_fallback(
        self,
        message,
        start_time,
        fallback_used,
        fallback_reason=None,
        llm_metadata=None
    ):

        result = self.fallback.understand(
            message
        )

        if result["status"] != "success":

            return self.build_result(
                status="failed",
                source="rule_based",
                data=None,
                start_time=start_time,
                fallback_used=fallback_used,
                fallback_reason=fallback_reason,
                error_type=result.get(
                    "error_type"
                ),
                message=result.get("message"),
                llm_metadata=llm_metadata
            )

        try:

            data = self.validate_output(
                result["data"]
            )

        except ValidationError:

            return self.build_result(
                status="failed",
                source="rule_based",
                data=None,
                start_time=start_time,
                fallback_used=fallback_used,
                fallback_reason=fallback_reason,
                error_type="schema_validation_error",
                message="Offline output is invalid.",
                llm_metadata=llm_metadata
            )

        except ValueError:

            return self.build_result(
                status="failed",
                source="rule_based",
                data=None,
                start_time=start_time,
                fallback_used=fallback_used,
                fallback_reason=fallback_reason,
                error_type="conflicting_entities",
                message="Clarification is required.",
                llm_metadata=llm_metadata
            )

        return self.build_result(
            status="success",
            source="rule_based",
            data=data,
            start_time=start_time,
            fallback_used=fallback_used,
            fallback_reason=fallback_reason,
            message="Offline extraction successful.",
            llm_metadata=llm_metadata
        )

    # ======================================
    # 5. MAIN HYBRID NLU METHOD
    # ======================================

    def understand(self, message):

        start_time = time.perf_counter()

        # Step 1: Validate user input.

        if (
            not isinstance(message, str)
            or not message.strip()
        ):

            return self.build_result(
                status="failed",
                source=None,
                data=None,
                start_time=start_time,
                error_type="invalid_input",
                message="Enter a non-empty message."
            )

        if len(message) > self.MAX_MESSAGE_LENGTH:

            return self.build_result(
                status="failed",
                source=None,
                data=None,
                start_time=start_time,
                error_type="message_too_long",
                message="Message is too long."
            )

        # Step 2: Use offline mode directly
        # when the LLM is disabled.

        if not self.use_llm:

            return self.run_fallback(
                message=message,
                start_time=start_time,
                fallback_used=False,
                fallback_reason="llm_disabled"
            )

        # Step 3: Execute the primary engine.

        user_prompt = build_nlu_user_prompt(
            message
        )

        llm_result = generate_nlu_extraction(
            llm=self.llm,
            prompt=user_prompt,
            system_instruction=self.system_prompt
        )

        metadata = self.extract_llm_metadata(
            llm_result
        )

        # Step 4: Handle LLM execution failure.

        if llm_result["status"] != "success":

            return self.run_fallback(
                message=message,
                start_time=start_time,
                fallback_used=True,
                fallback_reason=(
                    llm_result.get("error_type")
                    or "llm_failure"
                ),
                llm_metadata=metadata
            )

        # Step 5: Validate the LLM output.

        try:

            data = self.validate_output(
                llm_result["data"]
            )

        except ValidationError:

            return self.run_fallback(
                message=message,
                start_time=start_time,
                fallback_used=True,
                fallback_reason=(
                    "schema_validation_error"
                ),
                llm_metadata=metadata
            )

        except ValueError:

            # Do not silently override
            # contradictory user information.

            return self.build_result(
                status="failed",
                source="llm",
                data=None,
                start_time=start_time,
                error_type="conflicting_entities",
                message=(
                    "Conflicting test information. "
                    "Clarification is required."
                ),
                llm_metadata=metadata
            )

        # Step 6: Return validated LLM output.

        return self.build_result(
            status="success",
            source="llm",
            data=data,
            start_time=start_time,
            fallback_used=False,
            message="LLM extraction successful.",
            llm_metadata=metadata
        )
