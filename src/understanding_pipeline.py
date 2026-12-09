
import time

from src.retriever import LabRetriever

from src.nlu import HybridNLU

from src.appointment_validator import (
    AppointmentValidator
)


class UnderstandingPipeline:
    """
    Unified understanding pipeline.

    Combines:
    1. Hybrid NLU
    2. Laboratory test retrieval
    3. Appointment validation

    This component is stateless.
    Conversation state is managed by Member 3.
    """

    NON_APPOINTMENT_INTENTS = {
        "greeting",
        "restart",
        "out_of_scope",
        "unknown",
        "confirm",
        "deny"
    }

    # ======================================
    # 1. INITIALIZATION
    # ======================================

    def __init__(
        self,
        retriever=None,
        nlu=None,
        appointment_validator=None,
        use_llm=True
    ):

        self.retriever = (
            retriever
            if retriever is not None
            else LabRetriever()
        )

        self.nlu = (
            nlu
            if nlu is not None
            else HybridNLU(
                retriever=self.retriever,
                use_llm=use_llm
            )
        )

        self.appointment_validator = (
            appointment_validator
            if appointment_validator is not None
            else AppointmentValidator()
        )

    # ======================================
    # 2. STANDARD RESPONSE FORMAT
    # ======================================

    @staticmethod
    def build_result(
        status,
        start_time,
        nlu_result=None,
        test_resolution=None,
        appointment_validation=None,
        requires_clarification=False,
        clarification_reasons=None,
        error_type=None,
        message=None
    ):

        latency_ms = (
            time.perf_counter() - start_time
        ) * 1000

        return {

            "status": status,

            "nlu": nlu_result,

            "test_resolution": test_resolution,

            "appointment_validation": (
                appointment_validation
            ),

            "requires_clarification": (
                requires_clarification
            ),

            "clarification_reasons": (
                clarification_reasons
                if clarification_reasons is not None
                else []
            ),

            "latency_ms": round(latency_ms, 4),

            "error_type": error_type,

            "message": message
        }

    # ======================================
    # 3. RESOLVE LABORATORY TESTS
    # ======================================

    def resolve_tests(self, test_mentions):

        # No test was provided in this turn.

        if not test_mentions:

            return {
                "status": "missing",
                "test_mentions": [],
                "selected_test": None,
                "candidates": [],
                "requires_confirmation": False
            }

        retrieval_results = []

        # Retrieve each positively mentioned test.

        for mention in test_mentions:

            result = (
                self.retriever.retrieve_instructions(
                    mention
                )
            )

            retrieval_results.append(result)

        # ----------------------------------
        # Single test mention
        # ----------------------------------

        if len(retrieval_results) == 1:

            result = retrieval_results[0]

            if result["status"] == "success":

                return {
                    "status": "resolved",
                    "test_mentions": test_mentions,
                    "selected_test": result,
                    "candidates": [],
                    "requires_confirmation": (
                        result.get(
                            "requires_confirmation",
                            False
                        )
                    )
                }

            return {
                "status": result["status"],
                "test_mentions": test_mentions,
                "selected_test": None,
                "candidates": result.get(
                    "candidates",
                    []
                ),
                "requires_confirmation": True
            }

        # ----------------------------------
        # Multiple test mentions
        # ----------------------------------

        candidates = {}

        all_resolved = True

        requires_confirmation = False

        for result in retrieval_results:

            if result["status"] == "success":

                test_id = result["test_id"]

                candidates[test_id] = {
                    "test_id": test_id,
                    "test_name": result["test_name"]
                }

                if result.get(
                    "requires_confirmation",
                    False
                ):

                    requires_confirmation = True

            else:

                all_resolved = False

                for candidate in result.get(
                    "candidates",
                    []
                ):

                    candidates[
                        candidate["test_id"]
                    ] = candidate

        # Different aliases may refer to the
        # same laboratory test.
        #
        # Example: CBC and Complete Blood Count.

        if all_resolved and len(candidates) == 1:

            return {
                "status": "resolved",
                "test_mentions": test_mentions,
                "selected_test": retrieval_results[0],
                "candidates": [],
                "requires_confirmation": (
                    requires_confirmation
                )
            }

        # Our current system handles one
        # laboratory test per appointment.

        return {
            "status": "ambiguous",
            "test_mentions": test_mentions,
            "selected_test": None,
            "candidates": list(candidates.values()),
            "requires_confirmation": True
        }

    # ======================================
    # 4. IDENTIFY CLARIFICATION REQUIREMENTS
    # ======================================

    @staticmethod
    def identify_clarifications(
        test_resolution,
        appointment_validation
    ):

        reasons = []

        if test_resolution is not None:

            status = test_resolution["status"]

            if status == "ambiguous":

                reasons.append("ambiguous_test")

            elif status == "not_found":

                reasons.append("unsupported_test")

            elif status == "invalid_input":

                reasons.append("invalid_test")

            elif (
                status == "resolved"
                and test_resolution[
                    "requires_confirmation"
                ]
            ):

                reasons.append(
                    "test_confirmation_required"
                )

        if appointment_validation is not None:

            for field in appointment_validation[
                "invalid_fields"
            ]:

                reasons.append(
                    f"invalid_{field}"
                )

            for field in appointment_validation[
                "ambiguous_fields"
            ]:

                reasons.append(
                    f"ambiguous_{field}"
                )

        return reasons

    # ======================================
    # 5. MAIN UNDERSTANDING METHOD
    # ======================================

    def understand(
        self,
        message,
        reference_datetime=None
    ):

        start_time = time.perf_counter()

        # Step 1: Extract intent and entities.

        nlu_result = self.nlu.understand(
            message
        )

        # Step 2: Handle NLU failure.

        if nlu_result["status"] != "success":

            return self.build_result(
                status="failed",
                start_time=start_time,
                nlu_result=nlu_result,
                requires_clarification=True,
                clarification_reasons=[
                    nlu_result.get("error_type")
                    or "nlu_failure"
                ],
                error_type=nlu_result.get(
                    "error_type"
                ),
                message=nlu_result.get(
                    "message"
                )
            )

        extraction = nlu_result["data"]

        intent = extraction["intent"]

        # Step 3: Handle conversational intents
        # that should not initiate retrieval
        # or appointment validation.

        if intent in self.NON_APPOINTMENT_INTENTS:

            return self.build_result(
                status="success",
                start_time=start_time,
                nlu_result=nlu_result,
                requires_clarification=(
                    intent == "unknown"
                ),
                clarification_reasons=(
                    ["unknown_intent"]
                    if intent == "unknown"
                    else []
                ),
                message="Conversational intent processed."
            )

        # Step 4: Resolve positive test mentions.
        # Negated tests are not retrieved.

        test_resolution = self.resolve_tests(
            extraction["test_mentions"]
        )

        # Step 5: Validate appointment expressions
        # only when provided in the current turn.

        appointment_validation = None

        date_expression = extraction[
            "date_expression"
        ]

        time_expression = extraction[
            "time_expression"
        ]

        if (
            date_expression is not None
            or time_expression is not None
        ):

            appointment_validation = (
                self.appointment_validator.validate(
                    date_expression=date_expression,
                    time_expression=time_expression,
                    reference_datetime=reference_datetime
                )
            )

        # Step 6: Identify explicit clarification
        # requirements.

        reasons = self.identify_clarifications(
            test_resolution,
            appointment_validation
        )

        # Step 7: Return unified structured output.

        return self.build_result(
            status="success",
            start_time=start_time,
            nlu_result=nlu_result,
            test_resolution=test_resolution,
            appointment_validation=(
                appointment_validation
            ),
            requires_clarification=bool(reasons),
            clarification_reasons=reasons,
            message="Understanding pipeline completed."
        )
