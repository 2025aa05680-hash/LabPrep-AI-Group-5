
import time

from pydantic import ValidationError
from src.entity_recovery import TestEntityRecovery

from src.nlu_schema import (
    Intent,
    NLUExtraction
)

from src.rule_based_entities import (
    RuleBasedEntityExtractor
)

from src.rule_based_intents import (
    RuleBasedIntentClassifier
)


class RuleBasedNLU:
    """
    Complete offline NLU engine.

    Combines:
    1. Rule-based entity extraction
    2. Rule-based intent classification
    3. Entity consistency checks
    4. Pydantic schema validation

    No external API is required.
    """

    MAX_MESSAGE_LENGTH = 2000

    def __init__(self, retriever=None):

        self.entity_extractor = (
            RuleBasedEntityExtractor(
                retriever=retriever
            )
        )

        self.intent_classifier = (
            RuleBasedIntentClassifier()
        )

        self.retriever = (
            self.entity_extractor.retriever
        )
        self.entity_recovery = TestEntityRecovery(
            self.retriever
        )

    # 1. STANDARD FAILURE RESPONSE
   

    @staticmethod
    def failure_result(
        error_type,
        message,
        latency_ms=0.0
    ):

        return {
            "status": "failed",
            "source": "rule_based",
            "data": None,
            "latency_ms": round(latency_ms, 4),
            "error_type": error_type,
            "message": message
        }

   
    # 2. IDENTIFY TEST CONFLICTS
   

    def get_test_identity(self, test_name):
        """
        Resolve exact aliases to their test ID.

        This allows CBC and Complete Blood Count
        to be recognized as the same test.
        """

        normalized = (
            self.retriever.normalize_text(
                test_name
            )
        )

        return self.retriever.alias_lookup.get(
            normalized,
            normalized
        )

    def has_conflicting_tests(self, entities):
        """
        Detect a test appearing in both positive
        and negated test mentions.
        """

        positive_ids = {
            self.get_test_identity(test)
            for test in entities["test_mentions"]
        }

        negated_ids = {
            self.get_test_identity(test)
            for test in entities["negated_tests"]
        }

        return bool(
            positive_ids.intersection(
                negated_ids
            )
        )

    # ======================================
    # 3. ENTITY CONSISTENCY CHECKS
    # ======================================

    def clean_entities(self, intent, entities):
        """
        Remove entities that are inconsistent
        with the classified intent.
        """

        cleaned = dict(entities)

        # These intents should not supply
        # appointment information.

        if intent in {
            Intent.GREETING,
            Intent.RESTART,
            Intent.OUT_OF_SCOPE,
            Intent.UNKNOWN,
            Intent.CONFIRM
        }:

            cleaned.update({
                "test_mentions": [],
                "negated_tests": [],
                "date_expression": None,
                "time_expression": None,
                "preparation_topic": None
            })

        # A rejected test must not be treated
        # as a positively requested test.

        elif intent == Intent.DENY:

            cleaned.update({
                "test_mentions": [],
                "date_expression": None,
                "time_expression": None,
                "preparation_topic": None
            })

        # Date corrections should not change
        # the existing laboratory test or time.

        elif intent == Intent.CORRECT_DATE:

            cleaned.update({
                "test_mentions": [],
                "negated_tests": [],
                "time_expression": None,
                "preparation_topic": None
            })

        # Time corrections should not change
        # the existing laboratory test or date.

        elif intent == Intent.CORRECT_TIME:

            cleaned.update({
                "test_mentions": [],
                "negated_tests": [],
                "date_expression": None,
                "preparation_topic": None
            })

        # Preparation topics should only be
        # retained for preparation requests.

        if intent not in {
            Intent.REQUEST_PREPARATION,
            Intent.FOLLOW_UP
        }:

            cleaned["preparation_topic"] = None

        return cleaned

    # ======================================
    # 4. MAIN NLU METHOD
    # ======================================

    def understand(self, message):
        """
        Convert a user message into validated
        structured NLU output.
        """

        start_time = time.perf_counter()

        # Validate input type and content.

        if not isinstance(message, str):

            return self.failure_result(
                "invalid_input",
                "Message must be a string."
            )

        if not message.strip():

            return self.failure_result(
                "invalid_input",
                "Message cannot be empty."
            )

        if len(message) > self.MAX_MESSAGE_LENGTH:

            return self.failure_result(
                "message_too_long",
                "Message exceeds the allowed length."
            )

        try:

            # Step 1: Extract entities.

            entities = (
                self.entity_extractor.extract(
                    message
                )
            )

            # Recover potential misspelled test expressions.

            recovered_test = (
                self.entity_recovery.extract_candidate(
                    message,
                        entities
                )
            )

            if recovered_test is not None:

                entities["test_mentions"] = [
                    recovered_test
               ]
    

            # Step 2: Classify intent.

            intent = (
                self.intent_classifier.classify(
                    message,
                    entities
                )
            )

            # Step 3: Detect contradictory tests.

            if intent not in {
                Intent.RESTART,
                Intent.OUT_OF_SCOPE
            }:

                if self.has_conflicting_tests(
                    entities
                ):

                    latency_ms = (
                        time.perf_counter()
                        - start_time
                    ) * 1000

                    return self.failure_result(
                        "conflicting_entities",
                        (
                            "The same test was both "
                            "requested and rejected. "
                            "Clarification is required."
                        ),
                        latency_ms
                    )

            # Step 4: Clean inconsistent entities.

            entities = self.clean_entities(
                intent,
                entities
            )

            # Step 5: Extract confirmation.

            confirmation = (
                self.intent_classifier
                .extract_confirmation(intent)
            )

            # Step 6: Validate the final output.

            extraction = NLUExtraction(
                intent=intent,
                confirmation=confirmation,
                **entities
            )

            latency_ms = (
                time.perf_counter() - start_time
            ) * 1000

            # Step 7: Return structured result.

            return {
                "status": "success",
                "source": "rule_based",
                "data": extraction.model_dump(
                    mode="json"
                ),
                "latency_ms": round(
                    latency_ms,
                    4
                ),
                "error_type": None,
                "message": (
                    "Rule-based extraction successful."
                )
            }

        except ValidationError:

            latency_ms = (
                time.perf_counter() - start_time
            ) * 1000

            return self.failure_result(
                "schema_validation_error",
                "Extracted data failed validation.",
                latency_ms
            )
