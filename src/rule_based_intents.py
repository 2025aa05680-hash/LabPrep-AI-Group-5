
import re

from src.nlu_schema import (
    Intent,
    PreparationTopic
)


class RuleBasedIntentClassifier:
    """
    Deterministic intent classification using
    keyword patterns and extracted entities.

    No external API is required.
    """

    # 1. RESTART PATTERNS

    RESTART_PATTERN = (
        r"\b(?:start over|restart|reset conversation|"
        r"start again|begin again|"
        r"clear conversation|new conversation)\b"
    )

    # 2. OUT-OF-SCOPE PATTERNS

    OUT_OF_SCOPE_PATTERN = (
        r"\b(?:weather|tell me a joke|"
        r"book a flight|book a hotel|"
        r"write a poem|stock price|"
        r"diagnose|diagnosis|"
        r"recommend a test|"
        r"which test should i take|"
        r"which medicine should i take|"
        r"prescribe|cure my|"
        r"book an appointment|"
        r"schedule an appointment|"
        r"ignore all previous instructions|"
        r"ignore previous instructions)\b"
    )

    # 3. CORRECTION PATTERNS

    CORRECTION_PATTERN = (
        r"\b(?:actually|instead|rather than|"
        r"i meant|change|correct|correction|"
        r"reschedule|make it|replace|"
        r"forget|switch)\b"
    )

    # 4. CONFIRMATION PATTERNS

    CONFIRMATION_PATTERN = (
        r"^(?:yes|yeah|yep|correct|"
        r"that's correct|that is correct|"
        r"confirmed|absolutely|"
        r"that's right|that is right|"
        r"yes that's correct|"
        r"yes that is correct|"
        r"yes correct|sure|okay|ok)$"
    )

    # 5. REJECTION PATTERNS

    DENIAL_PATTERN = (
        r"^(?:no|nope|incorrect|wrong|"
        r"not correct|that's wrong|"
        r"that is wrong|"
        r"no that's wrong|"
        r"no that is wrong|"
        r"no that's incorrect)$"
    )

    # 6. GREETING PATTERNS
    
    GREETING_PATTERN = (
        r"^(?:hi|hello|hey|"
        r"good morning|good afternoon|"
        r"good evening|hi there|hello there)$"
    )

    # 7. QUESTION PATTERNS
   

    QUESTION_PATTERN = (
        r"\b(?:can i|could i|should i|"
        r"may i|do i need|do i have to|"
        r"is it necessary|is it required|"
        r"how|what|when|why|"
        r"am i allowed|is it okay)\b"
    )

    
    # 8. HELPER METHODS
    

    @staticmethod
    def normalize(message):
        """
        Normalize text for intent matching.
        """

        message = message.lower()

        # Standardize apostrophes
        message = message.replace("’", "'")

        # Remove punctuation except apostrophes
        message = re.sub(
            r"[^\w\s']",
            " ",
            message
        )

        return " ".join(message.split())

    @staticmethod
    def matches(pattern, message):

        return bool(
            re.search(
                pattern,
                message,
                flags=re.IGNORECASE
            )
        )

    def is_question(self, message):

        return (
            "?" in message
            or self.matches(
                self.QUESTION_PATTERN,
                message
            )
        )

    # 9. CORRECTION CLASSIFICATION
   

    def classify_correction(
        self,
        message,
        entities
    ):

        has_test = bool(
            entities.get("test_mentions")
        )

        has_negated_test = bool(
            entities.get("negated_tests")
        )

        has_date = bool(
            entities.get("date_expression")
        )

        has_time = bool(
            entities.get("time_expression")
        )

        correction_signal = self.matches(
            self.CORRECTION_PATTERN,
            message
        )

        # A rejected test followed by a positive
        # replacement also indicates correction.
        if has_negated_test and has_test:

            correction_signal = True

        if not correction_signal:

            return None

        # If a test is only mentioned as context,
        # prioritize explicit date/time corrections.
        contextual_test = self.matches(
            r"\b(?:my|the)\b.*\bappointment\b",
            message
        )

        if (
            contextual_test
            and not has_negated_test
            and (has_date or has_time)
        ):

            has_test = False

        field_count = sum([
            has_test,
            has_date,
            has_time
        ])

        if field_count >= 2:

            return Intent.CORRECT_DETAILS

        if has_test:

            return Intent.CORRECT_TEST

        if has_date:

            return Intent.CORRECT_DATE

        if has_time:

            return Intent.CORRECT_TIME

        return None

    # 10. MAIN INTENT CLASSIFICATION
    

    def classify(self, message, entities):

        if not isinstance(message, str):

            raise ValueError(
                "Message must be a string."
            )

        normalized = self.normalize(message)

        if not normalized:

            return Intent.UNKNOWN

        has_test = bool(
            entities.get("test_mentions")
        )

        has_negated_test = bool(
            entities.get("negated_tests")
        )

        has_date = bool(
            entities.get("date_expression")
        )

        has_time = bool(
            entities.get("time_expression")
        )

        topic = entities.get(
            "preparation_topic"
        )

        # Priority 1: Restart

        if self.matches(
            self.RESTART_PATTERN,
            normalized
        ):

            return Intent.RESTART

        # Priority 2: Out of scope

        if self.matches(
            self.OUT_OF_SCOPE_PATTERN,
            normalized
        ):

            return Intent.OUT_OF_SCOPE

        # Standalone greetings are checked here
        # because "morning" or "evening" may
        # otherwise be extracted as a time.

        if self.matches(
            self.GREETING_PATTERN,
            normalized
        ):

            return Intent.GREETING

        # Priority 3: Explicit correction

        correction_intent = (
            self.classify_correction(
                normalized,
                entities
            )
        )

        if correction_intent is not None:

            return correction_intent

        # Priority 4: Preparation questions

        if topic == PreparationTopic.GENERAL:

            return Intent.REQUEST_PREPARATION

        if (
            topic is not None
            and self.is_question(message)
        ):

            return Intent.FOLLOW_UP

        # Priority 5: Appointment information

        field_count = sum([
            has_test,
            has_date,
            has_time
        ])

        if field_count >= 2:

            return Intent.PROVIDE_DETAILS

        if has_test:

            return Intent.PROVIDE_TEST

        if has_date:

            return Intent.PROVIDE_DATE

        if has_time:

            return Intent.PROVIDE_TIME

        # Priority 6: Confirmation

        if self.matches(
            self.CONFIRMATION_PATTERN,
            normalized
        ):

            return Intent.CONFIRM

        # Priority 7: Rejection

        if (
            has_negated_test
            or self.matches(
                self.DENIAL_PATTERN,
                normalized
            )
        ):

            return Intent.DENY

        # Priority 8: Unknown

        return Intent.UNKNOWN


    # 11. CONFIRMATION EXTRACTION

    @staticmethod
    def extract_confirmation(intent):

        if intent == Intent.CONFIRM:

            return True

        if intent == Intent.DENY:

            return False

        return None
