
import re


class TestEntityRecovery:
    """
    Recover potential laboratory test expressions
    when exact alias extraction fails.

    Uses Member 1's existing retrieval engine.
    """

    REQUEST_PATTERNS = [

        r"^(?:i need|i want|i have|"
        r"i am having|i am scheduled for|"
        r"i have to get|i would like)\s+",

        r"^(?:my doctor requested|"
        r"my doctor recommended)\s+"
    ]

    NEGATION_PATTERN = (
        r"\b(?:not|never|cancel|forget|"
        r"don't|do not|instead|rather than|"
        r"except|neither|nor)\b"
    )

    def __init__(self, retriever):

        self.retriever = retriever

    def extract_candidate(
        self,
        message,
        entities
    ):

        # Avoid guessing when known tests
        # have already been extracted.

        if (
            entities.get("test_mentions")
            or entities.get("negated_tests")
        ):

            return None

        # Complex negation requires clarification.

        if re.search(
            self.NEGATION_PATTERN,
            message,
            flags=re.IGNORECASE
        ):

            return None

        candidate = message.strip()

        request_detected = False

        # Remove a recognized request prefix.

        for pattern in self.REQUEST_PATTERNS:

            updated = re.sub(
                pattern,
                "",
                candidate,
                count=1,
                flags=re.IGNORECASE
            )

            if updated != candidate:

                candidate = updated

                request_detected = True

                break

        # Remove appointment expressions.

        for field in [
            "date_expression",
            "time_expression"
        ]:

            expression = entities.get(field)

            if expression:

                candidate = re.sub(
                    re.escape(expression),
                    "",
                    candidate,
                    flags=re.IGNORECASE
                )

        # Remove articles and dangling connectors.

        candidate = re.sub(
            r"^(?:a|an|the|my)\s+",
            "",
            candidate,
            flags=re.IGNORECASE
        )

        candidate = candidate.strip(" .,!?")

        candidate = re.sub(
            r"(?:\s+\b(?:on|at|for|in)\b)+$",
            "",
            candidate,
            flags=re.IGNORECASE
        ).strip()

        if not candidate:

            return None

        # Restrict recovery to short expressions.

        if len(candidate.split()) > 6:

            return None

        # Require an explicit request or a
        # laboratory-related keyword.

        domain_signal = re.search(
            r"\b(?:test|profile|panel|blood|"
            r"vitamin|vitmin|glucose|"
            r"count|function)\b",
            candidate,
            flags=re.IGNORECASE
        )

        if not request_detected and not domain_signal:

            return None

        # Ask Member 1's retriever whether
        # this is a plausible test expression.

        result = (
            self.retriever.retrieve_instructions(
                candidate
            )
        )

        if (
            result["status"] == "success"
            and result.get("retrieval_method")
            == "tfidf_cosine"
        ):

            # Return the original expression,
            # not the guessed canonical name.

            return candidate

        return None
