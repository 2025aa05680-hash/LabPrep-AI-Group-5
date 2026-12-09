
import re

from src.retriever import LabRetriever
from src.nlu_schema import PreparationTopic


class RuleBasedEntityExtractor:
    """
    Offline entity extraction using regular
    expressions and laboratory test aliases.

    No external API is required.
    """

    # ======================================
    # 1. DATE PATTERNS
    # ======================================

    DATE_PATTERNS = [

        # Relative dates
        r"\b(?:day after tomorrow|tomorrow|today|yesterday)\b",

        # Weekdays with relative modifiers
        r"\b(?:next|this|last)\s+"
        r"(?:monday|tuesday|wednesday|thursday|"
        r"friday|saturday|sunday)\b",

        # Numeric dates: 15/12/2026 or 15-12-2026
        r"\b\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}\b",

        # ISO date: 2026-12-15
        r"\b\d{4}-\d{2}-\d{2}\b",

        # Dates such as 15 December
        r"\b\d{1,2}(?:st|nd|rd|th)?\s+"
        r"(?:january|february|march|april|may|"
        r"june|july|august|september|october|"
        r"november|december)"
        r"(?:\s+\d{4})?\b",

        # Dates such as December 15
        r"\b(?:january|february|march|april|may|"
        r"june|july|august|september|october|"
        r"november|december)\s+"
        r"\d{1,2}(?:st|nd|rd|th)?"
        r"(?:,?\s+\d{4})?\b",

        # Individual weekdays
        r"\b(?:monday|tuesday|wednesday|"
        r"thursday|friday|saturday|sunday)\b"
    ]

    # ======================================
    # 2. TIME PATTERNS
    # ======================================

    TIME_PATTERNS = [

        # 9 AM, 9:30 PM, 9 a.m.
        r"\b\d{1,2}(?::\d{2})?\s*"
        r"(?:a\.?m\.?|p\.?m\.?)(?!\w)",

        # 24-hour time
        r"\b\d{1,2}:\d{2}\b",

        # Named times
        r"\b(?:noon|midnight)\b",

        # Ambiguous time: at 9
        r"\bat\s+(\d{1,2})\b",

        # Imprecise time expressions
        r"\b(?:morning|afternoon|evening|night)\b"
    ]

    # ======================================
    # 3. PREPARATION TOPICS
    # ======================================

    TOPIC_PATTERNS = {

        PreparationTopic.FASTING:
            r"\b(?:fast|fasting|empty stomach)\b",

        PreparationTopic.WATER:
            r"\b(?:water|hydration)\b",

        PreparationTopic.MEDICATION:
            r"\b(?:medicine|medicines|medication|"
            r"medications|tablet|tablets)\b",

        PreparationTopic.FOOD:
            r"\b(?:eat|eating|food|meal|breakfast|"
            r"lunch|dinner)\b",

        PreparationTopic.EXERCISE:
            r"\b(?:exercise|workout|gym|running)\b",

        PreparationTopic.ALCOHOL:
            r"\b(?:alcohol|beer|wine|liquor)\b",

        PreparationTopic.SMOKING:
            r"\b(?:smoke|smoking|cigarette)\b",

        PreparationTopic.SAMPLE_TYPE:
            r"\b(?:sample type|blood sample|"
            r"urine sample|specimen)\b",

        PreparationTopic.PRECAUTIONS:
            r"\b(?:precaution|precautions|"
            r"avoid|restrictions)\b"
    }

    # ======================================
    # 4. NEGATION PATTERNS
    # ======================================

    NEGATION_PATTERN = (
        r"\b(?:not|no|forget|cancel|exclude|"
        r"don't want|do not want|"
        r"don't need|do not need|"
        r"instead of|rather than|except)\b"
    )

    # Generic test expressions
    GENERIC_TESTS = [

        "blood test",
        "glucose test",
        "sugar test",
        "vitamin test",
        "vitamin level",
        "function test",
        "lab test",
        "laboratory test"
    ]

    def __init__(self, retriever=None):

        self.retriever = (
            retriever
            if retriever is not None
            else LabRetriever()
        )

        self.test_aliases = (
            self.build_alias_catalog()
        )

    # ======================================
    # 5. BUILD TEST ALIAS CATALOG
    # ======================================

    def build_alias_catalog(self):
        """
        Read test names and aliases from the
        existing Member 1 knowledge base.
        """

        aliases = set()

        for test in self.retriever.tests:

            aliases.add(test["test_name"])

            aliases.update(test["aliases"])

        aliases.update(self.GENERIC_TESTS)

        # Longest expressions first to avoid
        # matching partial aliases unnecessarily.
        return sorted(
            aliases,
            key=lambda value: (
                -len(value),
                value.lower()
            )
        )

    # ======================================
    # 6. FIND TEST MENTIONS
    # ======================================

    def find_test_mentions(self, message):

        matches = []

        for alias in self.test_aliases:

            pattern = (
                r"(?<!\w)"
                + re.escape(alias)
                + r"(?!\w)"
            )

            for match in re.finditer(
                pattern,
                message,
                flags=re.IGNORECASE
            ):

                start, end = match.span()

                # Ignore overlapping matches.
                overlaps = any(
                    start < existing["end"]
                    and end > existing["start"]
                    for existing in matches
                )

                if overlaps:
                    continue

                matches.append({
                    "text": match.group(),
                    "start": start,
                    "end": end
                })

        return sorted(
            matches,
            key=lambda item: item["start"]
        )

    # ======================================
    # 7. DETECT NEGATED TESTS
    # ======================================

    def is_negated(
        self,
        message,
        start,
        previous_end=0
    ):

        # Examine text before the test mention.
        prefix = message[previous_end:start]

        # Reset negation at clear clause boundaries.
        clauses = re.split(
            r"[,;.!?]|\b(?:but|however|actually|"
            r"instead|i need|i want|i meant)\b",
            prefix,
            flags=re.IGNORECASE
        )

        # Preserve "instead of" as a negation cue.
        if re.search(
            r"\binstead of\s+(?:the\s+)?$",
            prefix,
            flags=re.IGNORECASE
        ):
            return True

        local_context = clauses[-1]

        return bool(
            re.search(
                self.NEGATION_PATTERN,
                local_context,
                flags=re.IGNORECASE
            )
        )

    # ======================================
    # 8. EXTRACT POSITIVE AND NEGATED TESTS
    # ======================================

    def extract_tests(self, message):

        positive_tests = []
        negated_tests = []

        mentions = self.find_test_mentions(
            message
        )

        previous_end = 0

        for mention in mentions:

            negated = self.is_negated(
                message,
                mention["start"],
                previous_end
            )

            target = (
                negated_tests
                if negated
                else positive_tests
            )

            # Remove case-insensitive duplicates.
            if mention["text"].lower() not in [
                item.lower() for item in target
            ]:

                target.append(mention["text"])

            previous_end = mention["end"]

        return positive_tests, negated_tests

    # ======================================
    # 9. EXTRACT APPOINTMENT DATE
    # ======================================

    def extract_date(self, message):

        for pattern in self.DATE_PATTERNS:

            match = re.search(
                pattern,
                message,
                flags=re.IGNORECASE
            )

            if match:

                return match.group()

        return None

    # ======================================
    # 10. EXTRACT APPOINTMENT TIME
    # ======================================

    def extract_time(self, message):

        for pattern in self.TIME_PATTERNS:

            match = re.search(
                pattern,
                message,
                flags=re.IGNORECASE
            )

            if match:

                # For "at 9", return only "9".
                if match.lastindex:

                    return match.group(1)

                return match.group().strip()

        return None

    # ======================================
    # 11. EXTRACT PREPARATION TOPIC
    # ======================================

    def extract_preparation_topic(
        self,
        message
    ):

        for topic, pattern in (
            self.TOPIC_PATTERNS.items()
        ):

            if re.search(
                pattern,
                message,
                flags=re.IGNORECASE
            ):

                return topic

        if re.search(
            r"\b(?:prepare|preparation|"
            r"instructions)\b",
            message,
            flags=re.IGNORECASE
        ):

            return PreparationTopic.GENERAL

        return None

    # ======================================
    # 12. COMPLETE ENTITY EXTRACTION
    # ======================================

    def extract(self, message):

        if not isinstance(message, str):

            raise ValueError(
                "Message must be a string."
            )

        positive, negated = self.extract_tests(
            message
        )

        return {

            "test_mentions": positive,

            "negated_tests": negated,

            "date_expression":
                self.extract_date(message),

            "time_expression":
                self.extract_time(message),

            "preparation_topic":
                self.extract_preparation_topic(
                    message
                )
        }
