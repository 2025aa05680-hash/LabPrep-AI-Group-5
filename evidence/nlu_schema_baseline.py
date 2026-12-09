
from enum import Enum
from typing import Optional

from pydantic import (
    BaseModel,
    Field,
    ConfigDict
)


# ==========================================
# 1. SUPPORTED USER INTENTS
# ==========================================

class Intent(str, Enum):
    """
    Supported conversational intents.
    """

    PROVIDE_DETAILS = "provide_details"

    REQUEST_PREPARATION = "request_preparation"

    PROVIDE_TEST = "provide_test"

    PROVIDE_DATE = "provide_date"

    PROVIDE_TIME = "provide_time"

    CORRECT_TEST = "correct_test"

    CORRECT_DATE = "correct_date"

    CORRECT_TIME = "correct_time"

    CORRECT_DETAILS = "correct_details"

    CONFIRM = "confirm"

    DENY = "deny"

    FOLLOW_UP = "follow_up"

    GREETING = "greeting"

    RESTART = "restart"

    OUT_OF_SCOPE = "out_of_scope"

    UNKNOWN = "unknown"


# ==========================================
# 2. PREPARATION QUESTION CATEGORIES
# ==========================================

class PreparationTopic(str, Enum):
    """
    Supported preparation-related topics.
    """

    GENERAL = "general"

    FASTING = "fasting"

    WATER = "water"

    FOOD = "food"

    MEDICATION = "medication"

    EXERCISE = "exercise"

    ALCOHOL = "alcohol"

    SMOKING = "smoking"

    SAMPLE_TYPE = "sample_type"

    PRECAUTIONS = "precautions"

    OTHER = "other"


# ==========================================
# 3. RAW LLM EXTRACTION SCHEMA
# ==========================================

class NLUExtraction(BaseModel):
    """
    Structured information extracted
    directly from a user message.

    This schema does not perform retrieval,
    appointment validation or state updates.
    """

    model_config = ConfigDict(
        extra="forbid",
        strict=False
    )

    intent: Intent = Field(
        description=(
            "Primary conversational intent "
            "of the user message."
        )
    )

    test_mentions: list[str] = Field(
        default_factory=list,
        description=(
            "Laboratory tests positively requested "
            "by the user. Preserve the original "
            "test expressions."
        )
    )

    negated_tests: list[str] = Field(
        default_factory=list,
        description=(
            "Laboratory tests explicitly rejected "
            "or negated by the user."
        )
    )

    date_expression: Optional[str] = Field(
        default=None,
        description=(
            "Raw appointment date expression. "
            "Return null if absent. "
            "Do not calculate calendar dates."
        )
    )

    time_expression: Optional[str] = Field(
        default=None,
        description=(
            "Raw appointment time expression. "
            "Return null if absent."
        )
    )

    confirmation: Optional[bool] = Field(
        default=None,
        description=(
            "True for explicit confirmation, "
            "False for explicit rejection, "
            "null when neither is expressed."
        )
    )

    preparation_topic: Optional[
        PreparationTopic
    ] = Field(
        default=None,
        description=(
            "Preparation-related question category. "
            "Return null if not applicable."
        )
    )
