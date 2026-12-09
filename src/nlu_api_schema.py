
from pydantic import ConfigDict

from src.nlu_schema import NLUExtraction


class NLUExtractionAPISchema(NLUExtraction):
    """
    Gemini-compatible structured output schema.

    Inherits all fields, enums and descriptions
    from the original NLU extraction schema.

    Removes the unsupported additionalProperties
    constraint from the generated API schema.
    """

    model_config = ConfigDict(
        extra="ignore",
        strict=False
    )
