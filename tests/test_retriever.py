
import pytest

from src.retriever import LabRetriever


@pytest.fixture(scope="module")
def retriever():
    """
    Initialize the retrieval engine once
    for all tests in this module.
    """
    return LabRetriever()


# TC-R01: Knowledge base loading
def test_knowledge_base_loading(retriever):

    assert len(retriever.tests) == 12

    assert retriever.knowledge_base["version"] == "1.0"


# TC-R02: Text normalization
def test_text_normalization(retriever):

    result = retriever.normalize_text(
        "  CBC TEST!!!  "
    )

    assert result == "cbc test"


# TC-R03: Exact abbreviation matching
def test_exact_alias_matching(retriever):

    result = retriever.retrieve_instructions("CBC")

    assert result["status"] == "success"
    assert result["test_id"] == "LAB001"
    assert result["retrieval_method"] == "exact_alias"
    assert result["similarity_score"] == 1.0


# TC-R04: Natural language query
def test_natural_language_query(retriever):

    result = retriever.retrieve_instructions(
        "I have a fasting blood sugar test tomorrow"
    )

    assert result["status"] == "success"
    assert result["test_id"] == "LAB002"


# TC-R05: Typo-tolerant retrieval
def test_typo_handling(retriever):

    result = retriever.retrieve_instructions(
        "lipd profile"
    )

    assert result["status"] == "success"
    assert result["test_id"] == "LAB004"
    assert result["retrieval_method"] == "tfidf_cosine"
    assert result["requires_confirmation"] is True


# TC-R06: Multiple laboratory tests
def test_ambiguous_query(retriever):

    result = retriever.retrieve_instructions(
        "CBC and lipid profile"
    )

    assert result["status"] == "ambiguous"

    candidate_ids = {
        candidate["test_id"]
        for candidate in result["candidates"]
    }

    assert candidate_ids == {"LAB001", "LAB004"}


# TC-R07: Unsupported laboratory test
def test_unsupported_query(retriever):

    result = retriever.retrieve_instructions(
        "MRI scan"
    )

    assert result["status"] == "not_found"


# TC-R08: Empty input
def test_empty_input(retriever):

    result = retriever.retrieve_instructions("")

    assert result["status"] == "invalid_input"


# TC-R09: Invalid input type
def test_invalid_input_type(retriever):

    result = retriever.retrieve_instructions(None)

    assert result["status"] == "invalid_input"


# TC-R10: Citation accuracy
def test_source_citation(retriever):

    citation = retriever.get_source_citation("LAB002")

    assert citation == (
        "Mock Laboratory Preparation Guide v1.0, "
        "Section LAB002"
    )


# TC-R11: Document retrieval by ID
def test_document_lookup(retriever):

    document = retriever.get_test_by_id("LAB004")

    assert document["test_name"] == "Lipid Profile"
    assert document["fasting_required"] is True
    assert document["fasting_hours"] == 12


# TC-R12: Unknown document ID
def test_unknown_document_id(retriever):

    assert retriever.get_test_by_id("LAB999") is None


# TC-R13: Supported test list
def test_supported_tests(retriever):

    supported_tests = retriever.get_supported_tests()

    assert len(supported_tests) == 12
    assert "Complete Blood Count" in supported_tests


# TC-R14: Missing knowledge base
def test_missing_knowledge_base(tmp_path):

    missing_file = tmp_path / "missing_guide.json"

    with pytest.raises(FileNotFoundError):

        LabRetriever(guide_path=missing_file)


# TC-R15: Word boundary matching
def test_word_boundary_matching(retriever):

    matches = retriever.find_exact_matches(
        "abcCBCxyz"
    )

    assert matches == []


# EXTENDED EDGE-CASE AND NEGATIVE TESTING
import json


# TC-R16: Whitespace-only input
def test_whitespace_input(retriever):

    result = retriever.retrieve_instructions("   ")

    assert result["status"] == "invalid_input"


# TC-R17: Special characters only
def test_special_characters(retriever):

    result = retriever.retrieve_instructions("!!!@@@")

    assert result["status"] == "invalid_input"


# TC-R18: Case-insensitive matching
def test_case_insensitive_matching(retriever):

    result = retriever.retrieve_instructions("cBc")

    assert result["status"] == "success"
    assert result["test_id"] == "LAB001"


# TC-R19: Generic and ambiguous test request
def test_generic_blood_test(retriever):

    result = retriever.retrieve_instructions(
        "blood test"
    )

    assert result["status"] in {
        "ambiguous",
        "not_found"
    }, f"Unexpected retrieval result: {result}"


# TC-R20: Negation and correction
def test_negation_and_correction(retriever):

    result = retriever.retrieve_instructions(
        "Not CBC, I need lipid profile"
    )

    # The retrieval module does not interpret negation.
    # It should detect both tests instead of selecting
    # one without sufficient contextual information.

    assert result["status"] == "ambiguous"

    candidate_ids = {
        candidate["test_id"]
        for candidate in result["candidates"]
    }

    assert candidate_ids == {"LAB001", "LAB004"}


# TC-R21: Unrelated user query
def test_unrelated_query(retriever):

    result = retriever.retrieve_instructions(
        "What is the weather today?"
    )

    assert result["status"] == "not_found"


# TC-R22: Numeric input
def test_numeric_input(retriever):

    result = retriever.retrieve_instructions(12345)

    assert result["status"] == "invalid_input"


# TC-R23: Very long irrelevant input
def test_long_irrelevant_input(retriever):

    query = "xyz " * 1000

    result = retriever.retrieve_instructions(query)

    assert result["status"] == "not_found"


# TC-R24: Direct test ID lookup
def test_direct_test_id_lookup(retriever):

    document = retriever.get_test_by_id("LAB001")

    assert document is not None

    assert document["test_name"] == (
        "Complete Blood Count"
    )


# Helper function for testing invalid knowledge bases
def create_temporary_guide(
    retriever,
    tmp_path,
    modification
):

    # Create an independent copy of the original guide
    guide = json.loads(
        json.dumps(retriever.knowledge_base)
    )

    modification(guide)

    guide_path = tmp_path / "temporary_guide.json"

    with open(
        guide_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(guide, file, indent=4)

    return guide_path


# TC-R25: Duplicate test IDs
def test_duplicate_test_ids(retriever, tmp_path):

    def modify(guide):

        guide["tests"][1]["test_id"] = (
            guide["tests"][0]["test_id"]
        )

    guide_path = create_temporary_guide(
        retriever,
        tmp_path,
        modify
    )

    with pytest.raises(
        ValueError,
        match="Duplicate test ID"
    ):

        LabRetriever(guide_path=guide_path)


# TC-R26: Negative fasting duration
def test_negative_fasting_duration(
    retriever,
    tmp_path
):

    def modify(guide):

        guide["tests"][0]["fasting_hours"] = -5

    guide_path = create_temporary_guide(
        retriever,
        tmp_path,
        modify
    )

    with pytest.raises(
        ValueError,
        match="Fasting hours cannot be negative"
    ):

        LabRetriever(guide_path=guide_path)


# TC-R27: Conflicting aliases
def test_conflicting_aliases(
    retriever,
    tmp_path
):

    def modify(guide):

        guide["tests"][1]["aliases"].append("CBC")

    guide_path = create_temporary_guide(
        retriever,
        tmp_path,
        modify
    )

    with pytest.raises(
        ValueError,
        match="Conflicting alias"
    ):

        LabRetriever(guide_path=guide_path)


# TC-R28: Missing mandatory document field
def test_missing_document_field(
    retriever,
    tmp_path
):

    def modify(guide):

        del guide["tests"][0]["test_name"]

    guide_path = create_temporary_guide(
        retriever,
        tmp_path,
        modify
    )

    with pytest.raises(
        ValueError,
        match="Missing test fields"
    ):

        LabRetriever(guide_path=guide_path)


# TC-R29: Inconsistent fasting protocol
def test_inconsistent_fasting_protocol(
    retriever,
    tmp_path
):

    def modify(guide):

        guide["tests"][0]["fasting_required"] = False

        guide["tests"][0]["fasting_hours"] = 8

    guide_path = create_temporary_guide(
        retriever,
        tmp_path,
        modify
    )

    with pytest.raises(
        ValueError,
        match="Inconsistent fasting protocol"
    ):

        LabRetriever(guide_path=guide_path)


# TC-R30: Empty knowledge base
def test_empty_knowledge_base(
    retriever,
    tmp_path
):

    def modify(guide):

        guide["tests"] = []

    guide_path = create_temporary_guide(
        retriever,
        tmp_path,
        modify
    )

    with pytest.raises(
        ValueError,
        match="Knowledge base contains no tests"
    ):

        LabRetriever(guide_path=guide_path)


# TC-R31: Invalid similarity threshold
@pytest.mark.parametrize(
    "threshold",
    [-0.1, 1.1]
)
def test_invalid_similarity_threshold(threshold):

    with pytest.raises(
        ValueError,
        match="Threshold must be between 0 and 1"
    ):

        LabRetriever(
            similarity_threshold=threshold
        )


# TC-R32: Malformed JSON file
def test_malformed_json(tmp_path):

    guide_path = tmp_path / "malformed.json"

    guide_path.write_text(
        '{"tests": [',
        encoding="utf-8"
    )

    with pytest.raises(json.JSONDecodeError):

        LabRetriever(guide_path=guide_path)


# DEFECT RESOLUTION AND REGRESSION TESTS
# TC-R33: Generic glucose test
def test_generic_glucose_test(retriever):

    result = retriever.retrieve_instructions(
        "glucose test"
    )

    assert result["status"] == "ambiguous"

    candidate_ids = {
        candidate["test_id"]
        for candidate in result["candidates"]
    }

    assert candidate_ids == {
        "LAB002",
        "LAB012"
    }


# TC-R34: Generic vitamin test
def test_generic_vitamin_test(retriever):

    result = retriever.retrieve_instructions(
        "vitamin test"
    )

    assert result["status"] == "ambiguous"

    candidate_ids = {
        candidate["test_id"]
        for candidate in result["candidates"]
    }

    assert candidate_ids == {
        "LAB008",
        "LAB009"
    }


# TC-R35: Direct test ID retrieval
def test_direct_id_retrieval(retriever):

    result = retriever.retrieve_instructions(
        "LAB001"
    )

    assert result["status"] == "success"
    assert result["test_id"] == "LAB001"

    assert (
        result["retrieval_method"]
        == "direct_id"
    )

    assert result["requires_confirmation"] is False


# TC-R36: Case-insensitive direct ID
def test_lowercase_direct_id(retriever):

    result = retriever.retrieve_instructions(
        "lab004"
    )

    assert result["status"] == "success"
    assert result["test_id"] == "LAB004"


# TC-R37: Generic natural-language request
def test_generic_natural_language_request(retriever):

    result = retriever.retrieve_instructions(
        "I need a blood test"
    )

    assert result["status"] == "ambiguous"


# TC-R38: Specific test should not become ambiguous
def test_specific_vitamin_test(retriever):

    result = retriever.retrieve_instructions(
        "Vitamin B12 test"
    )

    assert result["status"] == "success"
    assert result["test_id"] == "LAB009"


# TC-R39: Typo with appointment information
def test_typo_with_appointment_details(retriever):

    result = retriever.retrieve_instructions(
        "lipd profile tomorrow at 9 AM"
    )

    assert result["status"] == "success"
    assert result["test_id"] == "LAB004"

    assert result["requires_confirmation"] is True


# TC-R40: Generic profile request
def test_generic_profile_request(retriever):

    result = retriever.retrieve_instructions(
        "profile"
    )

    assert result["status"] == "ambiguous"

    assert len(result["candidates"]) == 4


# TC-R41: Generic laboratory test request
def test_generic_lab_test(retriever):

    result = retriever.retrieve_instructions(
        "lab test"
    )

    assert result["status"] == "ambiguous"

    assert len(result["candidates"]) == 12
