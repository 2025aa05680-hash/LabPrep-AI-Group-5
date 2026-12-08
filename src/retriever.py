
import json
import re
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# Default location of the laboratory knowledge base
DEFAULT_GUIDE_PATH = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "lab_guide.json"
)


class LabRetriever:
    """
    Hybrid retrieval engine for the Lab Test
    Preparation Assistant.

    Supports:
    - Exact alias matching
    - TF-IDF based document retrieval
    - Cosine similarity scoring
    - Confidence threshold filtering
    - Source citation generation
    """

    def __init__(
        self,
        guide_path=None,
        similarity_threshold=0.35
    ):
        self.guide_path = Path(
            guide_path or DEFAULT_GUIDE_PATH
        )

        if not 0 <= similarity_threshold <= 1:
            raise ValueError(
                "Threshold must be between 0 and 1."
            )

        self.similarity_threshold = similarity_threshold

        self.knowledge_base = self.load_knowledge_base()

        self.tests = self.knowledge_base["tests"]

        self.test_lookup = {
            test["test_id"]: test
            for test in self.tests
        }

        self.alias_lookup = self.build_alias_lookup()

        self.vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 4),
            lowercase=True
        )

        self.document_vectors = self.build_index()

    @staticmethod
    def normalize_text(text):
        """
        Convert text to lowercase, remove punctuation,
        and normalize whitespace.
        """

        text = str(text).lower().strip()

        text = re.sub(r"[^a-z0-9\s]", " ", text)

        text = re.sub(r"\s+", " ", text)

        return text.strip()

    def load_knowledge_base(self):
        """
        Load and validate the JSON laboratory guide.
        """

        if not self.guide_path.exists():
            raise FileNotFoundError(
                f"Lab guide not found: {self.guide_path}"
            )

        with open(
            self.guide_path,
            "r",
            encoding="utf-8"
        ) as file:
            data = json.load(file)

        required_guide_fields = {
            "guide_name",
            "version",
            "disclaimer",
            "tests"
        }

        if not required_guide_fields.issubset(data):
            raise ValueError(
                "Missing required guide fields."
            )

        if not isinstance(data["tests"], list):
            raise ValueError(
                "Tests must be stored as a list."
            )

        if not data["tests"]:
            raise ValueError(
                "Knowledge base contains no tests."
            )

        required_test_fields = {
            "test_id",
            "test_name",
            "aliases",
            "description",
            "sample_type",
            "fasting_required",
            "fasting_hours",
            "preparation_instructions",
            "precautions",
            "section"
        }

        seen_ids = set()

        for test in data["tests"]:

            missing = required_test_fields - set(test)

            if missing:
                raise ValueError(
                    f"Missing test fields: {missing}"
                )

            if test["test_id"] in seen_ids:
                raise ValueError(
                    f"Duplicate test ID: {test['test_id']}"
                )

            seen_ids.add(test["test_id"])

            if not isinstance(test["aliases"], list):
                raise ValueError(
                    "Aliases must be stored as a list."
                )

            hours = test["fasting_hours"]

            if not isinstance(hours, (int, float)):
                raise ValueError(
                    "Fasting hours must be numeric."
                )

            if hours < 0:
                raise ValueError(
                    "Fasting hours cannot be negative."
                )

            if test["fasting_required"] != (hours > 0):
                raise ValueError(
                    f"Inconsistent fasting protocol: "
                    f"{test['test_id']}"
                )

        return data

    def build_alias_lookup(self):
        """
        Map normalized test names and aliases
        to their corresponding test IDs.
        """

        alias_lookup = {}

        for test in self.tests:

            names = [
                test["test_name"],
                *test["aliases"]
            ]

            for name in names:

                normalized_name = self.normalize_text(name)

                if not normalized_name:
                    continue

                existing_id = alias_lookup.get(
                    normalized_name
                )

                if (
                    existing_id is not None
                    and existing_id != test["test_id"]
                ):
                    raise ValueError(
                        f"Conflicting alias: {name}"
                    )

                alias_lookup[normalized_name] = (
                    test["test_id"]
                )

        return alias_lookup

    def build_index(self):
        """
        Convert laboratory test names and aliases
        into TF-IDF document vectors.
        """

        documents = []

        for test in self.tests:

            document = " ".join([
                test["test_name"],
                *test["aliases"]
            ])

            documents.append(
                self.normalize_text(document)
            )

        return self.vectorizer.fit_transform(documents)

    def find_exact_matches(self, query):
        """
        Identify known aliases using word boundaries.

        Returns a list of matching test IDs.
        """

        normalized_query = self.normalize_text(query)

        matches = set()

        for alias, test_id in self.alias_lookup.items():

            pattern = (
                r"\b"
                + re.escape(alias)
                + r"\b"
            )

            if re.search(pattern, normalized_query):
                matches.add(test_id)

        return sorted(matches)

    def get_source_citation(self, test_id):
        """
        Generate a source citation for a test.
        """

        test = self.test_lookup.get(test_id)

        if test is None:
            raise KeyError(
                f"Unknown test ID: {test_id}"
            )

        guide_name = self.knowledge_base["guide_name"]
        version = self.knowledge_base["version"]
        section = test["section"]

        return (
            f"{guide_name} v{version}, "
            f"Section {section}"
        )

    def get_test_by_id(self, test_id):
        """
        Retrieve a laboratory document using its ID.
        """

        return self.test_lookup.get(test_id)

    def get_supported_tests(self):
        """
        Return all supported laboratory test names.
        """

        return [
            test["test_name"]
            for test in self.tests
        ]

    def _format_result(
        self,
        test_id,
        score,
        method
    ):
        """
        Return a standardized retrieval result.
        """

        test = self.get_test_by_id(test_id)

        return {
            "status": "success",
            "test_id": test_id,
            "test_name": test["test_name"],
            "similarity_score": round(float(score), 4),
            "retrieval_method": method,
            "requires_confirmation": (
                method not in {"exact_alias","direct_id"}
            ),
            "document": test,
            "citation": self.get_source_citation(test_id)
        }

    def detect_generic_query(self, query):
        """
        Detect underspecified laboratory test requests.

        Instead of selecting a test based only on
        textual similarity, return relevant candidates
        and request clarification.
        """

        normalized_query = self.normalize_text(query)

        # Remove common conversational phrases
        generic_query = re.sub(
            r"^(i have|i need|i want|i am having|"
            r"i am scheduled for|can you help me with)\s+",
            "",
            normalized_query
        )

        generic_query = re.sub(
            r"^(a|an|the|my)\s+",
            "",
            generic_query
        )

        generic_query = generic_query.strip()

        # Broad laboratory test categories
        generic_categories = {
            "blood test": [
                test["test_id"]
                for test in self.tests
                if test["sample_type"].lower() == "blood"
            ],

            "glucose test": [
                "LAB002",
                "LAB012"
            ],

            "sugar test": [
                "LAB002",
                "LAB003",
                "LAB012"
            ],

            "vitamin test": [
                "LAB008",
                "LAB009"
            ],

            "vitamin level": [
                "LAB008",
                "LAB009"
            ],

            "profile": [
                "LAB004",
                "LAB005",
                "LAB006",
                "LAB007"
            ],

            "function test": [
                "LAB005",
                "LAB006",
                "LAB007"
            ],

            "test": [
                test["test_id"]
                for test in self.tests
            ],

            "lab test": [
                test["test_id"]
                for test in self.tests
            ],

            "laboratory test": [
                test["test_id"]
                for test in self.tests
            ]
        }

        if generic_query not in generic_categories:
            return None

        candidate_ids = generic_categories[generic_query]

        candidates = []

        for test_id in candidate_ids:

            document = self.get_test_by_id(test_id)

            if document is not None:

                candidates.append({
                    "test_id": test_id,
                    "test_name": document["test_name"]
                })

        return {
            "status": "ambiguous",
            "message": (
                "The requested test is too generic. "
                "Please specify the laboratory test."
            ),
            "candidates": candidates,
            "retrieval_method": "generic_query_detection",
            "requires_confirmation": True
        }


    def retrieve_instructions(self, query):
        """
        Retrieve the most relevant laboratory document.

        Exact aliases are prioritized over
        TF-IDF similarity-based matching.
        """

        if not isinstance(query, str) or not query.strip():

            return {
                "status": "invalid_input",
                "message": "Please enter a laboratory test."
            }

        normalized_query = self.normalize_text(query)

        if not normalized_query:

            return {
                "status": "invalid_input",
                "message": "Please enter meaningful text."
            }

        # Direct laboratory test ID matching
        direct_id = query.strip().upper()

        if direct_id in self.test_lookup:

            return self._format_result(
                direct_id,
                1.0,
                "direct_id"
            )


        # Step 1: Exact alias matching
        exact_matches = self.find_exact_matches(query)

        if len(exact_matches) == 1:

            return self._format_result(
                exact_matches[0],
                1.0,
                "exact_alias"
            )

        # Multiple test names require clarification
        if len(exact_matches) > 1:

            return {
                "status": "ambiguous",
                "message": "Multiple laboratory tests detected.",
                "candidates": [
                    {
                        "test_id": test_id,
                        "test_name": self.test_lookup[
                            test_id
                        ]["test_name"]
                    }
                    for test_id in exact_matches
                ]
            }

        # Check for underspecified laboratory test requests
        generic_result = self.detect_generic_query(query)

        if generic_result is not None:

            return generic_result


        # Step 2: Transform query into a TF-IDF vector
        query_vector = self.vectorizer.transform(
            [normalized_query]
        )

        # Step 3: Calculate cosine similarity
        similarity_scores = cosine_similarity(
            query_vector,
            self.document_vectors
        )[0]

        ranked_indices = similarity_scores.argsort()[::-1]

        best_index = ranked_indices[0]

        best_score = float(
            similarity_scores[best_index]
        )

        # Step 4: Reject low-confidence matches
        if best_score < self.similarity_threshold:

            return {
                "status": "not_found",
                "message": (
                    "No sufficiently relevant laboratory "
                    "test was found."
                ),
                "similarity_score": round(best_score, 4)
            }

        # Step 5: Detect closely ranked candidates
        if len(ranked_indices) > 1:

            second_index = ranked_indices[1]

            second_score = float(
                similarity_scores[second_index]
            )

            if (
                second_score >= self.similarity_threshold
                and best_score - second_score < 0.05
            ):

                return {
                    "status": "ambiguous",
                    "message": (
                        "Multiple similar tests found. "
                        "Please clarify."
                    ),
                    "candidates": [
                        {
                            "test_id": self.tests[i]["test_id"],
                            "test_name": self.tests[i]["test_name"],
                            "similarity_score": round(
                                float(similarity_scores[i]), 4
                            )
                        }
                        for i in ranked_indices[:2]
                    ]
                }

        # Step 6: Return the best candidate
        best_test = self.tests[best_index]

        return self._format_result(
            best_test["test_id"],
            best_score,
            "tfidf_cosine"
        )


# Independent execution for module demonstration
if __name__ == "__main__":

    retriever = LabRetriever()

    sample_queries = [
        "CBC",
        "I have a fasting blood sugar test tomorrow",
        "lipd profile",
        "thyroid test",
        "CBC and lipid profile",
        "MRI scan",
        ""
    ]

    print("=" * 60)
    print("LABORATORY KNOWLEDGE RETRIEVAL ENGINE")
    print("=" * 60)

    print(
        f"Loaded {len(retriever.tests)} laboratory tests."
    )

    for query in sample_queries:

        print("\n" + "-" * 60)
        print(f"Query: {query!r}")

        result = retriever.retrieve_instructions(query)

        print(f"Status: {result['status']}")

        if result["status"] == "success":

            print(f"Test: {result['test_name']}")

            print(
                f"Method: {result['retrieval_method']}"
            )

            print(
                f"Score: {result['similarity_score']}"
            )

            print(
                f"Requires confirmation: "
                f"{result['requires_confirmation']}"
            )

            print(f"Citation: {result['citation']}")

        else:

            print(
                f"Message: {result.get('message')}"
            )

            if "candidates" in result:

                print("Possible matches:")

                for candidate in result["candidates"]:
                    print(
                        f" - {candidate['test_name']}"
                    )
