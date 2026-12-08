
from src.retriever import LabRetriever


def run_diagnostics():

    retriever = LabRetriever()

    queries = [
        ("D01", "blood test"),
        ("D02", "glucose test"),
        ("D03", "vitamin test"),
        ("D04", "profile"),
        ("D05", "LAB001"),
        ("D06", "Not CBC, I need lipid profile"),
        ("D07", "What is the weather today?"),
        ("D08", "Can you recommend a medicine?"),
        ("D09", "I have a headache"),
        ("D10", "Pregnancy test"),
        ("D11", "COVID test"),
        ("D12", "lipd profile tomorrow at 9 AM"),
        ("D13", "thryoid"),
        ("D14", "vitmin b12"),
        ("D15", "kidny function"),
        ("D16", "What is CBC?"),
        ("D17", "I do not want a CBC test"),
        ("D18", "CBC CBC CBC"),
        ("D19", "CBC and FBS and LFT"),
        ("D20", "123456789")
    ]

    print("=" * 60)
    print("RETRIEVAL EDGE-CASE DIAGNOSTICS")
    print("=" * 60)

    for case_id, query in queries:

        result = retriever.retrieve_instructions(query)

        print("\n" + "-" * 60)
        print(f"Case ID: {case_id}")
        print(f"Input: {query}")
        print(f"Status: {result['status']}")

        if result["status"] == "success":

            print(f"Test: {result['test_name']}")
            print(f"Score: {result['similarity_score']}")
            print(f"Method: {result['retrieval_method']}")
            print(
                f"Requires confirmation: "
                f"{result['requires_confirmation']}"
            )

        elif result["status"] == "ambiguous":

            print("Candidates:")

            for candidate in result["candidates"]:
                print(f" - {candidate['test_name']}")

        else:

            print(f"Message: {result.get('message')}")

            if "similarity_score" in result:
                print(f"Score: {result['similarity_score']}")


if __name__ == "__main__":
    run_diagnostics()
