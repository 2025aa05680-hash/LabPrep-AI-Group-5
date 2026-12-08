
import json
import time
from pathlib import Path
from collections import defaultdict

import pandas as pd

from src.retriever import LabRetriever


# Project directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "retrieval_evaluation.json"
)

EVIDENCE_PATH = PROJECT_ROOT / "evidence"


def calculate_percentage(numerator, denominator):
    """Safely calculate a percentage."""

    if denominator == 0:
        return None

    return round(
        (numerator / denominator) * 100,
        2
    )


def load_evaluation_dataset():

    with open(
        DATASET_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


def evaluate_retriever():

    retriever = LabRetriever()

    dataset = load_evaluation_dataset()

    EVIDENCE_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    results = []

    category_statistics = defaultdict(
        lambda: {
            "total": 0,
            "correct": 0
        }
    )

    total_correct = 0

    specific_queries = 0
    specific_predictions = 0
    correct_specific_predictions = 0

    citation_total = 0
    citation_correct = 0

    fuzzy_total = 0
    fuzzy_confirmation_correct = 0

    latencies = []

    # Warm up the retrieval engine
    retriever.retrieve_instructions("CBC")

    print("=" * 75)
    print("LABORATORY RETRIEVAL PERFORMANCE EVALUATION")
    print("=" * 75)

    print(f"Total evaluation queries: {len(dataset)}")

    for case in dataset:

        query = case["query"]

        # Measure retrieval latency
        start_time = time.perf_counter()

        result = retriever.retrieve_instructions(
            query
        )

        end_time = time.perf_counter()

        latency_ms = (
            end_time - start_time
        ) * 1000

        latencies.append(latency_ms)

        expected_status = case["expected_status"]

        expected_test_id = case["expected_test_id"]

        actual_status = result["status"]

        actual_test_id = result.get("test_id")

        # Check whether status is correct
        status_correct = (
            actual_status == expected_status
        )

        test_correct = True

        candidate_correct = True

        # Evaluate specific-test retrieval
        if expected_status == "success":

            specific_queries += 1

            test_correct = (
                actual_test_id == expected_test_id
            )

            if actual_status == "success":

                specific_predictions += 1

                if test_correct:

                    correct_specific_predictions += 1

        # Evaluate ambiguous candidate sets
        expected_candidates = set(
            case.get("expected_candidates", [])
        )

        actual_candidates = {
            candidate["test_id"]
            for candidate in result.get(
                "candidates", []
            )
        }

        if expected_status == "ambiguous":

            candidate_correct = (
                actual_candidates
                == expected_candidates
            )

        # Overall case correctness
        case_correct = (
            status_correct
            and test_correct
            and candidate_correct
        )

        if case_correct:

            total_correct += 1

        category = case["category"]

        category_statistics[category]["total"] += 1

        if case_correct:

            category_statistics[category]["correct"] += 1

        # Citation evaluation
        citation_valid = None

        if actual_status == "success":

            citation_total += 1

            expected_citation = (
                "Mock Laboratory Preparation Guide "
                f"v1.0, Section {actual_test_id}"
            )

            citation_valid = (
                result.get("citation")
                == expected_citation
            )

            if citation_valid:

                citation_correct += 1

        # Check confirmation for fuzzy matches
        if (
            actual_status == "success"
            and result.get("retrieval_method")
            == "tfidf_cosine"
        ):

            fuzzy_total += 1

            if result.get("requires_confirmation") is True:

                fuzzy_confirmation_correct += 1

        # Store detailed results
        results.append({
            "case_id": case["id"],
            "category": category,
            "query": query,
            "expected_status": expected_status,
            "actual_status": actual_status,
            "expected_test_id": expected_test_id,
            "actual_test_id": actual_test_id,
            "expected_candidates": ", ".join(
                sorted(expected_candidates)
            ),
            "actual_candidates": ", ".join(
                sorted(actual_candidates)
            ),
            "retrieval_method": result.get(
                "retrieval_method"
            ),
            "similarity_score": result.get(
                "similarity_score"
            ),
            "requires_confirmation": result.get(
                "requires_confirmation"
            ),
            "citation": result.get("citation"),
            "citation_valid": citation_valid,
            "latency_ms": round(latency_ms, 4),
            "result": (
                "PASS" if case_correct else "FAIL"
            )
        })

        print(
            f"{case['id']} | "
            f"{category:<18} | "
            f"{'PASS' if case_correct else 'FAIL'} | "
            f"{query}"
        )

    # Calculate overall metrics
    total_queries = len(dataset)

    overall_accuracy = calculate_percentage(
        total_correct,
        total_queries
    )

    precision_at_1 = calculate_percentage(
        correct_specific_predictions,
        specific_predictions
    )

    retrieval_recall = calculate_percentage(
        correct_specific_predictions,
        specific_queries
    )

    citation_accuracy = calculate_percentage(
        citation_correct,
        citation_total
    )

    confirmation_accuracy = calculate_percentage(
        fuzzy_confirmation_correct,
        fuzzy_total
    )

    average_latency = (
        sum(latencies) / len(latencies)
        if latencies else 0
    )

    # Category-wise metrics
    category_metrics = {}

    for category, stats in category_statistics.items():

        category_metrics[category] = {
            "total": stats["total"],
            "correct": stats["correct"],
            "accuracy": calculate_percentage(
                stats["correct"],
                stats["total"]
            )
        }

    # Summary dictionary
    metrics = {
        "total_queries": total_queries,
        "correct_queries": total_correct,
        "incorrect_queries": (
            total_queries - total_correct
        ),
        "overall_accuracy_percent": overall_accuracy,
        "precision_at_1_percent": precision_at_1,
        "retrieval_recall_percent": retrieval_recall,
        "citation_accuracy_percent": citation_accuracy,
        "fuzzy_confirmation_accuracy_percent": (
            confirmation_accuracy
        ),
        "average_latency_ms": round(
            average_latency, 4
        ),
        "minimum_latency_ms": round(
            min(latencies), 4
        ),
        "maximum_latency_ms": round(
            max(latencies), 4
        ),
        "category_metrics": category_metrics
    }

    # Display overall results
    print("\n" + "=" * 75)
    print("OVERALL EVALUATION METRICS")
    print("=" * 75)

    for metric, value in metrics.items():

        if metric != "category_metrics":

            print(f"{metric}: {value}")

    # Display category-wise results
    print("\n" + "=" * 75)
    print("CATEGORY-WISE PERFORMANCE")
    print("=" * 75)

    for category, stats in category_metrics.items():

        print(
            f"{category:<20}: "
            f"{stats['correct']}/{stats['total']} "
            f"({stats['accuracy']}%)"
        )

    # Display failed evaluation cases
    print("\n" + "=" * 75)
    print("FAILED EVALUATION CASES")
    print("=" * 75)

    failed_cases = [
        row for row in results
        if row["result"] == "FAIL"
    ]

    if not failed_cases:

        print("No failed evaluation cases.")

    else:

        for row in failed_cases:

            print("\nCase:", row["case_id"])
            print("Query:", row["query"])
            print("Expected status:", row["expected_status"])
            print("Actual status:", row["actual_status"])
            print("Expected test:", row["expected_test_id"])
            print("Actual test:", row["actual_test_id"])
            print("Expected candidates:", row["expected_candidates"])
            print("Actual candidates:", row["actual_candidates"])
            print("Similarity:", row["similarity_score"])

    # Export detailed results to CSV
    results_df = pd.DataFrame(results)

    results_df.to_csv(
        EVIDENCE_PATH / "retrieval_evaluation_results.csv",
        index=False
    )

    # Export summary metrics to JSON
    with open(
        EVIDENCE_PATH / "retrieval_evaluation_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )

    print("\nEvaluation results saved successfully.")

    return metrics


if __name__ == "__main__":

    evaluate_retriever()
