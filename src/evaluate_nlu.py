
import json
import statistics
import argparse

from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd

from src.understanding_pipeline import UnderstandingPipeline


ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data" / "nlu_evaluation.json"

EVIDENCE = ROOT / "evidence"

REFERENCE = datetime(
    2026, 12, 8, 15, 0,
    tzinfo=ZoneInfo("Asia/Kolkata")
)


# Normalize expressions for case-insensitive comparison.
def normalize(value):

    if value is None:
        return None

    return " ".join(
        value.lower().strip().rstrip(".").split()
    )


# Convert entities into field-value pairs.
# This allows micro precision, recall and F1 calculation.
def entity_pairs(data):

    pairs = set()

    for value in data.get("test_mentions", []):
        pairs.add(("test", normalize(value)))

    for value in data.get("negated_tests", []):
        pairs.add(("negated_test", normalize(value)))

    for field in [
        "date_expression",
        "time_expression",
        "preparation_topic",
        "confirmation"
    ]:

        value = data.get(field)

        if value is not None:

            if isinstance(value, str):
                value = normalize(value)

            pairs.add((field, value))

    return pairs


# Convert manually labelled cases into the NLU schema.
def expected_data(case):

    return {
        "intent": case["intent"],
        "test_mentions": case.get("tests", []),
        "negated_tests": case.get("negated", []),
        "date_expression": case.get("date"),
        "time_expression": case.get("time"),
        "preparation_topic": case.get("topic"),
        "confirmation": case.get("confirmation")
    }


def safe_divide(numerator, denominator):

    return numerator / denominator if denominator else 0.0


def evaluate(cases, use_llm):

    mode = "hybrid" if use_llm else "offline"

    pipeline = UnderstandingPipeline(
        use_llm=use_llm
    )

    rows = []

    tp = fp = fn = 0

    for case in cases:

        result = pipeline.understand(
            case["message"],
            reference_datetime=REFERENCE
        )

        nlu = result.get("nlu") or {}

        actual = nlu.get("data") or {}

        expected = expected_data(case)

        actual_entities = entity_pairs(actual)

        expected_entities = entity_pairs(expected)

        tp += len(actual_entities & expected_entities)

        fp += len(actual_entities - expected_entities)

        fn += len(expected_entities - actual_entities)

        intent_correct = (
            actual.get("intent") == expected["intent"]
        )

        entities_correct = (
            actual_entities == expected_entities
        )

        success = result["status"] == "success"

        exact_match = (
            success
            and intent_correct
            and entities_correct
        )

        metadata = nlu.get("llm_metadata") or {}

        resolution = result.get("test_resolution") or {}

        appointment = (
            result.get("appointment_validation") or {}
        )

        rows.append({

            "id": case["id"],

            "mode": mode,

            "message": case["message"],

            "expected_intent": expected["intent"],

            "actual_intent": actual.get("intent"),

            "expected_entities": json.dumps(expected),

            "actual_entities": json.dumps(actual),

            "intent_correct": intent_correct,

            "entities_correct": entities_correct,

            "exact_match": exact_match,

            "execution_success": success,

            "source": nlu.get("source"),

            "fallback_used": nlu.get(
                "fallback_used", False
            ),

            "test_resolution_status": resolution.get(
                "status"
            ),

            "appointment_status": appointment.get(
                "status"
            ),

            "clarification_reasons": json.dumps(
                result.get("clarification_reasons", [])
            ),

            "latency_ms": result["latency_ms"],

            "total_tokens": metadata.get("total_tokens")

        })

        print(
            f"{mode.upper()} | Case {case['id']:02d} | "
            f"{'PASS' if exact_match else 'FAIL'} | "
            f"{nlu.get('source')}"
        )

    df = pd.DataFrame(rows)

    precision = safe_divide(tp, tp + fp)

    recall = safe_divide(tp, tp + fn)

    f1 = safe_divide(
        2 * precision * recall,
        precision + recall
    )

    summary = {

        "mode": mode,

        "total_cases": len(cases),

        "execution_success_percent": round(
            df["execution_success"].mean() * 100, 2
        ),

        "intent_accuracy_percent": round(
            df["intent_correct"].mean() * 100, 2
        ),

        "entity_exact_match_percent": round(
            df["entities_correct"].mean() * 100, 2
        ),

        "overall_exact_match_percent": round(
            df["exact_match"].mean() * 100, 2
        ),

        "entity_precision_percent": round(
            precision * 100, 2
        ),

        "entity_recall_percent": round(
            recall * 100, 2
        ),

        "entity_f1_percent": round(
            f1 * 100, 2
        ),

        "entity_true_positives": tp,

        "entity_false_positives": fp,

        "entity_false_negatives": fn,

        "average_latency_ms": round(
            df["latency_ms"].mean(), 4
        ),

        "median_latency_ms": round(
            statistics.median(df["latency_ms"]), 4
        ),

        "llm_source_count": int(
            (df["source"] == "llm").sum()
        ),

        "rule_based_source_count": int(
            (df["source"] == "rule_based").sum()
        ),

        "fallback_rate_percent": round(
            df["fallback_used"].mean() * 100, 2
        ),

        "reported_total_tokens": int(
            df["total_tokens"].sum()
        ),

        "requests_with_reported_token_usage": int(
            df["total_tokens"].notna().sum()
        ),

        "failed_case_ids": [
            int(value)
            for value in df.loc[
                ~df["exact_match"], "id"
            ]
        ]
    }

    EVIDENCE.mkdir(exist_ok=True)

    df.to_csv(
        EVIDENCE / f"nlu_{mode}_evaluation.csv",
        index=False
    )

    with open(
        EVIDENCE / f"nlu_{mode}_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(summary, file, indent=4)

    return summary


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["offline", "hybrid", "both"],
        default="both"
    )

    args = parser.parse_args()

    with open(
        DATA_PATH,
        encoding="utf-8"
    ) as file:

        cases = json.load(file)

    summaries = []

    if args.mode in ["offline", "both"]:

        summaries.append(
            evaluate(cases, use_llm=False)
        )

    if args.mode in ["hybrid", "both"]:

        summaries.append(
            evaluate(cases, use_llm=True)
        )

    print("\n" + "=" * 70)

    print("FINAL NLU EVALUATION SUMMARY")

    print("=" * 70)

    print(json.dumps(summaries, indent=4))


if __name__ == "__main__":

    main()
