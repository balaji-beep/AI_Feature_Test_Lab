import argparse
import asyncio
import csv
import json
import math

from pathlib import Path

import yaml

from evals.ragas_metrics import (
    create_client,
    create_metrics,
)


THRESHOLDS = {
    "context_precision": 0.80,
    "context_recall": 0.90,
    "faithfulness": 1.00,
    "answer_relevancy": 0.80,
}

DATASET_PATH = Path("evals/rag_tests.yaml")

RESULTS_PATH = Path(
    "reports/rag-deterministic.json"
)


def load_test_data():
    """Read QA-approved reference answers."""

    with DATASET_PATH.open(encoding="utf-8") as file:
        tests = yaml.safe_load(file)

    return tests


def load_promptfoo_results():
    """Read actual responses from Promptfoo."""

    with RESULTS_PATH.open(encoding="utf-8") as file:
        report = json.load(file)

    rows = report["results"]["results"]

    return rows


async def evaluate_case(test, result, metrics):
    """Evaluate one RAG test case."""

    variables = test["vars"]

    question = variables["question"]
    reference = variables.get("expected_fact")
    expected_status = variables["expected_status"]

    record = {
        "test_case": test["description"],
        "question": question,
        "promptfoo_pass": result.get("success") is True,
        "expected_status": expected_status,
        "actual_status": "",
        "context_precision": None,
        "context_recall": None,
        "faithfulness": None,
        "answer_relevancy": None,
        "verdict": "FAIL",
        "reason": "",
    }

    try:
        output = result["response"]["output"]

        response = (
            json.loads(output)
            if isinstance(output, str)
            else output
        )

        if response["question"] != question.strip():
            raise ValueError("Question mismatch")

        actual_status = response["status"]

        record["actual_status"] = actual_status

        # Check expected refusal behaviour separately.
        if expected_status == "insufficient_context":

            correct_refusal = (
                actual_status == expected_status
                and response["sources"] == []
                and record["promptfoo_pass"]
            )

            record["verdict"] = (
                "PASS" if correct_refusal else "FAIL"
            )

            record["reason"] = (
                "Expected refusal check; "
                "RAGAS scores not applicable."
            )

            return record

        # An answerable question must have an answer.
        if expected_status != "answered":
            raise ValueError("Unknown expected status")

        if actual_status != "answered":
            record["reason"] = "Unexpected refusal"
            return record

        if not reference:
            raise ValueError("Reference answer is missing")

        answer = response["answer"]

        contexts = [
            chunk["text"]
            for chunk in response["retrieved_chunks"]
        ]

        if not answer.strip() or not contexts:
            raise ValueError("Answer or context is missing")

        # Arguments required by each RAGAS metric.
        inputs = {
            "context_precision": {
                "user_input": question,
                "reference": reference,
                "retrieved_contexts": contexts,
            },

            "context_recall": {
                "user_input": question,
                "reference": reference,
                "retrieved_contexts": contexts,
            },

            "faithfulness": {
                "response": answer,
                "retrieved_contexts": contexts,
            },

            "answer_relevancy": {
                "user_input": question,
                "response": answer,
            },
        }

        failures = []

        for name, threshold in THRESHOLDS.items():

            try:
                score_result = await metrics[name].ascore(
                    **inputs[name]
                )

                score = float(score_result.value)

                if not math.isfinite(score):
                    raise ValueError("Invalid metric score")

                record[name] = score

                if score + 1e-8 < threshold:
                    failures.append(
                        f"{name} below threshold"
                    )

            except Exception as error:
                failures.append(
                    f"{name}: {type(error).__name__}"
                )

        if not record["promptfoo_pass"]:
            failures.append("Promptfoo assertion failed")

        record["verdict"] = (
            "PASS" if not failures else "FAIL"
        )

        record["reason"] = (
            "; ".join(failures)
            if failures
            else "All quality checks passed"
        )

    except Exception as error:
        record["verdict"] = "ERROR"
        record["reason"] = type(error).__name__

    return record


def save_report(records, preview=False):
    """Generate a spreadsheet-compatible quality report."""

    reports = Path("reports")
    reports.mkdir(exist_ok=True)

    filename = (
        "ragas-preview.csv"
        if preview
        else "ragas-scores.csv"
    )

    path = reports / filename

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(records[0].keys()),
        )

        writer.writeheader()
        writer.writerows(records)

    print(f"\nReport generated: {path}")


def print_summary(records):
    """Display metric averages and test verdicts."""

    print("\n========== RAGAS SUMMARY ==========")

    for name in THRESHOLDS:

        values = [
            row[name]
            for row in records
            if row[name] is not None
        ]

        if values:
            average = sum(values) / len(values)

            print(
                f"{name:25} "
                f"{average:.4f} "
                f"({len(values)} scored)"
            )

    passed = sum(
        row["verdict"] == "PASS"
        for row in records
    )

    failed = sum(
        row["verdict"] == "FAIL"
        for row in records
    )

    errors = sum(
        row["verdict"] == "ERROR"
        for row in records
    )

    print("\nTotal:", len(records))
    print("Passed:", passed)
    print("Failed:", failed)
    print("Errors:", errors)

    return failed == 0 and errors == 0


async def main(limit=None):

    tests = load_test_data()
    rows = load_promptfoo_results()

    # Validate that this is a complete export from
    # our single-provider, single-prompt test suite.
    if not tests or len(rows) != len(tests):
        raise RuntimeError(
            "Incomplete or unexpected Promptfoo results"
        )

    results_by_index = {
        row["testIdx"]: row
        for row in rows
    }

    if set(results_by_index) != set(range(len(tests))):
        raise RuntimeError(
            "Missing or duplicated test results"
        )

    selected = list(enumerate(tests))

    if limit is not None:
        selected = selected[:limit]

    records = []

    async with create_client() as client:

        metrics = create_metrics(client)

        for index, test in selected:

            print(f"\nEvaluating: {test['description']}")

            result = results_by_index[index]

            record = await evaluate_case(
                test,
                result,
                metrics,
            )

            records.append(record)

            print(
                record["verdict"],
                "-",
                record["reason"],
            )

    save_report(
        records,
        preview=limit is not None,
    )

    success = print_summary(records)

    return 0 if success else 1


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Evaluate only the first N test cases",
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be greater than zero")

    raise SystemExit(
        asyncio.run(main(limit=args.limit))
    )