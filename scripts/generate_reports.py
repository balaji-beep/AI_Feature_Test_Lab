import json
from pathlib import Path
from datetime import datetime
from html import escape

# --------------------------------------------------
# 1. Configure report paths
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
RESULTS_FILE = ROOT / "reports" / "results.json"
REPORT_FILE = ROOT / "reports" / "rag-evaluation-report.html"

METRICS = {
    "Response Contract": "Response Contract",
    "Golden Dataset Accuracy": "Golden Dataset Accuracy",
    "Answer Quality": "Answer Quality",
    "Context Faithfulness": "Context Faithfulness",
}


# --------------------------------------------------
# 2. Load Promptfoo execution results
# --------------------------------------------------

if not RESULTS_FILE.exists():
    raise SystemExit(
        "results.json not found. Execute Promptfoo first."
    )

with open(RESULTS_FILE, encoding="utf-8") as file:
    data = json.load(file)

if isinstance(data, list):
    results = data
else:
    results = data.get("results", [])

    if isinstance(results, dict):
        results = results.get("results", [])

if not isinstance(results, list) or not results:
    raise SystemExit("No evaluation results found in results.json.")


# --------------------------------------------------
# 3. Extract individual metric results
# --------------------------------------------------

def get_components(result):
    grading = result.get("gradingResult") or {}

    def flatten(component):
        if not isinstance(component, dict):
            return []

        items = [component]

        for child in component.get("componentResults") or []:
            items.extend(flatten(child))

        return items

    return flatten(grading)


def get_metric_result(result, metric):
    matches = [
        component.get("pass")
        for component in get_components(result)
        if (component.get("assertion") or {}).get("metric") == metric
        and isinstance(component.get("pass"), bool)
    ]

    if not matches:
        return None

    return all(matches)


# --------------------------------------------------
# 4. Calculate summary statistics
# --------------------------------------------------

total = len(results)
passed = sum(result.get("success") is True for result in results)
failed = total - passed
pass_rate = round(passed / total * 100, 1)

metric_stats = {}

for metric in METRICS:
    values = [
        get_metric_result(result, metric)
        for result in results
    ]

    evaluated = [value for value in values if value is not None]
    successful = sum(value is True for value in evaluated)

    metric_stats[metric] = {
        "percentage": round(successful / len(evaluated) * 100, 1)
        if evaluated else None,
        "evaluated": len(evaluated),
        "passed": successful,
    }


# --------------------------------------------------
# 5. Generate metric progress bars
# --------------------------------------------------

metric_html = ""

for metric, label in METRICS.items():
    stats = metric_stats[metric]
    percentage = stats["percentage"]

    display = f"{percentage:g}%" if percentage is not None else "N/A"
    width = percentage if percentage is not None else 0

    color = (
        "#16a34a" if percentage is not None and percentage >= 90
        else "#2563eb" if percentage is not None and percentage >= 75
        else "#dc2626" if percentage is not None
        else "#94a3b8"
    )

    metric_html += f"""
        <div class="metric">
            <div class="metric-header">
                <span>{escape(label)}</span>
                <strong>{display}</strong>
            </div>
            <div class="progress">
                <div class="progress-fill"
                     style="width:{width}%; background:{color}">
                </div>
            </div>
            <small>{stats["passed"]} of {stats["evaluated"]}
                   evaluated cases passed</small>
        </div>
    """


# --------------------------------------------------
# 6. Generate test execution matrix
# --------------------------------------------------

def status_icon(value):
    if value is True:
        return '<span class="success-icon">✓</span>'

    if value is False:
        return '<span class="failure-icon">✕</span>'

    return '<span class="na-icon">—</span>'


rows_html = ""

for index, result in enumerate(results, start=1):

    test_case = result.get("testCase") or {}
    variables = result.get("vars") or test_case.get("vars") or {}
    test_id = variables.get("test_id") or variables.get("id") or f"RAG-{index:03}"

    description = (
        result.get("description")
        or test_case.get("description")
        or variables.get("question")
        or f"Test case {index}"
    )

    is_passed = result.get("success") is True
    status = "passed" if is_passed else "failed"

    metric_cells = "".join(
        f'<td class="center">{status_icon(get_metric_result(result, metric))}</td>'
        for metric in METRICS
    )

    grading = result.get("gradingResult") or {}
    response = result.get("response") or {}
    output = response.get("output", "No response captured")

    if not isinstance(output, str):
        output = json.dumps(output, indent=2, ensure_ascii=False)

    reason = (
        grading.get("reason")
        or result.get("error")
        or "No grading reason available"
    )

    assertion_details = []

    for component in get_components(result):
        assertion = component.get("assertion") or {}

        if assertion:
            assertion_details.append(
                f'{assertion.get("metric", assertion.get("type", "Assertion"))}: '
                f'{component.get("reason", "")}'
            )

    details = "\n".join(assertion_details)

    rows_html += f"""
        <tr class="test-row" data-status="{status}">
            <td>
                <strong>{escape(str(test_id))}</strong>

                <details>
                    <summary>{escape(str(description))}</summary>

                    <div class="details-content">
                        <strong>Actual response</strong>
                        <pre>{escape(output)}</pre>

                        <strong>Evaluation reason</strong>
                        <pre>{escape(str(reason))}</pre>

                        <strong>Assertion details</strong>
                        <pre>{escape(details)}</pre>

                        <strong>Latency:</strong>
                        {escape(str(result.get("latencyMs", "N/A")))} ms
                    </div>
                </details>
            </td>

            {metric_cells}

            <td class="center">
                <span class="status {status}">
                    {status.upper()}
                </span>
            </td>
        </tr>
    """


# --------------------------------------------------
# 7. Create the HTML dashboard
# --------------------------------------------------

generated_at = datetime.now().strftime("%d %b %Y, %H:%M:%S")

html = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">

    <title>AI Feature Testing Lab - RAG Evaluation</title>

    <style>
        * {{
            box-sizing: border-box;
        }}

        body {{
            margin: 0;
            padding: 32px;
            background: #f8fafc;
            color: #1e293b;
            font-family: Arial, Helvetica, sans-serif;
        }}

        .container {{
            max-width: 1200px;
            margin: auto;
        }}

        h1 {{
            font-size: 26px;
            margin-bottom: 8px;
        }}

        h2 {{
            font-size: 18px;
            margin-top: 0;
        }}

        .subtitle {{
            color: #64748b;
            font-size: 13px;
            margin-bottom: 28px;
        }}

        .cards {{
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 16px;
            margin-bottom: 24px;
        }}

        .card, .panel {{
            background: white;
            border: 1px solid #e2e8f0;
            border-radius: 12px;
            padding: 22px;
        }}

        .card-label {{
            color: #64748b;
            font-size: 14px;
        }}

        .card-value {{
            font-size: 34px;
            font-weight: 600;
            margin-top: 12px;
        }}

        .green {{
            color: #16a34a;
        }}

        .red {{
            color: #dc2626;
        }}

        .panel {{
            margin-bottom: 24px;
        }}

        .metric {{
            margin-bottom: 22px;
        }}

        .metric-header {{
            display: flex;
            justify-content: space-between;
            margin-bottom: 8px;
            font-size: 14px;
        }}

        .progress {{
            background: #e2e8f0;
            border-radius: 8px;
            height: 10px;
            overflow: hidden;
        }}

        .progress-fill {{
            height: 100%;
            border-radius: 8px;
        }}

        small {{
            color: #64748b;
            font-size: 12px;
        }}

        .filters {{
            display: flex;
            gap: 8px;
            margin-bottom: 18px;
        }}

        button {{
            padding: 10px 18px;
            background: #ffffff;
            color: #475569;
            border: 1px solid #e2e8f0;
            border-radius: 8px;
            cursor: pointer;
            font-size: 13px;
        }}

        button.active {{
            background: #1e293b;
            color: #ffffff;
            border-color: #1e293b;
        }}

        .table-wrapper {{
            overflow-x: auto;
        }}

        table {{
            border-collapse: collapse;
            width: 100%;
            font-size: 14px;
        }}

        th, td {{
            border-bottom: 1px solid #e2e8f0;
            padding: 15px 12px;
            text-align: left;
            vertical-align: top;
        }}

        th {{
            background: #f8fafc;
            color: #64748b;
            font-weight: 600;
        }}

        .center {{
            text-align: center;
        }}

        .success-icon {{
            color: #16a34a;
            font-size: 19px;
            font-weight: bold;
        }}

        .failure-icon {{
            color: #dc2626;
            font-size: 19px;
            font-weight: bold;
        }}

        .na-icon {{
            color: #94a3b8;
        }}

        .status {{
            padding: 5px 10px;
            border-radius: 14px;
            font-size: 11px;
            font-weight: bold;
        }}

        .status.passed {{
            background: #dcfce7;
            color: #15803d;
        }}

        .status.failed {{
            background: #fee2e2;
            color: #b91c1c;
        }}

        details {{
            margin-top: 5px;
            color: #64748b;
        }}

        summary {{
            cursor: pointer;
        }}

        .details-content {{
            padding: 12px;
            margin-top: 12px;
            border-radius: 8px;
            background: #f8fafc;
            color: #334155;
        }}

        pre {{
            white-space: pre-wrap;
            overflow-wrap: anywhere;
            font-size: 12px;
        }}

        footer {{
            text-align: center;
            color: #94a3b8;
            font-size: 12px;
            margin-top: 24px;
        }}

        @media (max-width: 700px) {{
            body {{
                padding: 16px;
            }}

            .cards {{
                grid-template-columns: repeat(2, 1fr);
            }}
        }}
    </style>
</head>

<body>
<div class="container">

    <h1>AI Feature Testing Lab — RAG Evaluation</h1>

    <div class="subtitle">
        Promptfoo execution report | Generated: {generated_at}
    </div>

    <div class="cards">
        <div class="card">
            <div class="card-label">Total tests</div>
            <div class="card-value">{total}</div>
        </div>

        <div class="card">
            <div class="card-label">Passed</div>
            <div class="card-value green">{passed}</div>
        </div>

        <div class="card">
            <div class="card-label">Failed</div>
            <div class="card-value red">{failed}</div>
        </div>

        <div class="card">
            <div class="card-label">Pass rate</div>
            <div class="card-value">{pass_rate:g}%</div>
        </div>
    </div>

    <div class="panel">
        <h2>Quality Metrics</h2>
        {metric_html}
    </div>

    <div class="panel">

        <h2>Test Execution Results</h2>

        <div class="filters">
            <button class="active" onclick="filterTests('all', this)">
                All tests ({total})
            </button>
            <button onclick="filterTests('passed', this)">
                Passed ({passed})
            </button>
            <button onclick="filterTests('failed', this)">
                Failed ({failed})
            </button>
        </div>

        <div class="table-wrapper">
            <table>
                <thead>
                    <tr>
                        <th>Test case</th>
                        <th class="center">Contract</th>
                        <th class="center">Fact</th>
                        <th class="center">Quality</th>
                        <th class="center">Grounded</th>
                        <th class="center">Status</th>
                    </tr>
                </thead>

                <tbody>
                    {rows_html}
                </tbody>
            </table>
        </div>
    </div>

    <footer>
        AI Feature Testing Lab | Automated RAG Evaluation
    </footer>

</div>

<script>
    function filterTests(status, button) {{

        document.querySelectorAll(".test-row").forEach(row => {{
            row.style.display =
                status === "all" || row.dataset.status === status
                ? ""
                : "none";
        }});

        document.querySelectorAll(".filters button").forEach(btn => {{
            btn.classList.remove("active");
        }});

        button.classList.add("active");
    }}
</script>

</body>
</html>
"""


# --------------------------------------------------
# 8. Save the generated report
# --------------------------------------------------

REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)

REPORT_FILE.write_text(html, encoding="utf-8")

print("\nRAG Evaluation Report generated successfully.")
print(f"Total evaluations : {total}")
print(f"Passed            : {passed}")
print(f"Failed            : {failed}")
print(f"Pass rate         : {pass_rate:g}%")
print(f"\nReport location: {REPORT_FILE}")