import json
from pathlib import Path

root = Path(__file__).resolve().parent.parent

with open(root / "reports" / "results.json", encoding="utf-8") as f:
    data = json.load(f)

results = data if isinstance(data, list) else data.get("results", [])

if isinstance(results, dict):
    results = results.get("results", [])

for result in results[:3]:

    print("\n" + "=" * 60)

    print("TEST CASE:")
    print(result.get("description"))

    print("\nOVERALL STATUS:")
    print(result.get("success"))

    print("\nNAMED SCORES:")
    print(json.dumps(
        result.get("namedScores", {}),
        indent=2
    ))

    print("\nGRADING RESULTS:")
    print(json.dumps(
        result.get("gradingResult", {}),
        indent=2
    ))