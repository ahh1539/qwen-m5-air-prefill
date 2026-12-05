"""Recompute first-attempt HumanEval scores and the paired table from recorded item labels."""
import json
from collections import Counter
from pathlib import Path

root = Path(__file__).resolve().parent
reference = json.loads((root / "reference/w4eah5d8-items.json").read_text())
published = {row["id"]: row["correct"] for row in reference["items"]}
assert len(published) == len(reference["items"]) == 100
assert sum(published.values()) == 93
local = json.loads((root / "originals/humaneval-item-outcomes.json").read_text())
for name, result in local.items():
    items = {row["id"]: row for row in result["items"]}
    assert len(items) == len(result["items"]) == 164
    assert all(row["pred_n"] > 0 and type(row["passed"]) is bool for row in items.values())
    cross = Counter((items[key]["passed"], correct) for key, correct in published.items())
    both, local_only, public_only, neither = [cross[key] for key in
        [(True, True), (True, False), (False, True), (False, False)]]
    matched = both + local_only
    full = sum(row["passed"] for row in items.values())
    assert matched == result["matched_100"]["passed"] and full == result["full_set"]["passed"]
    print(f"{name}: {matched}/100 matched, {full}/164 full; "
          f"both {both}, local only {local_only}, public only {public_only}, neither {neither}")
