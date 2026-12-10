import json
from collections import Counter
from pathlib import Path

REQUIRED = {
    "simple_factual": 8,
    "complex_conditional": 5,
    "cross_document": 5,
    "exclusions_limitations": 2,
    "unanswerable": 3,
    "irrelevant": 2,
}

data = json.loads(Path("evaluation/questions_m1.json").read_text(encoding="utf-8"))
counts = Counter(q["category"] for q in data)
placeholders = [q["id"] for q in data if "REPLACE_WITH" in q["ground_truth"]]

print("Total questions:", len(data))
print("Category counts:", dict(counts))
for cat, needed in REQUIRED.items():
    assert counts[cat] >= needed, f"Need at least {needed} for {cat}, got {counts[cat]}"
if placeholders:
    print(f"WARNING: Still need real PDF answers for: {placeholders}")
else:
    print("PERFECT: All 25 questions are filled and valid!")