"""Validates evaluation/questions_m2.json against Member 2's required category split
and checks it does not duplicate any Member 1 question."""
import json
from collections import Counter
from pathlib import Path

REQUIRED = {
    "simple_factual": 7,
    "complex_conditional": 5,
    "cross_document": 5,
    "exclusions_limitations": 3,
    "unanswerable": 2,
    "irrelevant": 3,
}
KEYS = {"id", "category", "question", "ground_truth", "expected_sources", "should_abstain"}

m1 = json.loads(Path("evaluation/questions_m1.json").read_text(encoding="utf-8"))
m2 = json.loads(Path("evaluation/questions_m2.json").read_text(encoding="utf-8"))
counts = Counter(q["category"] for q in m2)

assert len(m2) == 25, f"Expected 25 questions, got {len(m2)}"
assert [q["id"] for q in m2] == [f"m2_{i:02d}" for i in range(1, 26)], "IDs must be m2_01..m2_25"
assert dict(counts) == REQUIRED, f"Category counts {dict(counts)} != {REQUIRED}"
for q in m2:
    assert set(q) == KEYS, f"{q['id']} keys differ from questions_m1.json schema"
    should_abstain = q["category"] in ("unanswerable", "irrelevant")
    assert q["should_abstain"] == should_abstain, f"{q['id']} should_abstain mismatch"
    assert bool(q["expected_sources"]) != should_abstain, f"{q['id']} expected_sources mismatch"
    for src in q["expected_sources"]:
        assert set(src) == {"document_id", "page", "section"} and isinstance(src["page"], int)
        assert Path("data/policies", src["document_id"]).exists(), f"{q['id']} unknown document {src}"
m1_questions = {q["question"].strip().lower() for q in m1}
dupes = [q["id"] for q in m2 if q["question"].strip().lower() in m1_questions]
assert not dupes, f"Duplicate of Member 1 questions: {dupes}"

print("Total M2 questions:", len(m2), "| categories:", dict(counts))
print(f"PERFECT: questions_m2.json is valid. Combined evaluation set = {len(m1) + len(m2)} questions.")
