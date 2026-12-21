import json
from pathlib import Path

INPUT = Path("reports/reranker_dev_passages.jsonl")
OUTPUT = Path("reports/reranker_validation_pairs.jsonl")

# Each question uses passages from one held-out case family.
questions = [
    {
        "id": "DV01",
        "question": "Should sales tax collected from a purchaser under Section 21-A of the Madras Prohibition Act be included in the dealer's taxable turnover?",
        "document": "sc-073574ab2cfb2aae",
        "candidates": [
            ("V2", 1), ("V3", 1), ("V4", 0), ("V5", 1), ("V6", 1)
        ],
    },
    {
        "id": "DV02",
        "question": "What did the Court decide about continued mining operations and the lessee's afforestation obligations?",
        "document": "sc-0db03f48d24ec189",
        "candidates": [
            ("V1", 0), ("V2", 1), ("V3", 1), ("V4", 0), ("V5", 0)
        ],
    },
    {
        "id": "DV03",
        "question": "Does a contract come to an end when a party communicates its decision to close it, even without acceptance by the authority?",
        "document": "sc-12c2883efa0b77c4",
        "candidates": [
            ("V1", 1), ("V2", 1), ("V3", 1)
        ],
    },
    {
        "id": "DV04",
        "question": "How did the selection committee assess candidates for the Junior Lab Technician post, including experience and interview marks?",
        "document": "sc-135197778d294a19",
        "candidates": [
            ("V2", 0), ("V3", 1), ("V4", 1), ("V5", 1), ("V6", 1)
        ],
    },
    {
        "id": "DV05",
        "question": "What must be proved to establish that members of a joint family renounced their succession rights in an impartible estate?",
        "document": "sc-1cb9c27fb7eb900f",
        "candidates": [
            ("V2", 1), ("V3", 1), ("V4", 1), ("V5", 1), ("V6", 1)
        ],
    },
]

passages = {}

with open(INPUT, encoding="utf-8") as f:
    for line in f:
        p = json.loads(line)
        passages[p["passage_id"]] = p

records = []

for q in questions:
    for suffix, relevance in q["candidates"]:
        passage_id = q["document"] + "_" + suffix

        if passage_id not in passages:
            raise ValueError(f"Missing validation passage: {passage_id}")

        p = passages[passage_id]

        if p["split"] != "dev":
            raise ValueError(f"Non-dev passage used: {passage_id}")

        records.append({
            "question_id": q["id"],
            "question": q["question"],
            "case_family_id": p["case_family_id"],
            "passage_id": passage_id,
            "relevance": relevance,
            "passage": p["passage"],
        })

OUTPUT.parent.mkdir(exist_ok=True)

with open(OUTPUT, "w", encoding="utf-8") as f:
    for record in records:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

print("Validation questions:", len(questions))
print("Validation pairs:", len(records))
print("Relevant pairs:", sum(r["relevance"] for r in records))
print("Non-relevant pairs:", sum(r["relevance"] == 0 for r in records))
print("Distinct validation families:",
      len(set(r["case_family_id"] for r in records)))
print("Saved to:", OUTPUT)
