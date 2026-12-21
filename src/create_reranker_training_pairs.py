import json
from pathlib import Path

SOURCE = Path("reports/reranker_source_passages.jsonl")
OUTPUT = Path("reports/reranker_training_pairs.jsonl")

# Each question has six candidate passages.
# Labels: 1 = relevant, 0 = not relevant.
questions = [
    {
        "id": "TR01",
        "family": "family-c571e9f6cbbf53eb",
        "question": "Which authority had the power to accept the employee's voluntary retirement?",
        "candidates": [
            ("sc-012e230ed552c956_P3", 0),
            ("sc-012e230ed552c956_P4", 0),
            ("sc-012e230ed552c956_P6", 1),
            ("sc-012e230ed552c956_P7", 1),
            ("sc-012e230ed552c956_P8", 0),
            ("sc-012e230ed552c956_P9", 1),
        ],
    },
    {
        "id": "TR02",
        "family": "family-c571e9f6cbbf53eb",
        "question": "Why was the High Court's conclusion about the authority to accept voluntary retirement incorrect?",
        "candidates": [
            ("sc-012e230ed552c956_P2", 0),
            ("sc-012e230ed552c956_P3", 0),
            ("sc-012e230ed552c956_P5", 1),
            ("sc-012e230ed552c956_P6", 1),
            ("sc-012e230ed552c956_P8", 1),
            ("sc-012e230ed552c956_P10", 0),
        ],
    },
    {
        "id": "TR03",
        "family": "family-33e1f2303dc90777",
        "question": "Could the High Court restrain a statutory Sales Tax authority from exercising its quasi-judicial functions?",
        "candidates": [
            ("sc-02cb57b113ddae02_P7", 0),
            ("sc-02cb57b113ddae02_P8", 1),
            ("sc-02cb57b113ddae02_P9", 0),
            ("sc-02cb57b113ddae02_P10", 1),
            ("sc-02cb57b113ddae02_P11", 1),
            ("sc-012e230ed552c956_P2", 0),
        ],
    },
    {
        "id": "TR04",
        "family": "family-33e1f2303dc90777",
        "question": "What does the judgment say about lawyers' strikes and the functioning of courts?",
        "candidates": [
            ("sc-02cb57b113ddae02_P7", 0),
            ("sc-02cb57b113ddae02_P8", 1),
            ("sc-02cb57b113ddae02_P9", 1),
            ("sc-02cb57b113ddae02_P10", 1),
            ("sc-02cb57b113ddae02_P11", 1),
            ("sc-012e230ed552c956_P3", 0),
        ],
    },
    {
        "id": "TR05",
        "family": "family-8af613e8043afb21",
        "question": "Can a company be prosecuted for an offence that prescribes both imprisonment and a fine?",
        "candidates": [
            ("sc-03d72be4fab2889e_P8", 1),
            ("sc-03d72be4fab2889e_P13", 1),
            ("sc-03d72be4fab2889e_P14", 0),
            ("sc-03d72be4fab2889e_P15", 0),
            ("sc-03d72be4fab2889e_P16", 1),
            ("sc-03d72be4fab2889e_P18", 1),
        ],
    },
    {
        "id": "TR06",
        "family": "family-8af613e8043afb21",
        "question": "How should criminal provisions be interpreted when the accused is a corporation that cannot physically be imprisoned?",
        "candidates": [
            ("sc-03d72be4fab2889e_P8", 1),
            ("sc-03d72be4fab2889e_P13", 1),
            ("sc-03d72be4fab2889e_P16", 1),
            ("sc-03d72be4fab2889e_P17", 0),
            ("sc-03d72be4fab2889e_P18", 1),
            ("sc-03d72be4fab2889e_P23", 1),
        ],
    },
    {
        "id": "TR07",
        "family": "family-944b723c7f066c92",
        "question": "What matters relating to arrears of pay and other employment dues can the Tribunal decide?",
        "candidates": [
            ("sc-04aa1bcb8d622040_P6", 0),
            ("sc-04aa1bcb8d622040_P7", 1),
            ("sc-04aa1bcb8d622040_P8", 1),
            ("sc-04aa1bcb8d622040_P9", 0),
            ("sc-04aa1bcb8d622040_P15", 1),
            ("sc-04aa1bcb8d622040_P16", 1),
        ],
    },
    {
        "id": "TR08",
        "family": "family-944b723c7f066c92",
        "question": "Does the Tribunal have jurisdiction to decide whether an employee's employment was terminated?",
        "candidates": [
            ("sc-04aa1bcb8d622040_P8", 0),
            ("sc-04aa1bcb8d622040_P9", 1),
            ("sc-04aa1bcb8d622040_P10", 0),
            ("sc-04aa1bcb8d622040_P14", 0),
            ("sc-04aa1bcb8d622040_P15", 1),
            ("sc-04aa1bcb8d622040_P16", 1),
        ],
    },
    {
        "id": "TR09",
        "family": "family-4e655fc38bcb1296",
        "question": "When is a sale considered complete for the purpose of a pre-emption claim?",
        "candidates": [
            ("sc-053834f2b5372087_P8", 0),
            ("sc-053834f2b5372087_P9", 1),
            ("sc-053834f2b5372087_P12", 1),
            ("sc-053834f2b5372087_P14", 1),
            ("sc-053834f2b5372087_P22", 1),
            ("sc-053834f2b5372087_P23", 1),
        ],
    },
    {
        "id": "TR10",
        "family": "family-4e655fc38bcb1296",
        "question": "How do Sections 47 and 61 of the Registration Act affect the date on which a sale becomes complete?",
        "candidates": [
            ("sc-053834f2b5372087_P5", 0),
            ("sc-053834f2b5372087_P14", 1),
            ("sc-053834f2b5372087_P19", 1),
            ("sc-053834f2b5372087_P21", 1),
            ("sc-053834f2b5372087_P22", 1),
            ("sc-053834f2b5372087_P23", 1),
        ],
    },
]

# Load the source passages.
passages = {}
with open(SOURCE, encoding="utf-8") as f:
    for line in f:
        p = json.loads(line)
        passages[p["passage_id"]] = p

# Verify training families using the original dataset split file.
training_families = set()

split_file = (
    Path.home()
    / "Vaidh_Project/Applied_AI_Student_Pack/data/clean_corpus/splits.jsonl"
)

with open(split_file, encoding="utf-8") as f:
    for line in f:
        item = json.loads(line)
        if item["split"] == "train":
            training_families.add(item["case_family_id"])

# Check every candidate exists and belongs to the training split.
records = []

for q in questions:
    if len(q["candidates"]) != 6:
        raise ValueError(f"{q['id']} does not have exactly six candidates")

    for passage_id, relevance in q["candidates"]:
        if passage_id not in passages:
            raise ValueError(f"Missing passage: {passage_id}")

        p = passages[passage_id]

        if p["case_family_id"] not in training_families:
            raise ValueError(f"Non-training family used: {passage_id}")

        records.append({
            "question_id": q["id"],
            "question": q["question"],
            "query_case_family_id": q["family"],
            "passage_id": passage_id,
            "passage_case_family_id": p["case_family_id"],
            "relevance": relevance,
            "passage": p["passage"],
        })

OUTPUT.parent.mkdir(exist_ok=True)

with open(OUTPUT, "w", encoding="utf-8") as f:
    for record in records:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

print("Training questions:", len(questions))
print("Distinct training families:", len(set(q["family"] for q in questions)))
print("Training pairs:", len(records))
print("Relevant pairs:", sum(r["relevance"] == 1 for r in records))
print("Non-relevant pairs:", sum(r["relevance"] == 0 for r in records))
print("Saved to:", OUTPUT)
