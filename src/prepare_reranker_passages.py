import json
import re
from pathlib import Path

BASE = Path.home() / "Vaidh_Project" / "Applied_AI_Student_Pack" / "data" / "clean_corpus"
OUTPUT = Path("reports/reranker_source_passages.jsonl")

selected = {
    "family-c571e9f6cbbf53eb",
    "family-33e1f2303dc90777",
    "family-8af613e8043afb21",
    "family-944b723c7f066c92",
    "family-4e655fc38bcb1296",
}

split_map = {}
with open(BASE / "splits.jsonl", encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        split_map[r["document_id"]] = r["split"]

OUTPUT.parent.mkdir(exist_ok=True)

total = 0

with open(BASE / "documents.jsonl", encoding="utf-8") as source, \
     open(OUTPUT, "w", encoding="utf-8") as out:

    for line in source:
        doc = json.loads(line)

        if doc["case_family_id"] not in selected:
            continue
        if split_map.get(doc["document_id"]) != "train":
            continue

        paragraphs = re.split(r"\n\s*\n", doc["text"])

        for index, paragraph in enumerate(paragraphs):
            paragraph = " ".join(paragraph.split())

            if len(paragraph) < 100:
                continue

            record = {
                "document_id": doc["document_id"],
                "case_family_id": doc["case_family_id"],
                "title": doc["title"],
                "passage_id": f'{doc["document_id"]}_P{index + 1}',
                "passage": paragraph
            }

            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            total += 1

print("Passage preparation completed.")
print("Total passages:", total)
print("Output:", OUTPUT)
