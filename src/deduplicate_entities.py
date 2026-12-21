
import json
from pathlib import Path

INPUT_FILE = Path("reports/entities.jsonl")
OUTPUT_FILE = Path("reports/entities_deduplicated.jsonl")

seen = set()
unique_records = []

with INPUT_FILE.open("r", encoding="utf-8") as f:
    for line in f:
        if not line.strip():
            continue

        record = json.loads(line)

        key = (
            record["source_file"],
            record["page_number"],
            record["label"],
            record["entity_text"],
            record["start_offset"],
            record["end_offset"]
        )

        if key not in seen:
            seen.add(key)
            unique_records.append(record)

with OUTPUT_FILE.open("w", encoding="utf-8") as f:
    for record in unique_records:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

print("Deduplication completed!")
print("Original records:", sum(1 for _ in INPUT_FILE.open(encoding="utf-8")))
print("Unique records:", len(unique_records))
print("Output file:", OUTPUT_FILE)
