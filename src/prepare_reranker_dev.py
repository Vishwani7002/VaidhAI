import json
import re
from pathlib import Path

BASE = Path.home() / "Vaidh_Project/Applied_AI_Student_Pack/data/clean_corpus"

DEV_DOCUMENTS = {
    "sc-073574ab2cfb2aae",
    "sc-0db03f48d24ec189",
    "sc-12c2883efa0b77c4",
    "sc-135197778d294a19",
    "sc-1cb9c27fb7eb900f",
}

# Confirm these documents belong to the dev split.
splits = {}
with open(BASE / "splits.jsonl", encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        splits[r["document_id"]] = r

for doc_id in DEV_DOCUMENTS:
    if doc_id not in splits or splits[doc_id]["split"] != "dev":
        raise ValueError(f"{doc_id} is not in the dev split")

documents = {}
with open(BASE / "documents.jsonl", encoding="utf-8") as f:
    for line in f:
        d = json.loads(line)
        if d["document_id"] in DEV_DOCUMENTS:
            documents[d["document_id"]] = d

if len(documents) != 5:
    raise ValueError("Could not find all five validation documents")

output = Path("reports/reranker_dev_passages.jsonl")
output.parent.mkdir(exist_ok=True)

total = 0

with open(output, "w", encoding="utf-8") as out:
    for doc_id, d in documents.items():
        text = d["text"]
        paragraphs = re.split(r"\n\s*\n", text)

        chunks = []
        current = ""

        for paragraph in paragraphs:
            paragraph = re.sub(r"\s+", " ", paragraph).strip()
            if not paragraph:
                continue

            # Split unusually long paragraphs into sentences.
            if len(paragraph) > 1200:
                sentences = re.split(r"(?<=[.!?])\s+", paragraph)
            else:
                sentences = [paragraph]

            for sentence in sentences:
                sentence = sentence.strip()
                if not sentence:
                    continue

                if current and len(current) + len(sentence) > 1200:
                    if len(current) >= 100:
                        chunks.append(current)
                    current = sentence
                else:
                    current = (current + " " + sentence).strip()

        if len(current) >= 100:
            chunks.append(current)

        for i, chunk in enumerate(chunks, start=1):
            record = {
                "passage_id": f"{doc_id}_V{i}",
                "document_id": doc_id,
                "case_family_id": d["case_family_id"],
                "title": d["title"],
                "split": "dev",
                "passage": chunk,
            }
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            total += 1

        print(f"{d['title']}: {len(chunks)} passages")

print("\nTotal validation passages:", total)
print("Saved to:", output)
