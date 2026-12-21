
import json
import re
from pathlib import Path

import spacy


# --------------------------------------------------
# FILE PATHS
# --------------------------------------------------

INPUT_FILE = Path("reports/assignment_extracted_pages.jsonl")
OUTPUT_FILE = Path("reports/entities.jsonl")

# Load English NLP model
nlp = spacy.load("en_core_web_sm")


# --------------------------------------------------
# REGULAR EXPRESSIONS
# --------------------------------------------------

PATTERNS = {

    # Indian and international currency amounts
    "AMOUNT": re.compile(
        r"(?i)(?:INR|Rs\.?|₹)\s*[\d,]+(?:\.\d{1,2})?"
        r"|[\d,]+(?:\.\d{1,2})?\s*(?:rupees|रुपये)"
    ),

    # English dates
    "DATE": re.compile(
        r"(?i)\b\d{1,2}\s+"
        r"(?:January|February|March|April|May|June|July|August|"
        r"September|October|November|December)\s+\d{4}\b"
        r"|\b(?:January|February|March|April|May|June|July|August|"
        r"September|October|November|December)\s+\d{1,2},?\s+\d{4}\b"
        r"|\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b"
        r"|\b(?:first|second|third|fourth|fifth|sixth|seventh|"
        r"eighth|ninth|tenth|eleventh|twelfth|thirteenth|"
        r"fourteenth|fifteenth|sixteenth|seventeenth|"
        r"eighteenth|nineteenth|twentieth|twenty[- ]first|"
        r"twenty[- ]second|twenty[- ]third|twenty[- ]fourth|"
        r"twenty[- ]fifth|twenty[- ]sixth|twenty[- ]seventh|"
        r"twenty[- ]eighth|twenty[- ]ninth|thirtieth|"
        r"thirty[- ]first)\s+of\s+"
        r"(?:January|February|March|April|May|June|July|August|"
        r"September|October|November|December)\b"
    ),

    # Legal references
    "LEGAL_REFERENCE": re.compile(
        r"(?i)\b(?:section|article|rule|order)\s+"
        r"\d+[A-Za-z]?(?:\s*\([^)]+\))?"
        r"|\b(?:s|art|r)\.\s*\d+[A-Za-z]?"
        r"|\bAct\s+\d+\s+of\s+\d{4}\b"
    ),

    # Invoice and OCR document references
    "DOCUMENT_REFERENCE": re.compile(
        r"\b(?:INV|OCR)-\d{4}-\d{3,}\b",
        re.IGNORECASE
    )
}


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def contains_hindi(text):
    """Check whether the text contains Devanagari characters."""
    return bool(re.search(r"[\u0900-\u097F]", text))


def looks_like_organisation(name):
    """Avoid classifying company names as PERSON entities."""

    name = re.sub(r"'s$", "", name, flags=re.IGNORECASE)
    name = name.lower().strip()

    organisation_words = {
        "trading",
        "components",
        "assemblies",
        "devices",
        "limited",
        "ltd",
        "corporation",
        "company",
        "industries",
        "enterprises",
        "private",
        "pvt"
    }

    words = set(re.findall(r"[a-z]+", name))

    return bool(words.intersection(organisation_words))


def valid_person(name):
    """Filter obvious false PERSON detections."""

    name = name.strip()

    if not name:
        return False

    if re.search(r"\d", name):
        return False

    if re.search(r"(?i)\b(?:INR|Rs\.?|rupees)\b|₹", name):
        return False

    if looks_like_organisation(name):
        return False

    if len(name.split()) < 2:
        return False

    return True


def valid_organisation(name):
    """Filter incomplete or misleading organisation detections."""

    name = re.sub(r"\s+", " ", name).strip()
    lower_name = name.lower()

    excluded = {
        "coastal",
        "indiacode",
        "inr",
        "txn",
        "synthetic assessment document",
        "synthetic assessment revision",
        "invoice",
        "invoice inv-2026-017"
    }

    if lower_name in excluded:
        return False

    if re.search(r"\d", name):
        return False

    if len(name.split()) < 2:
        return False

    return True


def add_entity(entities, label, entity_text, start, end, text):
    """
    Add an entity while preserving original source offsets.

    Display text is whitespace-normalized, but offsets and evidence
    refer to the original extracted text.
    """

    if start < 0 or end > len(text) or start >= end:
        return

    original_text = text[start:end]

    if not original_text.strip():
        return

    # Normalize whitespace only for the displayed entity text.
    # Example: INR\n480,000 becomes INR 480,000.
    normalized_text = re.sub(r"\s+", " ", original_text).strip()

    if not normalized_text:
        return

    evidence_start = max(0, start - 80)
    evidence_end = min(len(text), end + 80)

    evidence = text[evidence_start:evidence_end]

    entity = {
        "label": label,
        "entity_text": normalized_text,
        "start_offset": start,
        "end_offset": end,
        "evidence": evidence
    }

    # Prevent duplicate entities with identical spans and labels.
    for existing in entities:
        if (
            existing["label"] == label
            and existing["start_offset"] == start
            and existing["end_offset"] == end
        ):
            return

    entities.append(entity)


# --------------------------------------------------
# REGEX ENTITY EXTRACTION
# --------------------------------------------------

def extract_regex_entities(text, entities):

    for label, pattern in PATTERNS.items():

        for match in pattern.finditer(text):

            add_entity(
                entities,
                label,
                match.group(),
                match.start(),
                match.end(),
                text
            )


# --------------------------------------------------
# SPACY PERSON AND ORGANISATION EXTRACTION
# --------------------------------------------------

def extract_spacy_entities(text, entities):

    # The English model is not suitable for Hindi text.
    if contains_hindi(text):
        return

    doc = nlp(text)

    for ent in doc.ents:

        if ent.label_ == "PERSON":

            if valid_person(ent.text):

                add_entity(
                    entities,
                    "PERSON",
                    ent.text,
                    ent.start_char,
                    ent.end_char,
                    text
                )

        elif ent.label_ == "ORG":

            if valid_organisation(ent.text):

                add_entity(
                    entities,
                    "ORGANISATION",
                    ent.text,
                    ent.start_char,
                    ent.end_char,
                    text
                )


# --------------------------------------------------
# PROCESS ONE EXTRACTED PAGE
# --------------------------------------------------

def process_page(record):

    text = record.get("text", "")

    entities = []

    # Extract amounts, dates, legal references,
    # and document references.
    extract_regex_entities(text, entities)

    # Extract PERSON and ORGANISATION entities.
    extract_spacy_entities(text, entities)

    # Sort entities by their original source position.
    entities.sort(
        key=lambda item: (
            item["start_offset"],
            item["end_offset"],
            item["label"]
        )
    )

    # Attach source information to every entity.
    final_entities = []

    for entity in entities:

        final_record = {
            "source_file": record.get("source_file", ""),
            "source_path": record.get("source_path", ""),
            "page_number": record.get("page_number", 0),
            **entity
        }

        final_entities.append(final_record)

    return final_entities


# --------------------------------------------------
# MAIN FUNCTION
# --------------------------------------------------

def main():

    print("Starting entity extraction...")

    if not INPUT_FILE.exists():
        print("ERROR: Input file not found:", INPUT_FILE)
        return

    all_entities = []

    with INPUT_FILE.open("r", encoding="utf-8") as f:

        for line_number, line in enumerate(f, start=1):

            if not line.strip():
                continue

            try:
                record = json.loads(line)

            except json.JSONDecodeError:
                print("Skipping invalid JSON line:", line_number)
                continue

            page_entities = process_page(record)

            all_entities.extend(page_entities)

    # Save results in JSON Lines format.
    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with OUTPUT_FILE.open("w", encoding="utf-8") as f:

        for entity in all_entities:

            f.write(
                json.dumps(
                    entity,
                    ensure_ascii=False
                ) + "\n"
            )

    # Print entity counts.
    counts = {
        "PERSON": 0,
        "ORGANISATION": 0,
        "DATE": 0,
        "AMOUNT": 0,
        "LEGAL_REFERENCE": 0,
        "DOCUMENT_REFERENCE": 0
    }

    for entity in all_entities:

        label = entity["label"]

        if label in counts:
            counts[label] += 1

    print("\nEntity extraction completed successfully!")

    print("Total entities:", len(all_entities))
    print("Output file:", OUTPUT_FILE.resolve())

    print("\nEntity counts:")

    for label, count in counts.items():
        print(f"{label}: {count}")


if __name__ == "__main__":
    main()
