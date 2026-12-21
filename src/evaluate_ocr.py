import json
import re
from pathlib import Path


GROUND_TRUTH_FILE = (
    Path.home()
    / "Vaidh_Project"
    / "Applied_AI_Student_Pack"
    / "data"
    / "references"
    / "ocr_ground_truth.jsonl"
)

EXTRACTED_FILE = Path("reports/assignment_extracted_pages.jsonl")


def levenshtein_distance(reference, extracted):
    """Calculate character-level edit distance."""
    previous = list(range(len(extracted) + 1))

    for i, ref_char in enumerate(reference, start=1):
        current = [i]

        for j, ext_char in enumerate(extracted, start=1):
            insert_cost = current[j - 1] + 1
            delete_cost = previous[j] + 1
            substitute_cost = previous[j - 1] + (
                ref_char != ext_char
            )

            current.append(
                min(insert_cost, delete_cost, substitute_cost)
            )

        previous = current

    return previous[-1]


def normalise_whitespace(text):
    return re.sub(r"\s+", " ", text).strip()


def calculate_cer(reference, extracted):
    errors = levenshtein_distance(reference, extracted)

    if len(reference) == 0:
        return 0.0 if len(extracted) == 0 else float("inf")

    return errors / len(reference)


def load_jsonl(path):
    records = []

    with open(path, encoding="utf-8") as file:
        for line in file:
            if line.strip():
                records.append(json.loads(line))

    return records


def main():
    references = load_jsonl(GROUND_TRUTH_FILE)
    extracted_pages = load_jsonl(EXTRACTED_FILE)

    print("\nOCR CHARACTER ERROR RATE EVALUATION")
    print("=" * 55)

    results = []

    for reference_record in references:
        filename = Path(reference_record["path"]).name
        page_number = reference_record["page"]

        extracted_record = next(
            (
                record for record in extracted_pages
                if Path(record["source_file"]).name == filename
                and record["page_number"] == page_number
            ),
            None
        )

        if extracted_record is None:
            print(f"\nERROR: Could not find {filename}, page {page_number}")
            continue

        reference = reference_record["reference_text"]
        extracted = extracted_record["text"]

        exact_cer = calculate_cer(reference, extracted)

        normalised_reference = normalise_whitespace(reference)
        normalised_extracted = normalise_whitespace(extracted)

        whitespace_cer = calculate_cer(
            normalised_reference,
            normalised_extracted
        )

        results.append({
            "language": reference_record["language"],
            "exact_errors": levenshtein_distance(reference, extracted),
            "exact_length": len(reference),
            "exact_cer": exact_cer,
            "normalised_errors": levenshtein_distance(
                normalised_reference,
                normalised_extracted
            ),
            "normalised_length": len(normalised_reference),
            "normalised_cer": whitespace_cer
        })

        print(f"\nDocument: {filename}")
        print(f"Language: {reference_record['language']}")
        print(f"Page: {page_number}")
        print(f"Exact CER: {exact_cer:.4f} ({exact_cer * 100:.2f}%)")
        print(
            "Whitespace-normalised CER: "
            f"{whitespace_cer:.4f} ({whitespace_cer * 100:.2f}%)"
        )

    if results:
        total_exact_errors = sum(r["exact_errors"] for r in results)
        total_exact_chars = sum(r["exact_length"] for r in results)

        total_norm_errors = sum(r["normalised_errors"] for r in results)
        total_norm_chars = sum(r["normalised_length"] for r in results)

        print("\n" + "=" * 55)
        print("OVERALL RESULTS")
        print(f"Documents evaluated: {len(results)}")
        print(
            "Overall exact CER: "
            f"{total_exact_errors / total_exact_chars:.4f} "
            f"({total_exact_errors / total_exact_chars * 100:.2f}%)"
        )
        print(
            "Overall whitespace-normalised CER: "
            f"{total_norm_errors / total_norm_chars:.4f} "
            f"({total_norm_errors / total_norm_chars * 100:.2f}%)"
        )


if __name__ == "__main__":
    main()
