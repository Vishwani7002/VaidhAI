
import json
from pathlib import Path

from pdf_processor import process_pdf


# Dataset location
DATA = (
    Path.home()
    / "Vaidh_Project"
    / "Applied_AI_Student_Pack"
    / "data"
)

# Output location
OUTPUT_DIR = Path("reports")
OUTPUT_FILE = OUTPUT_DIR / "assignment_extracted_pages.jsonl"


# Required PDFs and pages
# None means process all pages.
REQUIRED_PDFS = [
    ("raw_pdfs/statute-contract_source_en.pdf", [31]),
    ("raw_pdfs/statute_contract_source_hi.pdf", [2]),

    # Duplicate Hindi statute - preserve as a separate source
    ("raw_pdfs/statute_contract_source_hi_duplicate.pdf", [2]),

    ("raw_pdfs/controlled_ocr_en_scan.pdf", [1]),
    ("raw_pdfs/controlled_ocr_hi_scan.pdf", [1]),

    # Matter A
    ("matters/matter-a/petition.pdf", None),
    ("matters/matter-a/response_v1.pdf", None),
    ("matters/matter-a/response_v2.pdf", None),

    # Matter B
    ("matters/matter-b/private_note.pdf", None),
    ("matters/matter-b/response.pdf", None),
]


def main():
    all_records = []

    print("Starting assignment PDF processing...\n")

    for relative_path, page_numbers in REQUIRED_PDFS:
        pdf_path = DATA / relative_path

        print(f"Processing: {pdf_path.name}")

        if not pdf_path.exists():
            print(f"ERROR: File not found: {pdf_path}")
            continue

        try:
            records = process_pdf(pdf_path, page_numbers)

            all_records.extend(records)

            print(f"Successfully extracted {len(records)} page(s).")

        except Exception as error:
            print(f"ERROR processing {pdf_path.name}: {error}")

    # Create reports directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Save extracted pages as JSONL
    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        for record in all_records:
            file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

    print("\nPDF processing completed!")
    print(f"Total PDFs listed: {len(REQUIRED_PDFS)}")
    print(f"Total extracted pages: {len(all_records)}")
    print(f"Output file: {OUTPUT_FILE.resolve()}")

    print("\nProcessed document summary:")

    for relative_path, _ in REQUIRED_PDFS:
        filename = Path(relative_path).name

        count = sum(
            1 for record in all_records
            if Path(record["source_file"]).name == filename
        )

        print(f"{filename}: {count} page(s)")


if __name__ == "__main__":
    main()

