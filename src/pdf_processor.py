
import argparse
import json
from pathlib import Path
from io import BytesIO

import pymupdf
import pytesseract
from PIL import Image


def get_ocr_language():
    available = pytesseract.get_languages(config="")

    if "eng" in available and "hin" in available:
        return "eng+hin"
    if "eng" in available:
        return "eng"

    raise RuntimeError("English OCR language data is missing.")


def extract_page_text(page, language):
    text = page.get_text("text").strip()

    if len(text) >= 30:
        return text, "native extraction"

    pix = page.get_pixmap(
        matrix=pymupdf.Matrix(300 / 72, 300 / 72),
        alpha=False
    )

    image = Image.open(BytesIO(pix.tobytes("png")))

    text = pytesseract.image_to_string(
        image,
        lang=language
    ).strip()

    return text, "OCR"


def process_pdf(pdf_path, page_numbers=None):
    pdf_path = Path(pdf_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("Input must be a PDF file.")

    language = get_ocr_language()
    results = []

    with pymupdf.open(pdf_path) as document:

        if page_numbers is None:
            page_numbers = range(1, len(document) + 1)

        for page_number in page_numbers:

            if not 1 <= page_number <= len(document):
                print(f"Skipping invalid page: {page_number}")
                continue

            page = document[page_number - 1]

            text, method = extract_page_text(page, language)

            results.append({
                "source_file": pdf_path.name,
                "source_path": str(pdf_path),
                "page_number": page_number,
                "extraction_method": method,
                "text": text
            })

    return results


def save_jsonl(results, output_path):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        for result in results:
            file.write(
                json.dumps(result, ensure_ascii=False) + "\n"
            )

    print(f"\nSaved {len(results)} page records to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Extract text from PDFs using PyMuPDF and OCR."
    )

    parser.add_argument("pdf_path", help="PDF file path")

    parser.add_argument(
        "--pages",
        nargs="*",
        type=int,
        help="Page numbers to process"
    )

    parser.add_argument(
        "--output",
        default="reports/extracted_pages.jsonl",
        help="Output JSONL file"
    )

    args = parser.parse_args()

    results = process_pdf(args.pdf_path, args.pages)

    for result in results:
        print("\n" + "=" * 60)
        print("Source:", result["source_file"])
        print("Page:", result["page_number"])
        print("Method:", result["extraction_method"])
        print("=" * 60)
        print(result["text"])

    save_jsonl(results, args.output)


if __name__ == "__main__":
    main()

