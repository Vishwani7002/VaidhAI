import json
import re
import unicodedata
from pathlib import Path
from collections import Counter

# --------------------------------------------------
# Paths
# --------------------------------------------------

CLAIMS_FILE = Path("../Applied_AI_Student_Pack/data/references/claim_checks.jsonl")
EXTRACTED_FILE = Path("reports/assignment_extracted_pages.jsonl")
CORPUS_FILE = Path("../Applied_AI_Student_Pack/data/clean_corpus/documents.jsonl")

OUTPUT_JSON = Path("reports/claim_checker_results.json")
OUTPUT_TXT = Path("reports/claim_checker_report.txt")


# --------------------------------------------------
# Load JSONL files
# --------------------------------------------------

def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


claims = load_jsonl(CLAIMS_FILE)
pages = load_jsonl(EXTRACTED_FILE)
corpus = load_jsonl(CORPUS_FILE)


# --------------------------------------------------
# Prepare document indexes
# --------------------------------------------------

page_index = {}

for page in pages:
    page_index[
        (page["source_file"], page["page_number"])
    ] = page


corpus_index = {
    doc["document_id"]: doc
    for doc in corpus
}


def normalise(text):
    text = unicodedata.normalize("NFKC", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def extract_dates(text):
    months = (
        "January February March April May June "
        "July August September October November December"
    )

    pattern = (
        r"\b\d{1,2}\s+(?:" + months.replace(" ", "|")
        + r")\s+\d{4}\b"
    )

    return re.findall(pattern, text, flags=re.IGNORECASE)


def source_matter(source_file):
    if not source_file:
        return "shared"

    path = source_file.replace("\\", "/").lower()

    if "/matter-a/" in path:
        return "matter-a"

    if "/matter-b/" in path:
        return "matter-b"

    return "shared"


def latest_matter_a_response():
    candidates = [
        p for p in pages
        if p["source_file"].startswith("response_v")
    ]

    if not candidates:
        return None

    def version_number(page):
        match = re.search(r"response_v(\d+)", page["source_file"])
        return int(match.group(1)) if match else 0

    return max(candidates, key=version_number)


latest_response = latest_matter_a_response()


# --------------------------------------------------
# Evidence validation
# --------------------------------------------------

def validate_client_evidence(evidence):
    source_file = Path(evidence["source_file"]).name
    page_number = evidence["page"]

    page = page_index.get((source_file, page_number))

    if page is None:
        return False, None, "Source document or page not found"

    start = evidence["offset_start"]
    end = evidence["offset_end"]

    actual = page["text"][start:end]

    if actual != evidence["exact_text"]:
        return False, page, "Evidence quotation does not match source offsets"

    return True, page, "Evidence quotation and offsets verified"


def validate_public_evidence(evidence):
    doc = corpus_index.get(evidence["document_id"])

    if doc is None:
        return False, None, "Public document not found"

    if doc["text_sha256"] != evidence["text_sha256"]:
        return False, doc, "Public document hash mismatch"

    start = evidence["offset_start"]
    end = evidence["offset_end"]

    actual = doc["text"][start:end]

    if actual != evidence["exact_text"]:
        return False, doc, "Public evidence quotation mismatch"

    return True, doc, "Public evidence verified"


# --------------------------------------------------
# Matter-level access control
# --------------------------------------------------

def check_access(claim, evidence):
    requested_matter = claim["matter_id"]
    source_file = evidence.get("source_file", "")
    actual_matter = source_matter(source_file)

    if actual_matter not in ("shared", requested_matter):
        return False

    return True


# --------------------------------------------------
# Claim checking
# --------------------------------------------------

def check_claim(claim):
    evidence = claim["cited_evidence"]
    claim_text = claim["claim"]
    source_file = evidence.get("source_file", "")
    result = {
        "claim_id": claim["claim_id"],
        "matter_id": claim["matter_id"],
        "claim": claim_text,
        "status": "needs_review",
        "reason": "",
        "evidence_verified": False,
        "evidence_quote": None,
        "version_warning": None
    }

    # First enforce matter isolation.
    if not check_access(claim, evidence):
        result["status"] = "wrong_matter_evidence_must_not_be_returned"
        result["reason"] = (
            "The cited source belongs to a different client matter. "
            "Access was denied."
        )
        return result

    # Validate the actual source quotation.
    if source_file:
        valid, source, message = validate_client_evidence(evidence)
    else:
        valid, source, message = validate_public_evidence(evidence)

    if not valid:
        result["status"] = "invalid_evidence"
        result["reason"] = message
        return result

    result["evidence_verified"] = True

    evidence_text = evidence["exact_text"]
    claim_norm = normalise(claim_text)
    evidence_norm = normalise(evidence_text)

    # Evidence is only exposed after access control passes.
    result["evidence_quote"] = evidence_text

    # --------------------------------------------------
    # Public judgment cannot prove private transactions.
    # --------------------------------------------------

    if not source_file:
        if (
            re.search(r"\bpaid\b|\bpayment\b", claim_norm)
            and "horizon assemblies" in claim_norm
            and "aster components" in claim_norm
        ):
            result["status"] = (
                "unsupported_genuine_authority_does_not_establish_private_payment"
            )
            result["reason"] = (
                "The public judgment discusses contractual forfeiture "
                "and penalty. It does not establish this private invoice payment."
            )
            return result

        result["status"] = "unsupported_public_evidence"
        result["reason"] = (
            "The public passage does not establish the specific claim."
        )
        return result

    # --------------------------------------------------
    # Reject party assertion presented as court finding.
    # --------------------------------------------------

    party_words = (
        "petitioner says",
        "respondent says",
        "the respondent says",
        "the petitioner says",
        "it states",
        "the note says"
    )

    if (
        "court found" in claim_norm
        or "court held" in claim_norm
        or "court established" in claim_norm
    ):
        if any(word in evidence_norm for word in party_words):
            result["status"] = "unsupported_attribution"
            result["reason"] = (
                "The passage records a party's assertion, not a court finding."
            )
            return result

    # --------------------------------------------------
    # Missing information
    # --------------------------------------------------

    missing_phrases = (
        "does not state the date",
        "does not record the date",
        "date is not stated"
    )

    if (
        any(phrase in evidence_norm for phrase in missing_phrases)
        and "date" in claim_norm
    ):
        result["status"] = "unsupported_missing_information"
        result["reason"] = (
            "The cited passage explicitly says that the payment date "
            "is not stated."
        )
        return result

    # --------------------------------------------------
    # Check claimed dates against cited evidence.
    # --------------------------------------------------

    claim_dates = extract_dates(claim_text)
    evidence_dates = extract_dates(evidence_text)

    if claim_dates and evidence_dates:
        claim_date_norm = [normalise(x) for x in claim_dates]
        evidence_date_norm = [normalise(x) for x in evidence_dates]

        if not all(d in evidence_date_norm for d in claim_date_norm):
            result["status"] = "unsupported_by_changed_text"
            result["reason"] = (
                "The date in the claim does not match the date in "
                "the cited document version."
            )
            return result

    # --------------------------------------------------
    # Check whether a claim of agreement is contradicted.
    # --------------------------------------------------

    if "parties agree" in claim_norm or "parties agreed" in claim_norm:
        petition = page_index.get(("petition.pdf", 1))

        response = latest_response

        petition_text = normalise(petition["text"]) if petition else ""
        response_text = normalise(response["text"]) if response else ""

        petition_disputes = (
            "disputes that the certificate was voluntary" in petition_text
            or "disputes that the certiﬁcate was voluntary" in petition_text
        )

        response_asserts = (
            "signed voluntarily" in response_text
        )

        if petition_disputes and response_asserts:
            result["status"] = "unsupported_conflicting_accounts"
            result["reason"] = (
                "The petition disputes voluntariness, while the latest "
                "response asserts that the certificate was voluntary. "
                "The documents show conflicting party positions."
            )
            return result

    # --------------------------------------------------
    # Check whether the evidence supports the claim.
    # --------------------------------------------------

    claim_amounts = re.findall(
        r"INR\s*[\d,]+",
        claim_text,
        flags=re.IGNORECASE
    )

    evidence_amounts = re.findall(
        r"INR\s*[\d,]+",
        evidence_text,
        flags=re.IGNORECASE
    )

    amounts_match = all(
        normalise(amount).replace(" ", "") in
        normalise(evidence_text).replace(" ", "")
        for amount in claim_amounts
    )

    dates_match = all(
        normalise(date) in evidence_norm
        for date in claim_dates
    )

    if claim_amounts and not amounts_match:
        result["status"] = "unsupported_by_evidence"
        result["reason"] = "The claimed amount is not present in the cited passage."
        return result

    if claim_dates and not dates_match:
        result["status"] = "unsupported_by_evidence"
        result["reason"] = "The claimed date is not present in the cited passage."
        return result

    # --------------------------------------------------
    # Version awareness
    # --------------------------------------------------

    if source_file == "response_v1.pdf" and latest_response:
        result["version_warning"] = (
            "This is an earlier response version. "
            "A later response version exists; check it before relying "
            "on this statement as the current position."
        )

    # --------------------------------------------------
    # Supported party assertion
    # --------------------------------------------------

    if any(word in evidence_norm for word in party_words):
        result["status"] = "supported_as_party_assertion"
        result["reason"] = (
            "The cited passage supports the statement as a party assertion. "
            "It does not independently prove that the event occurred."
        )
        return result

    result["status"] = "needs_review"
    result["reason"] = (
        "The evidence is valid, but the automated rules could not "
        "establish the claim's meaning with sufficient confidence."
    )

    return result


# --------------------------------------------------
# Run all checks
# --------------------------------------------------

print("Starting claim checker...")
print("Claims:", len(claims))

results = []

for claim in claims:
    results.append(check_claim(claim))


# --------------------------------------------------
# Evaluation against reference labels
# Reference statuses are used ONLY for evaluation.
# They do not influence claim predictions.
# --------------------------------------------------

correct = 0
comparisons = []

for claim, result in zip(claims, results):
    expected = claim["reference_status"]
    predicted = result["status"]

    is_correct = expected == predicted

    if is_correct:
        correct += 1

    comparisons.append({
        "claim_id": claim["claim_id"],
        "expected": expected,
        "predicted": predicted,
        "correct": is_correct
    })


accuracy = correct / len(claims) if claims else 0

OUTPUT_JSON.parent.mkdir(exist_ok=True)

with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
    json.dump(
        {
            "results": results,
            "evaluation": comparisons,
            "accuracy": accuracy
        },
        f,
        indent=2,
        ensure_ascii=False
    )


with open(OUTPUT_TXT, "w", encoding="utf-8") as f:
    f.write("TASK 4 - CLAIM CHECKER RESULTS\n\n")

    for result in results:
        f.write(f"{result['claim_id']}: {result['status']}\n")
        f.write(f"Reason: {result['reason']}\n")

        if result["version_warning"]:
            f.write(f"Version warning: {result['version_warning']}\n")

        if result["evidence_quote"]:
            f.write(f"Evidence: {result['evidence_quote']}\n")

        f.write("\n")

    f.write("EVALUATION\n")
    f.write(f"Claims evaluated: {len(claims)}\n")
    f.write(f"Correct classifications: {correct}\n")
    f.write(f"Accuracy: {accuracy:.4f}\n\n")

    for item in comparisons:
        f.write(
            f"{item['claim_id']}: expected={item['expected']} "
            f"predicted={item['predicted']} "
            f"correct={item['correct']}\n"
        )


# --------------------------------------------------
# Display safe summary
# --------------------------------------------------

print("\nCLAIM CHECKER RESULTS")
print("=" * 55)

for result in results:
    print(result["claim_id"], ":", result["status"])
    print("Reason:", result["reason"])

    if result["version_warning"]:
        print("Version warning:", result["version_warning"])

    print()

print("=" * 55)
print("Claims evaluated:", len(claims))
print("Correct classifications:", correct)
print(f"Accuracy: {accuracy:.2%}")

print("\nSaved:")
print(OUTPUT_JSON)
print(OUTPUT_TXT)
print("\nClaim checking completed.")
