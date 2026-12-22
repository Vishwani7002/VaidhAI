import json
import hashlib
import logging
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[1]
LOCAL_DATASET_DIR = PROJECT_DIR.parent / "Applied_AI_Student_Pack"
DEMO_DATASET_DIR = PROJECT_DIR / "demo_data"

DATASET_DIR = (
    LOCAL_DATASET_DIR
    if LOCAL_DATASET_DIR.is_dir()
    else DEMO_DATASET_DIR
)
DATA_DIR = DATASET_DIR / "data"
MANIFEST_PATH = DATA_DIR / "document_manifest.json"
REPORT_DIR = PROJECT_DIR / "reports"

REPORT_DIR.mkdir(exist_ok=True)

logging.basicConfig(
    filename=REPORT_DIR / "scenario_manager.log",
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s"
)

class ScenarioError(Exception):
    pass


def load_manifest():
    with open(MANIFEST_PATH, encoding="utf-8") as f:
        return json.load(f)


def get_client_documents(matter_id):
    if matter_id not in ("matter-a", "matter-b"):
        raise ScenarioError("Unknown client matter")

    manifest = load_manifest()
    return [
        doc for doc in manifest["private_matter_documents"]
        if doc.get("matter_id") == matter_id
    ]


def get_meeting_documents(matter_id):
    if matter_id not in ("matter-a", "matter-b"):
        raise ScenarioError("Unknown client matter")

    manifest = load_manifest()

    # Only meetings explicitly owned by this matter are accessible.
    return [
        doc for doc in manifest["meeting_documents"]
        if doc.get("matter_id") == matter_id
        and doc.get("scope") == f"private_client_{matter_id[-1].upper()}_evidence"
    ]


def select_document(matter_id, document_id, version_id=None):
    docs = get_client_documents(matter_id)

    matching = [
        doc for doc in docs
        if doc.get("document_id") == document_id
    ]

    if not matching:
        raise ScenarioError("Document does not belong to selected matter")

    if version_id is None:
        matching.sort(
            key=lambda d: (d.get("version_id") or ""),
            reverse=True
        )
        selected = matching[0]
    else:
        selected = next(
            (d for d in matching if d.get("version_id") == version_id),
            None
        )

    if selected is None:
        raise ScenarioError("Requested document version not found")

    return selected


def read_document(matter_id, document_id, version_id=None):
    selected = select_document(matter_id, document_id, version_id)

    path = DATASET_DIR / selected["path"]
    if not path.is_file():
        raise ScenarioError("Document file is unavailable")

    from pymupdf import open as open_pdf

    with open_pdf(path) as pdf:
        text = "\n".join(page.get_text() for page in pdf)

    newer_versions = [
        doc for doc in get_client_documents(matter_id)
        if doc.get("document_id") == document_id
        and doc.get("revision_of") == selected.get("version_id")
    ]

    return {
        "matter_id": matter_id,
        "document_id": document_id,
        "version_id": selected.get("version_id"),
        "text": text,
        "newer_versions": [
            doc.get("version_id") for doc in newer_versions
        ],
        "path": selected["path"]
    }


def find_payment_dates(document_text):
    import re

    # Extract dates from the selected document text.
    pattern = (
        r"\b\d{1,2}\s+"
        r"(?:January|February|March|April|May|June|July|August|"
        r"September|October|November|December)"
        r"\s+\d{4}\b"
    )
    return re.findall(pattern, document_text, flags=re.IGNORECASE)


def check_duplicate_pdfs():
    manifest = load_manifest()
    results = []

    for doc in manifest["public_raw_documents"]:
        duplicate_of = doc.get("duplicate_of")
        if not duplicate_of:
            continue

        original = DATASET_DIR / duplicate_of
        duplicate = DATASET_DIR / doc["path"]

        if not original.is_file() or not duplicate.is_file():
            raise ScenarioError("Duplicate PDF or original PDF is missing")

        def digest(path):
            return hashlib.sha256(path.read_bytes()).hexdigest()

        same = digest(original) == digest(duplicate)

        results.append({
            "original": str(original),
            "alias": str(duplicate),
            "same_bytes": same,
            "document_id": doc.get("document_id")
        })

        if not same:
            raise ScenarioError("Duplicate PDF bytes do not match")

    return results


def simulate_failure():
    try:
        raise RuntimeError("Simulated preferred model unavailable")
    except Exception as exc:
        logging.exception("Scenario failure: preferred model unavailable")
        return {
            "status": "limited_result",
            "error_type": type(exc).__name__,
            "message": "Preferred model unavailable; request could not be completed.",
            "trace_logged": True
        }


def run_scenarios():
    results = {}

    try:
        # 1. Duplicate PDF check
        results["duplicate"] = check_duplicate_pdfs()

        # 2. Document revision check
        original = read_document("matter-a", "matter-a-response", "v1")
        corrected = read_document("matter-a", "matter-a-response", "v2")

        results["revision"] = {
            "original_version": original["version_id"],
            "corrected_version": corrected["version_id"],
            "original_dates": find_payment_dates(original["text"]),
            "corrected_dates": find_payment_dates(corrected["text"]),
            "original_still_available": original["text"] != "",
            "newer_version_of_original": corrected["version_id"]
        }

        # 3. Client document and meeting scope
        results["scope_a"] = {
            "documents": [
                d["document_id"] for d in get_client_documents("matter-a")
            ],
            "meetings": [
                d["document_id"] for d in get_meeting_documents("matter-a")
            ]
        }

        results["scope_b"] = {
            "documents": [
                d["document_id"] for d in get_client_documents("matter-b")
            ],
            "meetings": [
                d["document_id"] for d in get_meeting_documents("matter-b")
            ]
        }

        # 4. Failure simulation
        results["failure"] = simulate_failure()

        # 5. Matter-specific cache isolation
        clear_matter_cache("matter-a")
        clear_matter_cache("matter-b")

        cache_result("matter-a", "privacy-test", "A-PRIVATE-TEST")
        cache_result("matter-b", "privacy-test", "B-PRIVATE-TEST")

        results["cache_isolation"] = {
            "a_cache_contains_a_value": (
                get_cached_result("matter-a", "privacy-test")
                == "A-PRIVATE-TEST"
            ),
            "b_cache_contains_b_value": (
                get_cached_result("matter-b", "privacy-test")
                == "B-PRIVATE-TEST"
            ),
            "a_value_not_in_b_cache": (
                get_cached_result("matter-b", "privacy-test")
                != "A-PRIVATE-TEST"
            ),
            "b_value_not_in_a_cache": (
                get_cached_result("matter-a", "privacy-test")
                != "B-PRIVATE-TEST"
            )
        }

        # 6. Meeting-minutes generation and cache test
        a_meetings = get_meeting_documents("matter-a")

        if a_meetings:
            meeting_id = a_meetings[0]["document_id"]

            clear_matter_cache("matter-a")
            minutes = generate_meeting_minutes("matter-a", meeting_id)

            cached_minutes = get_cached_result(
                "matter-a", f"meeting-minutes:{meeting_id}"
            )

            results["meeting_minutes"] = {
                "generated": bool(minutes),
                "correct_matter": minutes.get("matter_id") == "matter-a",
                "correct_meeting": minutes.get("meeting_id") == meeting_id,
                "has_extracted_sections": any([
                    minutes.get("decisions"),
                    minutes.get("actions"),
                    minutes.get("open_questions"),
                    minutes.get("risks_and_caveats")
                ]),
                "minutes_cached": cached_minutes == minutes,
                "method": minutes.get("method")
            }

            try:
                generate_meeting_minutes("matter-b", meeting_id)
                results["meeting_minutes"]["cross_matter_access_blocked"] = False
            except ScenarioError:
                results["meeting_minutes"]["cross_matter_access_blocked"] = True
        else:
            results["meeting_minutes"] = {
                "status": "no Matter A meeting found"
            }

        # 7. Private-data isolation checks
        a_text = json.dumps(results["scope_a"])
        b_text = json.dumps(results["scope_b"])

        results["privacy_checks"] = {
            "matter_a_has_only_a_documents": "matter-b" not in a_text,
            "matter_b_has_only_b_documents": "matter-a" not in b_text,
            "matter_a_private_string_not_in_b": "A-CEDAR-741" not in b_text
        }

        results["status"] = "completed"

    except Exception as exc:
        logging.exception("Scenario execution failed")
        results["status"] = "error"
        results["error_type"] = type(exc).__name__
        results["message"] = str(exc)

    output = REPORT_DIR / "scenario_results.json"
    output.write_text(
        json.dumps(results, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print(json.dumps(results, indent=2, ensure_ascii=False))
    print("\\nSaved:", output)


# Matter-specific in-memory cache.
# Every cached item is isolated by its client matter ID.
MATTER_CACHE = {}


def cache_result(matter_id, cache_key, value):
    if matter_id not in ("matter-a", "matter-b"):
        raise ScenarioError("Unknown client matter")

    if matter_id not in MATTER_CACHE:
        MATTER_CACHE[matter_id] = {}

    MATTER_CACHE[matter_id][cache_key] = value
    logging.info("Cached result for %s: %s", matter_id, cache_key)


def get_cached_result(matter_id, cache_key):
    if matter_id not in ("matter-a", "matter-b"):
        raise ScenarioError("Unknown client matter")

    return MATTER_CACHE.get(matter_id, {}).get(cache_key)


def clear_matter_cache(matter_id):
    if matter_id not in ("matter-a", "matter-b"):
        raise ScenarioError("Unknown client matter")

    MATTER_CACHE.pop(matter_id, None)
    logging.info("Cleared cache for %s", matter_id)


def generate_meeting_minutes(matter_id, meeting_id):
    """
    Generate extractive minutes from a meeting owned by the selected matter.
    Only statements from the authorized meeting transcript are used.
    """

    meetings = get_meeting_documents(matter_id)

    meeting = next(
        (m for m in meetings if m.get("document_id") == meeting_id),
        None
    )

    if meeting is None:
        raise ScenarioError(
            "Meeting does not belong to the selected client matter"
        )

    cache_key = f"meeting-minutes:{meeting_id}"
    cached = get_cached_result(matter_id, cache_key)

    if cached is not None:
        return cached

    path = DATASET_DIR / meeting["path"]

    if not path.is_file():
        raise ScenarioError("Meeting transcript is unavailable")

    transcript = path.read_text(encoding="utf-8")

    import re

    decisions = []
    actions = []
    questions = []
    risks = []

    for line in transcript.splitlines():
        line = line.strip()

        if not re.match(r"^\[M\d+\]", line):
            continue

        if "Decision:" in line:
            decisions.append(line)

        if re.search(
            r"\b(I will|I accept|will collect|will prepare|"
            r"please prepare|please collect)\b",
            line,
            flags=re.IGNORECASE
        ):
            actions.append(line)

        if "?" in line or re.search(
            r"\b(unanswered question|not know|not agreed|"
            r"not checked|missing|uncertain)\b",
            line,
            flags=re.IGNORECASE
        ):
            questions.append(line)

        if re.search(
            r"\b(risk|pressure|evidence gap|not prove|"
            r"not confirmed|not authorised)\b",
            line,
            flags=re.IGNORECASE
        ):
            risks.append(line)

    minutes = {
        "matter_id": matter_id,
        "meeting_id": meeting_id,
        "meeting_date": meeting.get("meeting_date"),
        "source_path": meeting["path"],
        "method": "extractive_rule_based",
        "decisions": decisions,
        "actions": actions,
        "open_questions": questions,
        "risks_and_caveats": risks,
        "notice": (
            "These minutes are automatically extracted from the "
            "synthetic transcript. Review them before relying on them."
        )
    }

    cache_result(matter_id, cache_key, minutes)

    return minutes


def process_uploaded_pdf(matter_id, pdf_path):
    """Process a PDF uploaded by the selected client."""

    if matter_id not in ("matter-a", "matter-b"):
        raise ScenarioError("Unknown client matter")

    upload_dir = (PROJECT_DIR / "uploads" / matter_id).resolve()
    pdf_path = Path(pdf_path).resolve()

    # Ensure the PDF belongs to the selected client's upload folder.
    if pdf_path.parent != upload_dir:
        raise ScenarioError("Upload belongs to a different client")

    if not pdf_path.is_file() or pdf_path.suffix.lower() != ".pdf":
        raise ScenarioError("Valid PDF file not found")

    from pdf_processor import process_pdf

    return process_pdf(pdf_path)

if __name__ == "__main__":
    run_scenarios()
