
import re
from collections import Counter


def tokenize(text):
    """Convert text into lowercase words."""
    return re.findall(r"\b[a-zA-Z0-9]+\b", text.lower())


def search_uploaded_document(pages, question, top_k=3):
    """
    Find the most relevant page passages for a question.
    Returns evidence with page numbers.
    """

    question_words = set(tokenize(question))

    if not question_words:
        return []

    results = []

    for page in pages:
        page_text = page.get("text", "")

        if not page_text.strip():
            continue

        page_words = tokenize(page_text)
        word_counts = Counter(page_words)

        score = sum(
            word_counts[word]
            for word in question_words
        )

        if score > 0:
            results.append({
                "page_number": page["page_number"],
                "extraction_method": page["extraction_method"],
                "evidence": page_text,
                "score": score
            })

    results.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    return results[:top_k]
