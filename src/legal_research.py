
import json
import re
import math
from pathlib import Path
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize


PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = (
    Path.home()
    / "Vaidh_Project"
    / "Applied_AI_Student_Pack"
    / "data"
)

CORPUS_FILE = DATA_DIR / "clean_corpus" / "documents.jsonl"
QUERY_FILE = DATA_DIR / "evaluation" / "retrieval_queries.jsonl"
INPUT_FILE = PROJECT_DIR / "reports" / "assignment_extracted_pages.jsonl"


def load_jsonl(path):
    records = []

    with open(path, encoding="utf-8") as file:
        for line in file:
            if line.strip():
                records.append(json.loads(line))

    return records


def tokenize(text):
    return re.findall(r"(?u)\b\w+\b", text.lower())


class BM25:

    def __init__(self, documents, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self.tokenized = [tokenize(text) for text in documents]
        self.lengths = [len(tokens) for tokens in self.tokenized]
        self.average_length = (
            sum(self.lengths) / len(self.lengths)
            if self.lengths else 0
        )
        self.total_documents = len(documents)
        self.document_frequency = Counter()

        for tokens in self.tokenized:
            for word in set(tokens):
                self.document_frequency[word] += 1

    def score(self, query):
        query_tokens = tokenize(query)
        scores = []

        for tokens, length in zip(self.tokenized, self.lengths):
            frequencies = Counter(tokens)
            score = 0.0

            for word in query_tokens:
                frequency = frequencies[word]

                if frequency == 0:
                    continue

                df = self.document_frequency[word]

                idf = math.log(
                    1 + (
                        self.total_documents - df + 0.5
                    ) / (df + 0.5)
                )

                denominator = frequency + self.k1 * (
                    1 - self.b
                    + self.b * length / max(self.average_length, 1)
                )

                score += (
                    idf * frequency * (self.k1 + 1) / denominator
                )

            scores.append(score)

        return np.array(scores)


class LegalResearchEngine:

    def __init__(self):
        if not CORPUS_FILE.exists():
            raise FileNotFoundError(
                f"Public corpus not found: {CORPUS_FILE}"
            )

        self.documents = load_jsonl(CORPUS_FILE)
        self.document_map = {
            doc["document_id"]: doc for doc in self.documents
        }

        texts = [doc.get("text", "") for doc in self.documents]

        self.bm25 = BM25(texts)

        self.vectorizer = TfidfVectorizer(
            max_features=50000,
            min_df=2,
            max_df=0.95,
            ngram_range=(1, 2),
            sublinear_tf=True,
            stop_words="english"
        )

        tfidf = self.vectorizer.fit_transform(texts)

        components = min(
            100,
            len(self.documents) - 1,
            tfidf.shape[1] - 1
        )

        if components < 1:
            raise ValueError("Not enough corpus features for SVD.")

        self.svd = TruncatedSVD(
            n_components=components,
            n_iter=7,
            random_state=42
        )

        self.dense_matrix = normalize(
            self.svd.fit_transform(tfidf)
        )

    def load_evaluation_questions(self):
        return load_jsonl(QUERY_FILE)

    def load_petition_text(self):
        if not INPUT_FILE.exists():
            raise FileNotFoundError(
                "Extracted PDF pages are missing. "
                "Run the PDF extraction step first."
            )

        records = load_jsonl(INPUT_FILE)

        pages = [
            record.get("text", "")
            for record in records
            if Path(record.get("source_file", "")).name == "petition.pdf"
            and "matter-a" in record.get("source_path", "").lower()
        ]

        if not pages:
            raise ValueError("Client A petition was not found.")

        return "\n".join(pages)

    def suggest_question_from_petition(self):
        """
        Creates an editable search-question suggestion from petition text.
        This is keyword extraction, not an AI-generated legal interpretation.
        """
        text = self.load_petition_text()

        words = [
            word for word in tokenize(text)
            if len(word) > 3
        ]

        common = Counter(words).most_common(8)
        keywords = [word for word, count in common[:6]]

        if not keywords:
            return "What legal issues are discussed in this petition?"

        return (
            "Find relevant legal authorities concerning "
            + ", ".join(keywords)
            + "."
        )

    def apply_filters(self, documents, filters):
        eligible = []

        for doc in documents:
            if filters.get("court"):
                if doc.get("court") != filters["court"]:
                    continue

            if filters.get("decision_date_to"):
                date = doc.get("decision_date")
                if not date or date > filters["decision_date_to"]:
                    continue

            if filters.get("document_type"):
                if doc.get("document_type") != filters["document_type"]:
                    continue

            eligible.append(doc)

        return eligible

    def reciprocal_rank_fusion(self, first, second, k=60):
        fused = {}

        for results in (first, second):
            for rank, item in enumerate(results, start=1):
                doc_id = item["document_id"]
                fused[doc_id] = (
                    fused.get(doc_id, 0) + 1 / (k + rank)
                )

        return sorted(
            [
                {"document_id": doc_id, "score": score}
                for doc_id, score in fused.items()
            ],
            key=lambda item: item["score"],
            reverse=True
        )

    def rank_documents(self, query, filters=None):
        filters = filters or {}

        eligible = self.apply_filters(self.documents, filters)

        if not eligible:
            return []

        eligible_indices = [
            i for i, doc in enumerate(self.documents)
            if doc["document_id"] in {
                item["document_id"] for item in eligible
            }
        ]

        sparse_scores = self.bm25.score(query)

        sparse_order = np.argsort(
            sparse_scores[eligible_indices]
        )[::-1]

        sparse_results = [
            {
                "document_id": eligible[i]["document_id"],
                "score": float(sparse_scores[eligible_indices[i]])
            }
            for i in sparse_order
        ]

        query_tfidf = self.vectorizer.transform([query])
        query_dense = normalize(
            self.svd.transform(query_tfidf)
        )

        dense_scores = (
            self.dense_matrix[eligible_indices] @ query_dense.T
        ).ravel()

        dense_order = np.argsort(dense_scores)[::-1]

        dense_results = [
            {
                "document_id": eligible[i]["document_id"],
                "score": float(dense_scores[i])
            }
            for i in dense_order
        ]

        hybrid = self.reciprocal_rank_fusion(
            sparse_results,
            dense_results
        )

        return hybrid

    def graph_expand(self, hybrid_results, limit=10):
        """
        Expands results using the corpus's shared case_family_id.
        It does not assume that one judgment cites another.
        """
        expanded = []
        seen = set()

        starting_ids = [
            item["document_id"] for item in hybrid_results[:5]
        ]

        for item in hybrid_results[:5]:
            doc_id = item["document_id"]

            if doc_id not in seen:
                expanded.append({
                    **item,
                    "retrieval_source": "Hybrid"
                })
                seen.add(doc_id)

        for doc_id in starting_ids:
            source = self.document_map.get(doc_id, {})
            family_id = source.get("case_family_id")

            if not family_id:
                continue

            related = [
                doc for doc in self.documents
                if doc.get("case_family_id") == family_id
                and doc["document_id"] not in seen
            ]

            for doc in related:
                expanded.append({
                    "document_id": doc["document_id"],
                    "score": 0.0,
                    "retrieval_source": "Case-family graph"
                })
                seen.add(doc["document_id"])

                if len(expanded) >= limit:
                    return expanded[:limit]

        return expanded[:limit]

    def get_passage(self, document_id, query):
        doc = self.document_map.get(document_id)

        if not doc:
            return None

        text = doc.get("text", "")
        paragraphs = re.finditer(r"\S(?:.*?\S)?(?=\n\s*\n|\Z)", text, re.S)

        query_words = set(tokenize(query))
        best = None
        best_score = -1

        for match in paragraphs:
            raw_passage = match.group(0)
            leading = len(raw_passage) - len(raw_passage.lstrip())
            trailing = len(raw_passage) - len(raw_passage.rstrip())
            passage = raw_passage.strip()
            passage_words = set(tokenize(passage))
            score = len(query_words.intersection(passage_words))

            if score > best_score:
                best_score = score
                best = {
                    "text": passage,
                    "offset_start": match.start() + leading,
                    "offset_end": match.end() - trailing
                }

        if not best:
            best = {
                "text": text[:2000],
                "offset_start": 0,
                "offset_end": min(len(text), 2000)
            }

        best["pages"] = self.find_original_pages(
            doc, best["offset_start"], best["offset_end"]
        )

        return best

    def find_original_pages(self, doc, start, end):
        page_map = doc.get("page_map") or []
        pages = []

        for item in page_map:
            page_start = item.get("offset_start", 0)
            page_end = item.get("offset_end", 0)

            if start < page_end and end > page_start:
                pages.append(item.get("page"))

        return pages

    def search(self, question, graph_enabled=False, filters=None):
        hybrid = self.rank_documents(question, filters)

        if graph_enabled:
            results = self.graph_expand(hybrid)
        else:
            results = [
                {**item, "retrieval_source": "Hybrid"}
                for item in hybrid[:5]
            ]

        output = []

        for item in results:
            doc = self.document_map.get(item["document_id"], {})
            passage = self.get_passage(item["document_id"], question)

            output.append({
                **item,
                "title": doc.get("title", "Untitled document"),
                "court": doc.get("court", "Not specified"),
                "decision_date": doc.get("decision_date", "Not specified"),
                "case_family_id": doc.get("case_family_id"),
                "passage": passage
            })

        return output

