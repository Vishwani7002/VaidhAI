
import json
import re
import math
from pathlib import Path
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize


# --------------------------------------------------
# PATHS
# --------------------------------------------------

BASE = Path.home() / "Vaidh_Project" / "Applied_AI_Student_Pack" / "data"

CORPUS_FILE = BASE / "clean_corpus" / "documents.jsonl"
QUERY_FILE = BASE / "evaluation" / "retrieval_queries.jsonl"
REFERENCE_FILE = BASE / "evaluation" / "retrieval_reference_passages.jsonl"

INPUT_FILE = Path("reports/assignment_extracted_pages.jsonl")

OUTPUT_DIR = Path("reports")
OUTPUT_DIR.mkdir(exist_ok=True)

RESULT_FILE = OUTPUT_DIR / "retrieval_results.json"
METRIC_FILE = OUTPUT_DIR / "retrieval_evaluation.txt"


# --------------------------------------------------
# LOAD JSONL
# --------------------------------------------------

def load_jsonl(path):
    records = []

    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    return records


# --------------------------------------------------
# TOKENIZATION
# --------------------------------------------------

def tokenize(text):
    return re.findall(r"(?u)\b\w+\b", text.lower())


# --------------------------------------------------
# BM25 SPARSE RETRIEVAL
# --------------------------------------------------

class BM25:

    def __init__(self, documents, k1=1.5, b=0.75):
        self.documents = documents
        self.k1 = k1
        self.b = b

        self.tokenized = [tokenize(doc) for doc in documents]

        self.doc_lengths = [
            len(tokens) for tokens in self.tokenized
        ]

        self.avg_length = (
            sum(self.doc_lengths) / len(self.doc_lengths)
            if self.doc_lengths else 0
        )

        self.doc_frequency = Counter()

        for tokens in self.tokenized:
            for word in set(tokens):
                self.doc_frequency[word] += 1

        self.total_docs = len(documents)

    def score(self, query):

        query_tokens = tokenize(query)
        scores = []

        for tokens, doc_length in zip(
            self.tokenized, self.doc_lengths
        ):

            frequencies = Counter(tokens)
            score = 0.0

            for word in query_tokens:

                frequency = frequencies[word]

                if frequency == 0:
                    continue

                df = self.doc_frequency[word]

                idf = math.log(
                    1 + (
                        self.total_docs - df + 0.5
                    ) / (df + 0.5)
                )

                denominator = frequency + self.k1 * (
                    1 - self.b
                    + self.b * doc_length / self.avg_length
                )

                score += idf * (
                    frequency * (self.k1 + 1)
                ) / denominator

            scores.append(score)

        return np.array(scores)


# --------------------------------------------------
# FILTER DOCUMENTS
# --------------------------------------------------

def apply_filters(documents, query):

    filtered = []

    for doc in documents:

        if query.get("court"):
            if doc.get("court") != query["court"]:
                continue

        if query.get("decision_date_to"):
            date = doc.get("decision_date")

            if not date or date > query["decision_date_to"]:
                continue

        if query.get("document_type"):
            if doc.get("document_type") != query["document_type"]:
                continue

        filtered.append(doc)

    return filtered


# --------------------------------------------------
# Q10: LOAD MATTER A PETITION AS SEARCH INPUT
# --------------------------------------------------

def load_petition_text():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            "Missing reports/assignment_extracted_pages.jsonl. "
            "Run the PDF extraction step first."
        )

    records = load_jsonl(INPUT_FILE)

    petition_pages = [
        r["text"]
        for r in records
        if Path(r["source_file"]).name == "petition.pdf"
        and "matter-a" in r["source_path"]
    ]

    if not petition_pages:
        raise ValueError(
            "Matter A petition was not found in extracted pages."
        )

    return "\n".join(petition_pages)


# --------------------------------------------------
# RANKING HELPERS
# --------------------------------------------------

def ranking(scores, documents):

    indices = np.argsort(scores)[::-1]

    return [
        {
            "document_id": documents[i]["document_id"],
            "title": documents[i].get("title", ""),
            "score": float(scores[i])
        }
        for i in indices
    ]


def reciprocal_rank_fusion(
    bm25_results,
    dense_results,
    k=60
):

    fused = {}

    for results in [bm25_results, dense_results]:

        for rank, result in enumerate(results, start=1):

            doc_id = result["document_id"]

            fused[doc_id] = (
                fused.get(doc_id, 0)
                + 1 / (k + rank)
            )

    return sorted(
        [
            {
                "document_id": doc_id,
                "score": score
            }
            for doc_id, score in fused.items()
        ],
        key=lambda x: x["score"],
        reverse=True
    )


# --------------------------------------------------
# EVALUATION
# --------------------------------------------------

def evaluate(results, references):

    reference_map = {
        r["query_id"]: {
            p["document_id"]
            for p in r["relevant_passages"]
        }
        for r in references
    }

    metrics = {}

    for method in ["bm25", "dense", "hybrid"]:

        total_recall = 0.0
        total_mrr = 0.0

        for result in results:

            qid = result["query_id"]
            relevant = reference_map.get(qid, set())

            if not relevant:
                continue

            retrieved = [
                item["document_id"]
                for item in result[method][:5]
            ]

            found = set(retrieved) & relevant

            recall = len(found) / len(relevant)

            reciprocal_rank = 0.0

            for rank, doc_id in enumerate(retrieved, start=1):
                if doc_id in relevant:
                    reciprocal_rank = 1 / rank
                    break

            total_recall += recall
            total_mrr += reciprocal_rank

        count = len(reference_map)

        metrics[method] = {
            "Recall@5": total_recall / count,
            "MRR@5": total_mrr / count
        }

    return metrics


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("=" * 55)
    print("TASK 2 - HYBRID RETRIEVAL")
    print("=" * 55)

    documents = load_jsonl(CORPUS_FILE)
    queries = load_jsonl(QUERY_FILE)
    references = load_jsonl(REFERENCE_FILE)

    print("Corpus documents:", len(documents))
    print("Evaluation questions:", len(queries))
    print("Relevant reference passages:",
          sum(len(r["relevant_passages"]) for r in references))

    # Fit TF-IDF and SVD once on the public corpus.
    print("\nBuilding dense semantic representation...")

    corpus_texts = [doc["text"] for doc in documents]

    vectorizer = TfidfVectorizer(
        max_features=50000,
        min_df=2,
        max_df=0.95,
        ngram_range=(1, 2),
        sublinear_tf=True,
        stop_words="english"
    )

    tfidf_matrix = vectorizer.fit_transform(corpus_texts)

    components = min(
        100,
        len(documents) - 1,
        tfidf_matrix.shape[1] - 1
    )

    if components < 1:
        raise ValueError("Not enough features for SVD.")

    svd = TruncatedSVD(
        n_components=components,
        n_iter=7,
        random_state=42
    )

    dense_matrix = svd.fit_transform(tfidf_matrix)
    dense_matrix = normalize(dense_matrix)

    print("TF-IDF features:", tfidf_matrix.shape[1])
    print("SVD dimensions:", components)

    # BM25 index
    bm25_index = BM25(corpus_texts)

    petition_text = None
    all_results = []

    for query in queries:

        qid = query["query_id"]

        print("\nProcessing", qid)

        # Apply public corpus metadata filters.
        eligible = apply_filters(documents, query)

        if not eligible:
            print("WARNING: No documents match the filters.")
            continue

        eligible_ids = {
            doc["document_id"] for doc in eligible
        }

        eligible_indices = [
            i for i, doc in enumerate(documents)
            if doc["document_id"] in eligible_ids
        ]

        # Ordinary question text
        search_text = query["question"]

        # Q10: use Matter A petition as additional search context.
        if query.get("input_document_id") == "matter-a-petition":

            if petition_text is None:
                petition_text = load_petition_text()

            search_text += "\n" + petition_text

        # BM25
        bm25_scores = bm25_index.score(search_text)

        bm25_results = ranking(
            bm25_scores[eligible_indices],
            eligible
        )

        # Dense latent-semantic retrieval
        query_tfidf = vectorizer.transform([search_text])
        query_dense = normalize(
            svd.transform(query_tfidf)
        )

        dense_scores = (
            dense_matrix[eligible_indices] @ query_dense.T
        ).ravel()

        dense_results = ranking(
            dense_scores,
            eligible
        )

        # Hybrid RRF
        hybrid_results = reciprocal_rank_fusion(
            bm25_results,
            dense_results
        )

        # Add titles to hybrid results.
        title_map = {
            doc["document_id"]: doc.get("title", "")
            for doc in eligible
        }

        for item in hybrid_results:
            item["title"] = title_map.get(
                item["document_id"], ""
            )

        result = {
            "query_id": qid,
            "question": query["question"],
            "eligible_documents": len(eligible),
            "bm25": bm25_results[:5],
            "dense": dense_results[:5],
            "hybrid": hybrid_results[:5]
        }

        all_results.append(result)

        print("Eligible documents:", len(eligible))

        print("Hybrid top 3:")
        for item in hybrid_results[:3]:
            print(
                " ",
                item["document_id"],
                "-",
                item["title"]
            )

    # Evaluate using the supplied positive reference passages.
    metrics = evaluate(all_results, references)

    # Save detailed results.
    with open(RESULT_FILE, "w", encoding="utf-8") as f:
        json.dump(
            all_results,
            f,
            ensure_ascii=False,
            indent=2
        )

    # Save evaluation report.
    with open(METRIC_FILE, "w", encoding="utf-8") as f:

        f.write("TASK 2 - RETRIEVAL EVALUATION\n")
        f.write("=" * 45 + "\n\n")

        f.write("Corpus documents: 244\n")
        f.write("Evaluation questions: 10\n")
        f.write("Retrieval methods: BM25, LSA dense, Hybrid RRF\n\n")

        for method, values in metrics.items():

            f.write(method.upper() + "\n")
            f.write(
                f"Recall@5: {values['Recall@5']:.4f}\n"
            )
            f.write(
                f"MRR@5: {values['MRR@5']:.4f}\n\n"
            )

    print("\n" + "=" * 55)
    print("EVALUATION RESULTS")
    print("=" * 55)

    for method, values in metrics.items():

        print("\n", method.upper())
        print("Recall@5:", round(values["Recall@5"], 4))
        print("MRR@5:", round(values["MRR@5"], 4))

    print("\nResults saved to:", RESULT_FILE)
    print("Metrics saved to:", METRIC_FILE)
    print("\nTask 2 retrieval completed.")


if __name__ == "__main__":
    main()

