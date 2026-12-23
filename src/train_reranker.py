import json
import re
import pickle
import csv
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity


# --------------------------------------------------
# FILE PATHS
# --------------------------------------------------

TRAIN_FILE = Path("reports/reranker_training_pairs.jsonl")
DEV_FILE = Path("reports/reranker_validation_pairs.jsonl")
RETRIEVAL_FILE = Path("reports/retrieval_results.json")

DOCUMENT_FILE = Path(
    "../Applied_AI_Student_Pack/data/clean_corpus/documents.jsonl"
)

REFERENCE_FILE = Path(
    "../Applied_AI_Student_Pack/data/evaluation/retrieval_reference_passages.jsonl"
)

OUTPUT_DIR = Path("reports")
OUTPUT_DIR.mkdir(exist_ok=True)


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


train = load_jsonl(TRAIN_FILE)
dev = load_jsonl(DEV_FILE)
documents = load_jsonl(DOCUMENT_FILE)
references = load_jsonl(REFERENCE_FILE)

with open(RETRIEVAL_FILE, encoding="utf-8") as f:
    retrieval_results = json.load(f)


# --------------------------------------------------
# CHECK DATA AND FAMILY SEPARATION
# --------------------------------------------------

training_families = {
    p["passage_case_family_id"] for p in train
}

validation_families = {
    p["case_family_id"] for p in dev
}

training_questions = {p["question_id"] for p in train}

assert len(train) >= 60, "Need at least 60 training pairs."
assert len(training_questions) >= 10, "Need 10 training questions."
assert len(training_families) >= 5, "Need 5 training families."
assert len(validation_families) >= 5, "Need 5 validation families."
assert not (training_families & validation_families), (
    "Training and validation case families overlap!"
)
assert all(p["question_id"] not in {
    f"Q{i:02d}" for i in range(1, 11)
} for p in train), "Evaluation questions found in training data!"

print("Training pairs:", len(train))
print("Training questions:", len(training_questions))
print("Training families:", len(training_families))
print("Validation pairs:", len(dev))
print("Validation families:", len(validation_families))
print("Family separation: verified")


# --------------------------------------------------
# TEXT MATCHING FEATURES
# --------------------------------------------------

def tokens(text):
    return set(re.findall(r"\b[a-z0-9]+\b", text.lower()))


def make_features(vectorizer, question, passage):
    q_vec = vectorizer.transform([question])
    p_vec = vectorizer.transform([passage])

    similarity = float(cosine_similarity(q_vec, p_vec)[0, 0])

    q_tokens = tokens(question)
    p_tokens = tokens(passage)

    if q_tokens:
        overlap = len(q_tokens & p_tokens) / len(q_tokens)
    else:
        overlap = 0.0

    if p_tokens:
        jaccard = len(q_tokens & p_tokens) / len(q_tokens | p_tokens)
    else:
        jaccard = 0.0

    return [
        similarity,
        overlap,
        jaccard,
        np.log1p(len(passage)),
        np.log1p(len(question)),
    ]


# Fit vocabulary using training pairs only.
vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words="english",
    ngram_range=(1, 2),
    max_features=12000,
    sublinear_tf=True,
    min_df=1,
)

training_text = [
    p["question"] + " " + p["passage"]
    for p in train
]

vectorizer.fit(training_text)


def build_xy(records, validation=False):
    X = []
    y = []

    for p in records:
        family_field = "case_family_id" if validation else "passage_case_family_id"
        assert p.get(family_field)

        X.append(
            make_features(
                vectorizer,
                p["question"],
                p["passage"],
            )
        )
        y.append(int(p["relevance"]))

    return np.asarray(X), np.asarray(y)


X_train, y_train = build_xy(train)
X_dev, y_dev = build_xy(dev, validation=True)


# --------------------------------------------------
# METRICS
# --------------------------------------------------

def mrr_at_5(records, scores):
    grouped = {}

    for record, score in zip(records, scores):
        grouped.setdefault(record["question_id"], []).append(
            (float(score), int(record["relevance"]))
        )

    reciprocal_ranks = []

    for question_id, items in grouped.items():
        ranked = sorted(items, key=lambda x: x[0], reverse=True)[:5]

        reciprocal_rank = 0.0
        for rank, (_, relevance) in enumerate(ranked, start=1):
            if relevance == 1:
                reciprocal_rank = 1.0 / rank
                break

        reciprocal_ranks.append(reciprocal_rank)

    return float(np.mean(reciprocal_ranks))


# --------------------------------------------------
# TRAIN TWO CONFIGURATIONS
# --------------------------------------------------

models = {}
validation_results = {}

for name, c_value in [
    ("A_C0.1", 0.1),
    ("B_C1.0", 1.0),
]:
    model = LogisticRegression(
        C=c_value,
        max_iter=2000,
        class_weight="balanced",
        random_state=42,
    )

    model.fit(X_train, y_train)

    scores = model.predict_proba(X_dev)[:, 1]
    validation_mrr = mrr_at_5(dev, scores)

    models[name] = model
    validation_results[name] = validation_mrr

    print(f"\nConfiguration: {name}")
    print(f"Validation MRR@5: {validation_mrr:.4f}")


best_name = max(validation_results, key=validation_results.get)
best_model = models[best_name]

print("\nBest configuration:", best_name)

# Save the validation-selected reranker and its fitted vectorizer.
checkpoint = {
    "model": best_model,
    "vectorizer": vectorizer,
    "best_configuration": best_name,
    "validation_mrr_at_5": validation_results[best_name],
    "all_validation_results": validation_results,
    "settings": {
        "algorithm": "LogisticRegression",
        "configurations": {"A_C0.1": 0.1, "B_C1.0": 1.0},
        "class_weight": "balanced",
        "max_iter": 2000,
        "random_state": 42,
        "tfidf_ngram_range": (1, 2),
        "tfidf_max_features": 12000,
        "features": [
            "tfidf_cosine_similarity",
            "query_token_overlap",
            "jaccard_similarity",
            "log_passage_length",
            "log_question_length",
        ],
    },
}

with open(OUTPUT_DIR / "reranker_best.pkl", "wb") as f:
    pickle.dump(checkpoint, f)

# Save both configurations in a comparison table.
with open(
    OUTPUT_DIR / "reranker_config_comparison.csv",
    "w",
    newline="",
    encoding="utf-8",
) as f:
    writer = csv.writer(f)
    writer.writerow([
        "configuration",
        "C",
        "class_weight",
        "max_iter",
        "random_state",
        "validation_mrr_at_5",
        "selected",
    ])

    for name, c_value in [("A_C0.1", 0.1), ("B_C1.0", 1.0)]:
        writer.writerow([
            name,
            c_value,
            "balanced",
            2000,
            42,
            f"{validation_results[name]:.4f}",
            name == best_name,
        ])

print("Saved selected reranker checkpoint.")
print("Saved configuration comparison table.")


# --------------------------------------------------
# BASELINE VALIDATION MRR
# --------------------------------------------------

baseline_scores = []

for p in dev:
    features = make_features(
        vectorizer,
        p["question"],
        p["passage"],
    )
    baseline_scores.append(features[0])

baseline_mrr = mrr_at_5(dev, baseline_scores)
best_validation_mrr = validation_results[best_name]


# --------------------------------------------------
# PREPARE DOCUMENT LOOKUP
# --------------------------------------------------

document_lookup = {
    d["document_id"]: d
    for d in documents
}


def split_into_chunks(text, chunk_size=1400, overlap=250):
    paragraphs = [
        re.sub(r"\s+", " ", p).strip()
        for p in re.split(r"\n\s*\n", text)
        if p.strip()
    ]

    chunks = []

    for paragraph in paragraphs:
        if len(paragraph) <= chunk_size:
            chunks.append(paragraph)
        else:
            start = 0

            while start < len(paragraph):
                end = start + chunk_size
                chunks.append(paragraph[start:end])

                if end >= len(paragraph):
                    break

                start = end - overlap

    return chunks or [text[:chunk_size]]


def score_document(question, document):
    title = document.get("title", "")
    text = document.get("text", "")

    chunks = split_into_chunks(text)

    passages = [
        (title + ". " + chunk).strip()
        for chunk in chunks
    ]

    features = [
        make_features(vectorizer, question, passage)
        for passage in passages
    ]

    probabilities = best_model.predict_proba(
        np.asarray(features)
    )[:, 1]

    return float(np.max(probabilities))


# --------------------------------------------------
# HYBRID VS HYBRID + RERANKER
# --------------------------------------------------

reference_lookup = {
    r["query_id"]: {
        p["document_id"]
        for p in r["relevant_passages"]
    }
    for r in references
}

evaluation_rows = []
reranked_output = []

for result in retrieval_results:
    query_id = result["query_id"]
    question = result["question"]

    hybrid = result["hybrid"]
    relevant_ids = reference_lookup.get(query_id, set())

    baseline_ranked = [
        item["document_id"] for item in hybrid
    ]

    scored_documents = []

    for item in hybrid:
        doc_id = item["document_id"]

        if doc_id not in document_lookup:
            raise ValueError(f"Document not found: {doc_id}")

        score = score_document(
            question,
            document_lookup[doc_id],
        )

        scored_documents.append({
            "document_id": doc_id,
            "title": item.get("title", ""),
            "hybrid_score": item["score"],
            "reranker_score": score,
        })

    # Pure reranker ranking, retained for comparison.
    pure_reranked = sorted(
        scored_documents,
        key=lambda x: x["reranker_score"],
        reverse=True,
    )

    pure_reranked_ids = [
        item["document_id"] for item in pure_reranked
    ]

    # Rank-based fusion: 90% hybrid + 10% reranker.
    hybrid_positions = {
        item["document_id"]: rank
        for rank, item in enumerate(hybrid, start=1)
    }

    reranker_positions = {
        item["document_id"]: rank
        for rank, item in enumerate(pure_reranked, start=1)
    }

    for item in scored_documents:
        doc_id = item["document_id"]

        item["hybrid_rank"] = hybrid_positions[doc_id]
        item["reranker_rank"] = reranker_positions[doc_id]

        item["fusion_score"] = (
            0.90 / hybrid_positions[doc_id]
            + 0.10 / reranker_positions[doc_id]
        )

    reranked = sorted(
        scored_documents,
        key=lambda x: x["fusion_score"],
        reverse=True,
    )

    reranked_ids = [
        item["document_id"] for item in reranked
    ]

    # Store explicit ranks in prediction output.
    for rank, item in enumerate(pure_reranked, start=1):
        item["rank"] = rank

    for rank, item in enumerate(reranked, start=1):
        item["rank"] = rank

    def reciprocal_rank(ranked_ids):
        for rank, doc_id in enumerate(ranked_ids[:5], start=1):
            if doc_id in relevant_ids:
                return 1.0 / rank
        return 0.0

    hybrid_rr = reciprocal_rank(baseline_ranked)
    pure_reranked_rr = reciprocal_rank(pure_reranked_ids)
    reranked_rr = reciprocal_rank(reranked_ids)

    evaluation_rows.append({
        "query_id": query_id,
        "hybrid_reciprocal_rank": hybrid_rr,
        "pure_reranker_reciprocal_rank": pure_reranked_rr,
        "reranked_reciprocal_rank": reranked_rr,
        "relevant_documents": sorted(relevant_ids),
    })

    reranked_output.append({
        "query_id": query_id,
        "question": question,
        "best_configuration": best_name,
        "hybrid": scored_documents,
        "pure_reranker": pure_reranked,
        "hybrid_plus_reranker": reranked,
    })


# --------------------------------------------------
# FINAL EVALUATION
# --------------------------------------------------

hybrid_mrr = float(np.mean([
    r["hybrid_reciprocal_rank"]
    for r in evaluation_rows
]))

pure_reranker_mrr = float(np.mean([
    r["pure_reranker_reciprocal_rank"]
    for r in evaluation_rows
]))

reranked_mrr = float(np.mean([
    r["reranked_reciprocal_rank"]
    for r in evaluation_rows
]))

hybrid_recall = float(np.mean([
    len(
        set(
            item["document_id"]
            for item in retrieval_results[i]["hybrid"][:5]
        ) & reference_lookup.get(retrieval_results[i]["query_id"], set())
    ) / max(1, len(reference_lookup.get(retrieval_results[i]["query_id"], set())))
    for i in range(len(retrieval_results))
]))

reranked_recall = float(np.mean([
    len(
        set(
            item["document_id"]
            for item in reranked_output[i]["hybrid_plus_reranker"][:5]
        ) & reference_lookup.get(reranked_output[i]["query_id"], set())
    ) / max(1, len(reference_lookup.get(reranked_output[i]["query_id"], set())))
    for i in range(len(reranked_output))
]))


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

with open(
    OUTPUT_DIR / "reranker_evaluation.json",
    "w",
    encoding="utf-8",
) as f:
    json.dump({
        "validation": {
            "baseline_mrr_at_5": baseline_mrr,
            "configuration_mrr_at_5": validation_results,
            "best_configuration": best_name,
            "best_validation_mrr_at_5": best_validation_mrr,
        },
        "retrieval_evaluation": {
            "hybrid_mrr_at_5": hybrid_mrr,
            "pure_reranker_mrr_at_5": pure_reranker_mrr,
            "hybrid_plus_reranker_mrr_at_5": reranked_mrr,
            "hybrid_recall_at_5": hybrid_recall,
            "hybrid_plus_reranker_recall_at_5": reranked_recall,
            "per_query": evaluation_rows,
        },
    }, f, indent=2, ensure_ascii=False)


with open(
    OUTPUT_DIR / "hybrid_reranked_results.json",
    "w",
    encoding="utf-8",
) as f:
    json.dump(reranked_output, f, indent=2, ensure_ascii=False)


with open(
    OUTPUT_DIR / "reranker_evaluation.txt",
    "w",
    encoding="utf-8",
) as f:
    f.write("TASK 3 - PASSAGE RERANKER EVALUATION\n\n")
    f.write(f"Training pairs: {len(train)}\n")
    f.write(f"Training questions: {len(training_questions)}\n")
    f.write(f"Training case families: {len(training_families)}\n")
    f.write(f"Validation pairs: {len(dev)}\n")
    f.write(f"Validation case families: {len(validation_families)}\n\n")

    f.write("Validation configurations:\n")
    for name, score in validation_results.items():
        f.write(f"{name}: MRR@5 = {score:.4f}\n")

    f.write(f"\nBaseline validation MRR@5: {baseline_mrr:.4f}\n")
    f.write(f"Best configuration: {best_name}\n")
    f.write(f"Best validation MRR@5: {best_validation_mrr:.4f}\n\n")

    f.write("Retrieval ranking comparison:\n")
    f.write(f"Hybrid MRR@5: {hybrid_mrr:.4f}\n")
    f.write(f"Pure reranker MRR@5: {pure_reranker_mrr:.4f}\n")
    f.write(f"Hybrid + reranker fusion MRR@5: {reranked_mrr:.4f}\n")
    f.write(f"Hybrid Recall@5: {hybrid_recall:.4f}\n")
    f.write(f"Hybrid + reranker fusion Recall@5: {reranked_recall:.4f}\n\n")

    f.write("Per-query reciprocal ranks:\n")
    for row in evaluation_rows:
        f.write(
            f'{row["query_id"]}: '
            f'Hybrid={row["hybrid_reciprocal_rank"]:.4f}, '
            f'PureReranker={row["pure_reranker_reciprocal_rank"]:.4f}, '
            f'HybridFusion={row["reranked_reciprocal_rank"]:.4f}\n'
        )

    f.write(
        "\nCaution: retrieval reference labels are known positive anchors, "
        "not exhaustive relevance judgments. Metrics measure retrieval "
        "of supplied reference documents, not legal-answer correctness.\n"
    )

print("\n========================================")
print("TASK 3 RERANKER EVALUATION COMPLETED")
print("========================================")
print(f"Best configuration: {best_name}")
print(f"Validation MRR@5: {best_validation_mrr:.4f}")
print(f"Hybrid MRR@5: {hybrid_mrr:.4f}")
print(f"Pure reranker MRR@5: {pure_reranker_mrr:.4f}")
print(f"Hybrid + reranker fusion MRR@5: {reranked_mrr:.4f}")
print(f"Hybrid Recall@5: {hybrid_recall:.4f}")
print(f"Reranked Recall@5: {reranked_recall:.4f}")
print("\nSaved:")
print("reports/reranker_evaluation.txt")
print("reports/reranker_evaluation.json")
print("reports/hybrid_reranked_results.json")
