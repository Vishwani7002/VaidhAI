import json
import pickle
from pathlib import Path
from collections import Counter

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)

BASE = Path("../Applied_AI_Student_Pack/data/meetings")
REPORTS = Path("reports")
MODELS = Path("models")

REPORTS.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)


def load_dataset(filename):
    records = []

    with open(BASE / filename, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    return records


def prepare_examples(records):
    examples = []
    labels = []

    for meeting in records:
        spans = meeting["spans"]

        for i, span in enumerate(spans):
            previous_text = (
                spans[i - 1]["text"] if i > 0 else ""
            )
            next_text = (
                spans[i + 1]["text"]
                if i + 1 < len(spans) else ""
            )

            example = (
                "SPEAKER: " + span["speaker"] +
                " PREVIOUS: " + previous_text +
                " CURRENT: " + span["text"] +
                " NEXT: " + next_text
            )

            examples.append(example)
            labels.append(span["label"])

    return examples, labels


print("Loading meeting datasets...")

train_records = load_dataset("train.jsonl")
dev_records = load_dataset("dev.jsonl")

X_train, y_train = prepare_examples(train_records)
X_dev, y_dev = prepare_examples(dev_records)

label_names = sorted(set(y_train))

print("Training meetings:", len(train_records))
print("Training spans:", len(X_train))
print("Development meetings:", len(dev_records))
print("Development spans:", len(X_dev))
print("Number of labels:", len(label_names))

if len(label_names) != 12:
    raise ValueError("Expected exactly 12 training labels.")

print("\nTraining label distribution:")
for label, count in sorted(Counter(y_train).items()):
    print(f"{label}: {count}")

print("\nBuilding TF-IDF features...")

features = FeatureUnion([
    (
        "word",
        TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            min_df=2,
            max_features=40000,
            sublinear_tf=True
        )
    ),
    (
        "character",
        TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=2,
            max_features=30000,
            sublinear_tf=True
        )
    )
])

X_train_features = features.fit_transform(X_train)
X_dev_features = features.transform(X_dev)

print("Training classifier...")

model = LogisticRegression(
    C=2.0,
    class_weight="balanced",
    max_iter=3000,
    random_state=42
)

model.fit(X_train_features, y_train)

print("Predicting development labels...")

predictions = model.predict(X_dev_features)

accuracy = accuracy_score(y_dev, predictions)
macro_f1 = f1_score(
    y_dev,
    predictions,
    labels=label_names,
    average="macro",
    zero_division=0
)

report = classification_report(
    y_dev,
    predictions,
    labels=label_names,
    target_names=label_names,
    zero_division=0
)

print("\n" + "=" * 55)
print("MEETING ROLE CLASSIFIER - DEVELOPMENT RESULTS")
print("=" * 55)

print(f"Accuracy: {accuracy:.4f}")
print(f"Macro-F1: {macro_f1:.4f}")

print("\nPer-class results:")
print(report)

with open(MODELS / "meeting_role_classifier.pkl", "wb") as f:
    pickle.dump(
        {
            "features": features,
            "model": model,
            "labels": label_names
        },
        f
    )

with open(REPORTS / "meeting_classifier_dev.txt", "w") as f:
    f.write("TASK 4 - MEETING ROLE CLASSIFICATION\n\n")
    f.write(f"Training meetings: {len(train_records)}\n")
    f.write(f"Training spans: {len(X_train)}\n")
    f.write(f"Development meetings: {len(dev_records)}\n")
    f.write(f"Development spans: {len(X_dev)}\n")
    f.write(f"Number of labels: {len(label_names)}\n")
    f.write(f"Accuracy: {accuracy:.4f}\n")
    f.write(f"Macro-F1: {macro_f1:.4f}\n\n")
    f.write("Per-class classification report:\n")
    f.write(report)

print("\nModel saved: models/meeting_role_classifier.pkl")
print("Report saved: reports/meeting_classifier_dev.txt")
print("\nDevelopment evaluation completed.")
print("Public evaluation dataset was not used." )
