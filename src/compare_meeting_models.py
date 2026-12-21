import json
import pickle
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report

BASE = Path("../Applied_AI_Student_Pack/data/meetings")


def load_data(filename):
    with open(BASE / filename, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def prepare(records):
    X, y = [], []

    for meeting in records:
        spans = meeting["spans"]

        for i, span in enumerate(spans):
            previous = spans[i - 1]["text"] if i > 0 else ""
            following = spans[i + 1]["text"] if i + 1 < len(spans) else ""

            X.append(
                f"SPEAKER: {span['speaker']} "
                f"PREVIOUS: {previous} "
                f"CURRENT: {span['text']} "
                f"NEXT: {following}"
            )
            y.append(span["label"])

    return X, y


train = load_data("train.jsonl")
dev = load_data("dev.jsonl")

X_train, y_train = prepare(train)
X_dev, y_dev = prepare(dev)

features = FeatureUnion([
    ("word", TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=2,
        max_features=40000,
        sublinear_tf=True
    )),
    ("character", TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=2,
        max_features=30000,
        sublinear_tf=True
    ))
])

print("Creating features...")
A = features.fit_transform(X_train)
B = features.transform(X_dev)

configs = [
    (0.1, None),
    (0.5, None),
    (1.0, None),
    (2.0, None),
    (0.1, "balanced"),
    (0.5, "balanced"),
    (1.0, "balanced"),
    (2.0, "balanced")
]

results = []
best = None

print("\nComparing models...")

for C, balance in configs:
    model = LogisticRegression(
        C=C,
        class_weight=balance,
        max_iter=3000,
        random_state=42
    )

    model.fit(A, y_train)
    predictions = model.predict(B)

    accuracy = accuracy_score(y_dev, predictions)
    macro_f1 = f1_score(
        y_dev, predictions, average="macro", zero_division=0
    )

    print(
        f"C={C:<4} class_weight={str(balance):<9} "
        f"Accuracy={accuracy:.4f} Macro-F1={macro_f1:.4f}"
    )

    results.append((macro_f1, accuracy, C, balance, model))

    if best is None or macro_f1 > best[0]:
        best = results[-1]

macro_f1, accuracy, C, balance, model = best

print("\n" + "=" * 55)
print("BEST DEVELOPMENT CONFIGURATION")
print("=" * 55)
print("C:", C)
print("Class weight:", balance)
print(f"Accuracy: {accuracy:.4f}")
print(f"Macro-F1: {macro_f1:.4f}")

predictions = model.predict(B)

print("\nPer-class report:")
print(classification_report(
    y_dev,
    predictions,
    zero_division=0
))

with open("models/meeting_role_classifier.pkl", "wb") as f:
    pickle.dump({
        "features": features,
        "model": model,
        "labels": sorted(set(y_train)),
        "C": C,
        "class_weight": balance
    }, f)

print("\nBest model saved.")
