import json
import pickle
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

BASE = Path("../Applied_AI_Student_Pack/data/meetings")
REPORTS = Path("reports")


def load_dataset():
    records = []

    with open(BASE / "public_eval.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    return records


def prepare(records):
    examples = []
    actual = []
    meeting_ids = []

    for meeting in records:
        spans = meeting["spans"]

        for i, span in enumerate(spans):
            previous = spans[i - 1]["text"] if i > 0 else ""
            following = spans[i + 1]["text"] if i + 1 < len(spans) else ""

            examples.append(
                f"SPEAKER: {span['speaker']} "
                f"PREVIOUS: {previous} "
                f"CURRENT: {span['text']} "
                f"NEXT: {following}"
            )

            actual.append(span["label"])
            meeting_ids.append(meeting["meeting_id"])

    return examples, actual, meeting_ids


print("Loading saved classifier...")

with open("models/meeting_role_classifier.pkl", "rb") as f:
    saved = pickle.load(f)

features = saved["features"]
model = saved["model"]
labels = saved["labels"]

records = load_dataset()

X, y_true, meeting_ids = prepare(records)

print("Public evaluation meetings:", len(records))
print("Public evaluation spans:", len(X))

X_features = features.transform(X)
y_pred = model.predict(X_features)

accuracy = accuracy_score(y_true, y_pred)
macro_f1 = f1_score(
    y_true,
    y_pred,
    labels=labels,
    average="macro",
    zero_division=0
)

report = classification_report(
    y_true,
    y_pred,
    labels=labels,
    target_names=labels,
    zero_division=0
)

matrix = confusion_matrix(y_true, y_pred, labels=labels)

print("\n" + "=" * 55)
print("PUBLIC EVALUATION RESULTS")
print("=" * 55)
print(f"Accuracy: {accuracy:.4f}")
print(f"Macro-F1: {macro_f1:.4f}")

print("\nPer-class metrics:")
print(report)

print("\nConfusion matrix (rows=true, columns=predicted):")
print("Labels:", labels)
for row in matrix:
    print(row.tolist())

# Separate Matter A evaluation
matter_a_indices = [
    i for i, meeting_id in enumerate(meeting_ids)
    if meeting_id == "matter-a-meeting"
]

if matter_a_indices:
    a_true = [y_true[i] for i in matter_a_indices]
    a_pred = [y_pred[i] for i in matter_a_indices]

    print("\nMatter A meeting evaluation:")
    print("Spans:", len(a_true))
    print(f"Accuracy: {accuracy_score(a_true, a_pred):.4f}")
    print(
        f"Macro-F1: {f1_score(a_true, a_pred, labels=labels, average='macro', zero_division=0):.4f}"
    )

REPORTS.mkdir(exist_ok=True)

with open(REPORTS / "meeting_classifier_public_eval.txt", "w") as f:
    f.write("TASK 4 - PUBLIC MEETING ROLE EVALUATION\n\n")
    f.write(f"Evaluation meetings: {len(records)}\n")
    f.write(f"Evaluation spans: {len(X)}\n")
    f.write(f"Accuracy: {accuracy:.4f}\n")
    f.write(f"Macro-F1: {macro_f1:.4f}\n\n")
    f.write("Per-class metrics:\n")
    f.write(report)
    f.write("\nConfusion matrix (rows=true, columns=predicted):\n")
    f.write(f"Labels: {labels}\n")
    for row in matrix:
        f.write(str(row.tolist()) + "\n")

    if matter_a_indices:
        f.write("\nMatter A meeting:\n")
        f.write(f"Spans: {len(a_true)}\n")
        f.write(f"Accuracy: {accuracy_score(a_true, a_pred):.4f}\n")
        f.write(
            f"Macro-F1: {f1_score(a_true, a_pred, labels=labels, average='macro', zero_division=0):.4f}\n"
        )

print("\nReport saved: reports/meeting_classifier_public_eval.txt")
print("Model was not retrained.")
print("Public evaluation completed.")
