# VaidhAI - An Evidence-Grounded AI Assistant for Legal Document Analysis

Vaidh is a local applied AI application that helps users review legal documents, compare conflicting statements, search legal case records, and verify claims against their original evidence.

Its main goal is to make legal document analysis more transparent by connecting results to their sources, preserving document versions, and keeping client information separated.

## Key features

- **PDF processing:** Extracts text using PyMuPDF, with OCR support for English and Hindi documents.
- **Entity extraction:** Identifies important information such as amounts, dates, organizations, and legal references.
- **Legal research:** Combines BM25, TF-IDF/SVD retrieval, and Reciprocal Rank Fusion.
- **Evidence graph:** Explores relationships between queries, passages, judgments, and case references.
- **Passage reranking:** Trains and compares two relevance-model configurations.
- **Claim checking:** Identifies supported, unsupported, conflicting, and insufficiently evidenced claims.
- **Meeting intelligence:** Uses a trained contextual classifier to identify meeting roles and generate source-linked minutes.
- **Client isolation:** Separates documents, meetings, and cached results by client matter.

## Technology stack

Python · Streamlit · PyMuPDF · Tesseract OCR · spaCy · NumPy · pandas · scikit-learn

## Setup and run

**Requirements:** Python, pip, and the supplied assessment dataset. Tesseract with English and Hindi language data is required for the native OCR workflow.

From the project root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

On Windows, activate the environment using:

```powershell
.\.venv\Scripts\Activate.ps1
```

Place the supplied `data/` directory in the repository root, preserving its original structure.

## Project structure

```text
vaidh_app/
├── app.py
├── requirements.txt
├── README.md
├── src/
├── models/
├── reports/
└── data/
    ├── clean_corpus/
    ├── raw_pdfs/
    ├── matters/
    ├── meetings/
    ├── evaluation/
    └── references/
```

- `src/` – Processing, retrieval, claim checking, training, and evaluation code.
- `models/` – Saved model checkpoints.
- `reports/` – Evaluation results, predictions, and logs.
- `data/` – Supplied legal corpus, documents, transcripts, and evaluation fixtures.

## Evaluation results

### Legal retrieval

The shared corpus contains 244 records and approximately one million words.

| Method | Recall@5 | MRR@5 |
|---|---:|---:|
| BM25 | 0.95 | 0.95 |
| TF-IDF/SVD | 1.00 | 0.875 |
| Hybrid RRF | 1.00 | 0.90 |

### Passage reranker

Two logistic-regression configurations were evaluated on held-out case families.

| Configuration | Validation MRR@5 |
|---|---:|
| A (C = 0.1) | 0.8667 |
| B (C = 1.0) | 0.9000 |

Pure reranking achieved MRR@5 of 0.625, while hybrid-plus-reranker fusion restored the baseline MRR@5 of 0.900. The experiment showed that reranking did not improve the existing hybrid system.

### Meeting classifier

The model was trained using 80 transcripts and evaluated on 10 public evaluation transcripts.

| Metric | Result |
|---|---:|
| Accuracy | 0.5905 |
| Macro-F1 | 0.5912 |

### Other checks

- OCR overall character error rate: 1.59% on the controlled English and Hindi scan samples.
- Claim checker: 9 of 9 supplied test cases matched expected decisions.
- Client isolation: Scenario tests verified separation of Client A and Client B documents and meeting information.

These results apply to the supplied evaluation datasets and should not be interpreted as guarantees of general legal accuracy.

## Training and evaluation

The main scripts are located in `src/`.

```bash
python src/create_reranker_training_pairs.py
python src/create_reranker_validation_pairs.py
python src/prepare_reranker_passages.py
python src/prepare_reranker_dev.py
python src/train_reranker.py

python src/train_meeting_classifier.py
python src/compare_meeting_models.py
python src/evaluate_meeting_classifier.py
```

Use the supplied training and development splits. Keep public evaluation data separate from training.

Evaluation outputs are stored in `reports/`. The saved meeting classifier is `models/meeting_role_classifier.pkl`.

## Limitations

- Hindi named-entity extraction is limited.
- Retrieval evaluation uses a small set of supplied questions.
- The passage reranker did not outperform the hybrid baseline.
- Meeting classification performance varies across labels.
- Claim checking and generated meeting minutes require human review.

Vaidh is an applied AI prototype for evidence organization and legal document research, not a replacement for professional legal judgment.

## Responsible development

The project uses established open-source libraries and locally executed models and tools. AI tools were used for development assistance, debugging, and documentation.

**Core principle: Every important result should be traceable to its supporting evidence.**
_
