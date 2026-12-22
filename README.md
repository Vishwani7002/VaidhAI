# Vaidh – Applied AI Legal Document Assistant

## 1. Project Overview

Vaidh is a local AI-assisted legal document analysis application developed as part of the Applied AI assignment.

The system provides document processing, OCR, entity extraction, legal document retrieval, passage reranking, claim checking, meeting-role classification, and client-specific document handling.

The application is built using Python and Streamlit. It is designed to run locally without requiring paid APIs or personal cloud accounts.

### Main Features of VAIDH

- PDF text extraction and OCR for English and Hindi.
- Named entity extraction for legal documents.
- Sparse and dense-style retrieval using BM25 and TF-IDF with Latent Semantic Analysis (LSA).
- Hybrid retrieval using Reciprocal Rank Fusion (RRF).
- Passage relevance reranking.
- Evidence graph generation.
- Rules-based legal claim checking.
- Meeting-role classification.
- Extractive meeting minutes generation.
- Client-specific document and meeting isolation.
- Document version handling and matter-specific caching.
- Failure simulation and evaluation reporting.

## 2. Project Structure

```text
vaidh_app/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── src/
│   ├── pdf_processor.py
│   ├── process_assignment_pdfs.py
│   ├── entity_extractor.py
│   ├── deduplicate_entities.py
│   ├── retrieval.py
│   ├── evidence_graph.py
│   ├── prepare_reranker_passages.py
│   ├── prepare_reranker_dev.py
│   ├── create_reranker_training_pairs.py
│   ├── create_reranker_validation_pairs.py
│   ├── train_reranker.py
│   ├── train_meeting_classifier.py
│   ├── compare_meeting_models.py
│   ├── evaluate_meeting_classifier.py
│   ├── evaluate_ocr.py
│   ├── claim_checker.py
│   └── scenario_manager.py
│
├── models/
│   └── meeting_role_classifier.pkl
│
├── reports/
│   ├── assignment_extracted_pages.jsonl
│   ├── entities.jsonl
│   ├── entities_deduplicated.jsonl
│   ├── retrieval_results.json
│   ├── retrieval_evaluation.txt
│   ├── evidence_graph.json
│   ├── reranker_training_pairs.jsonl
│   ├── reranker_validation_pairs.jsonl
│   ├── reranker_evaluation.json
│   ├── reranker_evaluation.txt
│   ├── meeting_classifier_dev.txt
│   ├── meeting_classifier_public_eval.txt
│   ├── claim_checker_report.txt
│   ├── ocr_evaluation_results.txt
│   ├── scenario_results.json
│   └── other evaluation outputs
│
└── data/
    └── [supplied assignment data is stored separately]
```

The `data/` directory shown above refers to the supplied dataset structure. The original dataset pack is maintained separately from the application repository.

## 3. Requirements

### Software

- Linux or another supported operating system.
- Python 3.14 (development environment).
- pip.
- Git.
- Tesseract OCR.
- English and Hindi Tesseract language data.
- Streamlit.

### Python Libraries

| Dependency | Purpose |
|---|---|
| streamlit | Web application |
| pymupdf | PDF text extraction |
| pytesseract | OCR integration |
| pillow | Image processing |
| pandas | Data handling |
| numpy | Numerical computation |
| scikit-learn | Machine learning and retrieval |
| matplotlib | Visualisation |
| spacy | English NLP and entity extraction |

### System Dependencies

On Ubuntu/Debian:

```bash
sudo apt update
sudo apt install tesseract-ocr
sudo apt install tesseract-ocr-eng
sudo apt install tesseract-ocr-hin
```

Verify OCR installation:

```bash
tesseract --version
tesseract --list-langs
```

## 4. Installation

Clone the application repository:

```bash
git clone https://github.com/Vishwani7002/VaidhAI.git
cd vaidh_app
```

Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Upgrade pip:

```bash
python -m pip install --upgrade pip
```

Install Python dependencies:

```bash
pip install -r requirements.txt
```

Install spaCy if it is not already listed in `requirements.txt`:

```bash
pip install spacy
```

Download the English spaCy model:

```bash
python -m spacy download en_core_web_sm
```

Verify the installation:

```bash
python -c "import streamlit, fitz, pytesseract, spacy, sklearn, numpy, pandas"
```

**Note:** Add `spacy` to `requirements.txt` because the entity extraction implementation uses it. Tesseract and its language packs are system dependencies and must be installed separately.

## 5. Dataset Placement

The application expects the supplied assignment dataset pack to be available alongside the application directory.

Expected layout:

```text
Vaidh_Project/
│
├── vaidh_app/
│   ├── app.py
│   ├── src/
│   ├── models/
│   └── reports/
│
└── Applied_AI_Student_Pack/
    └── data/
        ├── raw_pdfs/
        ├── clean_corpus/
        ├── references/
        ├── meetings/
        └── matters/
```

Keep the supplied dataset structure and filenames unchanged.

The application uses paths relative to the project and dataset directories. If the dataset is placed elsewhere, update the corresponding data paths in the source configuration.

Do not upload confidential client data, credentials, or private documents to a public repository.

## 6. PDF Processing and Index Preparation

Activate the virtual environment and move to the application directory:

```bash
cd vaidh_app
source .venv/bin/activate
```

Process the assignment PDFs:

```bash
python src/process_assignment_pdfs.py
```

This extracts the selected statutory pages, controlled OCR scans, and client document pages.

The extracted page data is saved in:

```text
reports/assignment_extracted_pages.jsonl
```

Run entity extraction:

```bash
python src/entity_extractor.py
```

Run entity deduplication:

```bash
python src/deduplicate_entities.py
```

The retrieval pipeline reads the supplied clean corpus:

```text
Applied_AI_Student_Pack/data/clean_corpus/documents.jsonl
```

Run retrieval:

```bash
python src/retrieval.py
```

The retrieval implementation constructs its sparse and latent-semantic representations from the corpus during execution. It uses BM25 and TF-IDF with Truncated SVD rather than a separately downloaded neural embedding model.

The retrieval outputs are written to the `reports/` directory.

## 7. Reranker Training and Reproduction

The reranker uses a lightweight scikit-learn classification approach to estimate passage relevance.

### Training data preparation

Prepare training passages:

```bash
python src/prepare_reranker_passages.py
```

Prepare validation passages:

```bash
python src/prepare_reranker_dev.py
```

Create training pairs:

```bash
python src/create_reranker_training_pairs.py
```

Create validation pairs:

```bash
python src/create_reranker_validation_pairs.py
```

The training dataset contains 60 relevance pairs across 10 questions and five training case families. Training and validation case families are separated.

The supplied evaluation queries Q01–Q10 are excluded from reranker training.

### Train both configurations

```bash
python src/train_reranker.py
```

The script compares two configurations:

| Configuration | Logistic Regression C |
|---|---:|
| A | 0.1 |
| B | 1.0 |

The script evaluates both configurations using validation MRR@5 and selects the better configuration.

The current validation results were:

| Configuration | Validation MRR@5 |
|---|---:|
| A | 0.8667 |
| B | 0.9000 |

The script saves the evaluation outputs and hybrid reranking results under `reports/`.

The reranker is reproduced by running the training script. It is not currently distributed as a separate saved model checkpoint.

### Ablation and comparison

The reranker evaluation compares:

- Hybrid retrieval.
- Pure reranker ranking.
- Hybrid retrieval combined with reranker scores.

Current results:

| Method | MRR@5 | Recall@5 |
|---|---:|---:|
| Hybrid | 0.9000 | 1.0000 |
| Pure reranker | 0.6250 | Not used as the primary comparison |
| Hybrid + reranker fusion | 0.9000 | 1.0000 |

The reranker fusion retained the hybrid baseline performance but did not improve MRR@5 in the current evaluation.

## 8. Meeting Classifier Training and Evaluation

The meeting classifier predicts one of 12 primary roles for meeting transcript spans.

Training and evaluation data are separated into:

- Training: 80 meetings.
- Development: 10 meetings.
- Public evaluation: 10 meetings.

Train the meeting classifier:

```bash
python src/train_meeting_classifier.py
```

Compare model configurations:

```bash
python src/compare_meeting_models.py
```

The selected model is saved to:

```text
models/meeting_role_classifier.pkl
```

Evaluate the model:

```bash
python src/evaluate_meeting_classifier.py
```

The current public evaluation results are:

| Metric | Result |
|---|---:|
| Accuracy | 0.5905 |
| Macro-F1 | 0.5912 |

The classifier uses word-level and character-level TF-IDF features with Logistic Regression.

The Streamlit application and evaluation scripts load the saved meeting classifier checkpoint where required.

## 9. OCR Evaluation

Run:

```bash
python src/evaluate_ocr.py
```

The evaluation uses controlled English and Hindi OCR examples and calculates Character Error Rate (CER).

Current results:

| Evaluation | CER |
|---|---:|
| English exact CER | 1.25% |
| Hindi exact CER | 1.95% |
| Overall exact CER | 1.59% |

These results apply to the two controlled synthetic OCR pages and should not be interpreted as general accuracy across all legal documents.

## 10. Claim Checker and Scenario Evaluation

Run the claim checker:

```bash
python src/claim_checker.py
```

The current test set contains nine claim checks. The implementation distinguishes supported party assertions, unsupported attribution, changed document versions, missing information, conflicting accounts, and incorrect matter evidence.

The current supplied test set achieved 9/9 correct classifications. This is a test-set result, not a measure of general legal reasoning accuracy.

Run the scenario checks:

```bash
python src/scenario_manager.py
```

The scenario tests cover:

- Duplicate document handling.
- Corrected document versions.
- Matter A and Matter B isolation.
- Meeting record access restrictions.
- Simulated model failure.
- Privacy checks.

Results are saved to:

```text
reports/scenario_results.json
```

## 11. Evidence Graph Generation

Run:

```bash
python src/evidence_graph.py
```

The evidence graph connects retrieval queries, supporting passages, judgments, case families, and reported citations.

Outputs include:

```text
reports/evidence_graph.json
reports/evidence_graph.dot
reports/evidence_graph.mmd
```

## 12. Running the Application

Start the Streamlit application:

```bash
streamlit run app.py
```

Open the local URL printed in the terminal, normally:

```text
http://localhost:8501
```

The application supports client selection, document viewing, version selection, meeting transcript access, generated minutes, and client-specific cache clearing.

The application runs locally and does not require paid API access.

## 13. Resetting the Demo

To reset the demo:

1. Stop Streamlit using `Ctrl + C`.
2. Restart the application:

```bash
streamlit run app.py
```

3. Select the required client.
4. Use the application's cache-clearing control if you want to clear that client's in-memory cached results.

The scenario manager uses in-memory matter-specific caching. Restarting the application clears this cache.

Generated evaluation reports and trained model files are not deleted by restarting Streamlit.

## 14. Reproducibility and Preparation Time

The supplied dataset is provided separately and is not included in this application repository.

A fresh setup requires:

1. Downloading or obtaining the supplied assignment dataset.
2. Installing Python dependencies.
3. Installing Tesseract and language data.
4. Extracting PDF pages and preparing text.
5. Preparing retrieval and reranker data.
6. Training the meeting classifier and reranker.
7. Running the evaluation scripts.

## 15. Hardware and Software Used

Development environment:

- Operating system: Ubuntu Linux.
- Programming language: Python.
- Interface: Streamlit.
- Machine-learning framework: scikit-learn.
- PDF processing: PyMuPDF.
- OCR engine: Tesseract.
- NLP: spaCy.

The implementation uses CPU-compatible scikit-learn models and does not require a dedicated GPU.

Record the exact processor, RAM, Python version, and operating-system version used for the final reproducibility test.

## 16. Reused Libraries and External Tools

This project uses established open-source libraries rather than implementing every underlying algorithm from scratch.

- Streamlit for the application interface.
- PyMuPDF for PDF processing.
- Tesseract OCR for text recognition.
- spaCy for NLP processing.
- scikit-learn for classification, TF-IDF, SVD, and Logistic Regression.
- NumPy and Pandas for data processing.
- Matplotlib for visualisation.

The BM25 scoring and Reciprocal Rank Fusion logic are implemented in the project retrieval code.

## 17. Limitations and Unfinished Work

The following limitations should be considered:

1. Hindi named-entity recognition is not fully implemented.
2. Dense retrieval uses TF-IDF and Truncated SVD (LSA), not neural sentence embeddings.
3. The reranker did not improve MRR@5 over the hybrid baseline in the current evaluation.
4. The 60 training relevance examples are curated, but should not be described as individually manually verified unless that review has been completed.
5. Meeting classification has weaker performance for some labels, particularly FACT and DOCUMENT_STATUS.
6. Meeting minutes are generated using extractive rules and require human review.
7. The claim checker is a transparent rules-based prototype, not a general-purpose legal reasoning system.
8. The OCR evaluation uses only two controlled synthetic pages.
9. The supplied retrieval relevance labels are not exhaustive; retrieving all supplied positive passages does not establish general legal-answer accuracy.
10. The application cache is in memory and is cleared when the application process restarts.
11. A fresh-copy installation and reproduction test must be completed before claiming that the entire workflow has been independently reproduced.

.
## 18 Conclusion

Vaidh demonstrates a local applied-AI workflow for legal document processing, retrieval, reranking, claim checking, meeting analysis, and client-specific information handling.

The implementation combines traditional information retrieval, machine-learning classification, OCR, document processing, and rule-based checks in a locally runnable application.

The evaluation reports document both the current performance and the limitations of the implemented components.
