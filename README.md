# VAIDH – Applied AI Legal Document Review and Research

## 1. Project Overview

VAIDH is a locally running Applied AI project for legal document review and research. It demonstrates document processing, OCR, entity extraction, legal information retrieval, passage reranking, evidence graph construction, claim checking, meeting classification and performance optimization.

The application provides a Streamlit interface for reviewing client-specific documents, uploading PDFs, asking questions about uploaded documents and searching a legal document corpus.

VAIDH is designed as an AI-assisted research and document review tool. It does not replace legal professionals or provide definitive legal advice.

## 2. Main Features

### Task 1 – PDF Processing and Information Extraction

- Extracts native PDF text using PyMuPDF.
- Uses Tesseract OCR for scanned documents.
- Supports English and Hindi OCR.
- Extracts dates, amounts, legal references and document references.
- Uses spaCy for English named-entity extraction.
- Tracks entity offsets and supports entity deduplication.
- Evaluates OCR using Character Error Rate (CER).

### Task 2 – Legal Document Retrieval and Evidence Graph

- BM25 sparse retrieval.
- TF-IDF and TruncatedSVD-based dense-style retrieval.
- Hybrid retrieval using Reciprocal Rank Fusion (RRF).
- Metadata-based filtering.
- Evaluation using Recall@5 and MRR@5.
- Evidence graph generation connecting queries, passages, judgments and case families.
- Legal research interface for searching the supplied corpus.

### Task 3 – Passage Reranking

- Creates training and validation query-passage pairs.
- Uses Logistic Regression for passage relevance scoring.
- Compares two configurations.
- Selects the best configuration using validation MRR@5.
- Evaluates hybrid retrieval, pure reranking and hybrid-plus-reranker fusion.
- Saves the selected model and fitted vectorizer as a checkpoint.

### Task 4 – Claim Checking and Meeting Analysis

- Rule-based claim checking against supplied evidence.
- Detects unsupported claims and conflicting accounts.
- Handles document revisions and payment-date differences.
- Meeting-role classification across 12 labels.
- Generates extractive meeting minutes.
- Supports client-specific document access and isolation.
- Detects duplicate PDFs.
- Includes failure simulation and matter-specific cache handling.

### Task 5 – Performance Optimization

- Benchmarks baseline and optimized BM25 retrieval.
- Precomputes document term frequencies.
- Measures query latency.
- Compares Recall@5 and MRR@5.
- Measures peak process memory.
- Records the evaluation environment.

## 3. Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| User interface | Streamlit |
| PDF extraction | PyMuPDF |
| OCR | Tesseract OCR, pytesseract |
| NLP | spaCy |
| Retrieval | BM25, TF-IDF, TruncatedSVD |
| Reranking | Logistic Regression |
| Machine learning | scikit-learn |
| Data processing | NumPy, pandas |
| Visualization | Matplotlib |

## 4. Project Structure

```text
vaidh_app/
│
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
│
├── src/
│   ├── pdf_processor.py
│   ├── process_assignment_pdfs.py
│   ├── entity_extractor.py
│   ├── deduplicate_entities.py
│   ├── evaluate_ocr.py
│   ├── retrieval.py
│   ├── evidence_graph.py
│   ├── legal_research.py
│   ├── uploaded_document_qa.py
│   ├── prepare_reranker_passages.py
│   ├── create_reranker_training_pairs.py
│   ├── prepare_reranker_dev.py
│   ├── create_reranker_validation_pairs.py
│   ├── train_reranker.py
│   ├── claim_checker.py
│   ├── train_meeting_classifier.py
│   ├── evaluate_meeting_classifier.py
│   ├── compare_meeting_models.py
│   ├── scenario_manager.py
│   ├── benchmark_performance.py
│   └── measure_index_memory.py
│
├── models/
│   ├── meeting_role_classifier.pkl
│   └── reranker_best.pkl
│
├── reports/
│   ├── technical_report.md
│   ├── retrieval_results.json
│   ├── retrieval_evaluation.txt
│   ├── evidence_graph.json
│   ├── evidence_graph.dot
│   ├── evidence_graph.mmd
│   ├── reranker_training_pairs.jsonl
│   ├── reranker_validation_pairs.jsonl
│   ├── reranker_training.log
│   ├── reranker_config_comparison.csv
│   ├── reranker_evaluation.json
│   ├── hybrid_reranked_results.json
│   ├── claim_checker_results.json
│   ├── scenario_results.json
│   ├── meeting_classifier_public_eval.txt
│   ├── ocr_evaluation_results.txt
│   └── performance_report.txt
│
└── uploads/
```

Generated reports and additional evaluation files may also be present in the `reports/` directory.

## 5. System Requirements

### Software

- Python 3.10 or later.
- pip.
- Tesseract OCR.
- Git (for cloning the repository).
- Ubuntu/Linux or another compatible operating system.

The development environment used Python 3.14.

### Hardware

The project was developed and tested on a local Linux computer.

The application uses local CPU-based processing and does not require a GPU or paid API service. Actual runtime and memory usage depend on the hardware and dataset size.

## 6. Installation and Setup

### Step 1 – Obtain the project

Clone the repository or copy the project folder.

```bash
git clone <YOUR_PRIVATE_REPOSITORY_URL>
cd vaidh_app
```

If the repository is private, the reviewer must have authorized access. Alternatively, use the submitted project ZIP.

### Step 2 – Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Step 3 – Install Python dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4 – Install Tesseract OCR

For Ubuntu/Linux:

```bash
sudo apt update
sudo apt install tesseract-ocr tesseract-ocr-eng tesseract-ocr-hin
```

Verify:

```bash
tesseract --version
tesseract --list-langs
```

The language list should include `eng` and `hin`.

### Step 5 – Install the spaCy English model

```bash
python -m spacy download en_core_web_sm
```

This model is used for English named-entity extraction. Hindi named-entity recognition is not fully supported by the current configuration.

## 7. Dataset Setup

The application uses the supplied assessment dataset.

Expected dataset structure:

```text
Applied_AI_Student_Pack/
├── data/
│   ├── raw_pdfs/
│   ├── clean_corpus/
│   ├── meetings/
│   └── ...
└── ...
```

Place the dataset in the location configured by the project.

The development environment used:

```text
~/Vaidh_Project/Applied_AI_Student_Pack/
```

The project scripts use dataset-relative paths for accessing documents.

**Important:** If the dataset is placed in another directory, update the configured dataset path in the relevant source module before running the application.

The dataset is supplied separately from the application code. Do not replace original assessment files with modified or synthetic documents.

## 8. Running the Application

Activate the virtual environment:

```bash
source .venv/bin/activate
```

Start the application:

```bash
streamlit run app.py
```

Streamlit displays a local URL in the terminal. Open that URL in a browser.

### Application functionality

The interface provides:

1. Client and matter selection.
2. Client-specific document access.
3. PDF upload and text extraction.
4. Questions about uploaded PDF documents.
5. Legal research across the supplied corpus.
6. Retrieval results and supporting passages.
7. Meeting-minute generation.
8. Cache-clearing controls.

Search results are intended to help users inspect relevant material and original evidence. They are not automatic legal conclusions.

## 9. Running Evaluation Scripts

Run the following commands from the project root with the virtual environment activated.

### Task 1 – PDF Processing and OCR

```bash
python src/process_assignment_pdfs.py
python src/entity_extractor.py
python src/deduplicate_entities.py
python src/evaluate_ocr.py
```

Outputs are stored in the `reports/` directory.

### Task 2 – Retrieval and Evidence Graph

```bash
python src/retrieval.py
python src/evidence_graph.py
```

These scripts generate retrieval evaluation results and evidence graph files.

### Task 3 – Reranker Training and Evaluation

Prepare training and validation data:

```bash
python src/prepare_reranker_passages.py
python src/create_reranker_training_pairs.py
python src/prepare_reranker_dev.py
python src/create_reranker_validation_pairs.py
```

Train and evaluate both configurations:

```bash
python src/train_reranker.py
```

The training script:

- Loads the training and validation pairs.
- Checks question-family separation.
- Trains two Logistic Regression configurations.
- Compares validation MRR@5.
- Selects the best validation configuration.
- Evaluates hybrid retrieval and reranker combinations.
- Saves the selected model checkpoint and evaluation outputs.

Expected checkpoint:

```text
models/reranker_best.pkl
```

The checkpoint contains the fitted Logistic Regression model, fitted TF-IDF vectorizer, selected configuration, validation metrics and settings.

### Task 4 – Meeting Classification and Claim Checking

Train and compare the meeting classifier:

```bash
python src/train_meeting_classifier.py
python src/compare_meeting_models.py
python src/evaluate_meeting_classifier.py
```

Run claim checking and scenario evaluation:

```bash
python src/claim_checker.py
python src/scenario_manager.py
```

The meeting classifier checkpoint is saved in:

```text
models/meeting_role_classifier.pkl
```

### Task 5 – Performance Benchmarking

Run the benchmark:

```bash
python src/benchmark_performance.py
```

Measure baseline process memory:

```bash
/usr/bin/time -v python src/measure_index_memory.py baseline
```

Measure optimized process memory:

```bash
/usr/bin/time -v python src/measure_index_memory.py optimized
```

## 10. Model Checkpoints and Reproducibility

The following trained checkpoints are provided:

| Checkpoint | Description |
|---|---|
| `meeting_role_classifier.pkl` | Meeting-role classification model |
| `reranker_best.pkl` | Validation-selected passage reranker and fitted vectorizer |

The checkpoints can be loaded locally without contacting an external model API.

To verify the reranker checkpoint:

```bash
python - <<'PY'
import pickle

with open("models/reranker_best.pkl", "rb") as f:
    bundle = pickle.load(f)

print("Checkpoint loaded successfully")
print("Selected configuration:", bundle["best_configuration"])
print("Validation MRR@5:", bundle["validation_mrr_at_5"])
PY
```

To reproduce the model results, run the corresponding training and evaluation scripts in Section 9.

Training scripts may overwrite existing checkpoints and evaluation outputs. Keep a copy of the supplied checkpoints if you want to preserve the original submitted models.

## 11. Evaluation Results

### Retrieval Evaluation

The retrieval corpus contains 244 documents and approximately one million words. Evaluation used 10 questions and 11 reference passages.

| Method | Recall@5 | MRR@5 |
|---|---:|---:|
| BM25 | 0.95 | 0.95 |
| Dense LSA | 1.00 | 0.875 |
| Hybrid RRF | 1.00 | 0.90 |

The dense-style retrieval uses TF-IDF with TruncatedSVD rather than a neural embedding model.

### Reranker Evaluation

The reranker used 60 training pairs and 23 validation pairs, with five training families and five separate validation families.

| Configuration | Validation MRR@5 |
|---|---:|
| A (C=0.1) | 0.8667 |
| B (C=1.0) | 0.9000 |

Configuration B was selected using validation performance.

| Method | MRR@5 |
|---|---:|
| Hybrid baseline | 0.9000 |
| Pure reranker | 0.6250 |
| Hybrid + reranker fusion | 0.9000 |

Hybrid and hybrid-plus-reranker fusion achieved Recall@5 of 1.0000.

The fusion maintained the baseline ranking performance but did not improve it. Pure reranking performed worse than the hybrid baseline.

### Meeting Classifier Evaluation

The meeting classifier was trained using 80 transcripts, validated on 10 transcripts and evaluated on 10 public evaluation transcripts.

| Metric | Result |
|---|---:|
| Accuracy | 0.5905 |
| Macro-F1 | 0.5912 |

The classifier supports 12 labels, including facts, legal references, decisions, action items, risks, recommendations, scheduled events and deadlines.

### Claim Checker Evaluation

The rule-based claim checker passed all nine supplied test cases.

This result applies to the provided assessment examples and does not establish general legal reasoning accuracy.

### OCR Evaluation

| Language | Exact CER | Whitespace-normalized CER |
|---|---:|---:|
| English | 1.25% | 0.00% |
| Hindi | 1.95% | 0.65% |
| Overall | 1.59% | 0.32% |

The OCR evaluation used a small controlled assessment set.

### Performance Benchmark

The benchmark used 244 documents, approximately one million words, 10 evaluation queries and three repetitions.

| Metric | Baseline | Optimized |
|---|---:|---:|
| Average query time | 42.961 ms | 13.104 ms |
| Median query time | 40.853 ms | 12.314 ms |
| Recall@5 | 1.0000 | 1.0000 |
| MRR@5 | 0.9000 | 0.9000 |
| BM25 index build time | 0.176 s | 0.198 s |

The optimization precomputes document term frequencies instead of recalculating them for every query.

- Query latency speedup: 3.278x.
- Retrieval rankings remained identical.
- Peak process RAM: 191.9 MB baseline and 195.7 MB optimized.

Memory values represent the complete Python process, not only the retrieval index.
