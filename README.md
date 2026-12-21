# VAIDH – Applied AI Legal Assistant

## 1. Project Overview

VAIDH is an Applied AI project designed to demonstrate document processing, information extraction, legal document retrieval, passage reranking, claim checking, meeting classification, and performance optimization.

The project works with a legal document corpus and assessment datasets. It includes a Streamlit application for client-specific document access and meeting-minute generation.

## 2. Main Features of VAIDH

### Task 1 – Document Processing and Information Extraction
- PDF text extraction using PyMuPDF.
- OCR for scanned documents using Tesseract.
- English and Hindi OCR support.
- Named entity extraction for people, organisations, dates, amounts, legal references, and document references.
- Entity evidence offsets and deduplication.
- OCR evaluation using Character Error Rate (CER).

### Task 2 – Legal Document Retrieval
- BM25 sparse retrieval.
- TF-IDF and Truncated SVD semantic retrieval.
- Hybrid retrieval using Reciprocal Rank Fusion.
- Metadata filtering.
- Retrieval evaluation using Recall@5 and MRR@5.
- Evidence graph generation for selected legal queries.

### Task 3 – Passage Reranking
- Creation of training and validation passage pairs.
- Logistic Regression-based passage reranking.
- Comparison of two model configurations.
- Validation using MRR@5.
- Comparison of hybrid retrieval and hybrid retrieval with reranking.

### Task 4 – Claim Checking and Meeting Analysis
- Rule-based claim checking.
- Detection of unsupported claims and conflicting accounts.
- Meeting-role classification across 12 labels.
- Client-specific document access and isolation.
- Duplicate PDF detection.
- Document revision handling.
- Meeting-minute generation.
- Failure simulation and cache isolation.

### Task 5 – Performance Benchmarking
- Baseline and optimized BM25 benchmarking.
- Precomputed document term frequencies.
- Query latency measurement.
- Recall@5 and MRR@5 evaluation.
- Peak memory measurement.
- Hardware and software environment reporting.

## 3. Project Structure

```text
vaidh_app/
├── app.py
├── requirements.txt
├── README.md
├── src/
│   ├── pdf_processor.py
│   ├── process_assignment_pdfs.py
│   ├── entity_extractor.py
│   ├── deduplicate_entities.py
│   ├── evaluate_ocr.py
│   ├── retrieval.py
│   ├── evidence_graph.py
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
├── models/
│   └── meeting_role_classifier.pkl
├── reports/
│   ├── task2_report.txt
│   ├── task4_report.txt
│   ├── performance_report.txt
│   ├── retrieval_results.json
│   ├── claim_checker_results.json
│   ├── scenario_results.json
│   └── other evaluation outputs
├── logs/
└── screenshots/
```

## 4. Requirements for VAIDH

- Python 3
- Tesseract OCR
- English and Hindi Tesseract language data
- Python packages listed in `requirements.txt`

## 5. Installation

Clone or copy the project and enter its directory.

Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Tesseract OCR Installation

Tesseract OCR is required for extracting text from scanned PDF documents. The project supports English and Hindi OCR.

### For Ubuntu / Linux

Update the package list and install Tesseract OCR with English and Hindi language packs:

```bash
sudo apt update
sudo apt install tesseract-ocr tesseract-ocr-eng tesseract-ocr-hin
```

Verify the installation:

```bash
tesseract --version
tesseract --list-langs
```

### For Windows

1. Download the Tesseract OCR Windows installer from the [UB Mannheim Tesseract page](https://github.com/UB-Mannheim/tesseract/wiki).
2. Run the installer.
3. During installation, select English (`eng`) and Hindi (`hin`) language data.
4. Add the Tesseract installation directory to the Windows PATH environment variable if it is not added automatically.

Default installation path:

```text
C:\Program Files\Tesseract-OCR
```

Verify the installation using Command Prompt or PowerShell:

```powershell
tesseract --version
tesseract --list-langs
```

### Install Python OCR Dependency

Activate your project's virtual environment and run:

```bash
pip install pytesseract
```

### OCR Usage

To perform OCR using both English and Hindi language data:

```bash
tesseract input.png output -l eng+hin
```

**Note:** Make sure the English and Hindi language packs are installed before running OCR.

Install the English spaCy model:

```bash
python -m spacy download en_core_web_sm
```

## 6. Dataset Setup

Place the assessment dataset at:

```text
~/Vaidh_Project/Applied_AI_Student_Pack/
```

The application and processing scripts expect the dataset in this location.

The dataset contains the legal document corpus, raw PDFs, meeting data, evaluation queries, references, and other assessment inputs.

## 7. Running the Application

Activate the virtual environment:

```bash
source .venv/bin/activate
```

Start the Streamlit application:

```bash
streamlit run app.py
```

The application provides client selection, matter-specific document access, document revision handling, cache controls, and meeting-minute generation.

## 8. Running Evaluation Scripts

Run commands from the `vaidh_app` project directory with the virtual environment activated.

### Task 1

```bash
python src/process_assignment_pdfs.py
python src/entity_extractor.py
python src/deduplicate_entities.py
python src/evaluate_ocr.py
```

### Task 2

```bash
python src/retrieval.py
python src/evidence_graph.py
```

### Task 3

```bash
python src/prepare_reranker_passages.py
python src/create_reranker_training_pairs.py
python src/prepare_reranker_dev.py
python src/create_reranker_validation_pairs.py
python src/train_reranker.py
```

### Task 4

```bash
python src/train_meeting_classifier.py
python src/evaluate_meeting_classifier.py
python src/compare_meeting_models.py
python src/claim_checker.py
python src/scenario_manager.py
```

### Task 5

Run the performance benchmark:

```bash
python src/benchmark_performance.py
```

Measure baseline index memory:

```bash
/usr/bin/time -v python src/measure_index_memory.py baseline
```

Measure optimized index memory:

```bash
/usr/bin/time -v python src/measure_index_memory.py optimized
```

## 9. Performance Benchmark Results

The benchmark used:

- 244 documents.
- 1,000,000 words.
- 10 evaluation queries.
- 3 repetitions.
- 45,985 TF-IDF features.
- 100 SVD dimensions.

| Metric | Baseline | Optimized |
|---|---:|---:|
| Average query time | 42.961 ms | 13.104 ms |
| Median query time | 40.853 ms | 12.314 ms |
| Recall@5 | 1.0000 | 1.0000 |
| MRR@5 | 0.9000 | 0.9000 |
| BM25 index build | 0.176 s | 0.198 s |

The optimization precomputes document term frequencies instead of repeatedly calculating them during each query.

- Query latency speedup: 3.278x.
- Rankings remained identical.
- Separate peak process RAM: 191.9 MB baseline and 195.7 MB optimized.

## 10. Limitations

- The dense retrieval implementation uses TF-IDF with Truncated SVD, not a neural embedding model.
- The reranker is a Logistic Regression-based prototype.
- Meeting classification performance varies across labels.
- Claim checking is rule-based and is not a substitute for legal review.
- OCR evaluation uses a limited controlled assessment set.
- Meeting minutes are extractive and require human verification.
- Performance results describe the tested hardware and corpus size.
- Peak RAM figures measure the whole Python process, not isolated index memory.
- Larger-scale performance has not been established.


