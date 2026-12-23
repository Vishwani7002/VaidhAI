# Vaidh: Applied AI Legal Document Review and Research

## 1. Project Overview

Vaidh is a locally running AI-assisted legal document review and research application built with Python and Streamlit. It supports PDF extraction, OCR, entity identification, legal information retrieval, evidence graphs, claim checking, document version review and meeting analysis. It is designed to help users locate and inspect evidence, not to replace legal professionals or provide definitive legal advice.

## 2. Architecture and Implementation

The application uses Streamlit for its interface and Python modules for processing and analysis. PyMuPDF extracts native PDF text, while Tesseract OCR handles scanned pages. spaCy and regular-expression rules identify entities such as dates, amounts, legal references and document references.

Legal research uses BM25 sparse retrieval, TF-IDF with TruncatedSVD for dense-style retrieval, and Reciprocal Rank Fusion (RRF) for hybrid ranking. An evidence graph connects queries, passages, judgments and case families. A Logistic Regression reranker scores query-passage relevance.

The meeting classifier uses word and character TF-IDF features with Logistic Regression. The claim checker applies evidence and attribution rules to distinguish supported statements, conflicting accounts and unsupported claims.

## 3. PDF Processing and Retrieval Results

The assignment PDF processing pipeline extracted 10 selected pages. Overall character error rate was 1.59%, reducing to 0.32% after whitespace normalisation. These results are based on a small controlled set of English and Hindi scans and should not be treated as general OCR accuracy.

Entity extraction produced 62 entities, with zero invalid offsets. Hindi named-entity recognition remains limited because the installed spaCy model is English-focused.

The legal retrieval corpus contains 244 documents and approximately one million words. Evaluation used 10 questions and 11 reference passages.

| Retrieval method | Recall@5 | MRR@5 |
|---|---:|---:|
| BM25 | 0.95 | 0.95 |
| Dense LSA | 1.00 | 0.875 |
| Hybrid RRF | 1.00 | 0.90 |

The evidence graph was evaluated on selected queries and contained 22 nodes and 20 edges. It supports navigation between queries, passages, judgments and case families.

## 4. Reranker Training and Evaluation

The reranker dataset contained 60 training pairs from 10 questions and five training families. Validation used 23 pairs from five separate development families. Family separation was verified.

Two Logistic Regression configurations were compared:

| Configuration | Validation MRR@5 |
|---|---:|
| A (C=0.1) | 0.8667 |
| B (C=1.0) | 0.9000 |

Configuration B was selected using validation performance. The saved checkpoint includes the fitted vectorizer, classifier, selected configuration and training settings.

| Evaluation method | MRR@5 |
|---|---:|
| Hybrid baseline | 0.9000 |
| Pure reranker | 0.6250 |
| Hybrid + reranker fusion | 0.9000 |

Recall@5 for hybrid and fusion was 1.0000. Fusion preserved baseline ranking performance but did not improve it. The pure reranker performed worse, showing that the learned relevance scores were not sufficiently reliable to replace the hybrid ranking.

## 5. Meeting Analysis and Claim Checking

The meeting classifier was trained using 80 transcripts, validated on 10 and evaluated on 10 public evaluation transcripts. It identifies 12 categories, including facts, decisions, action items, risks, recommendations and deadlines.

Public evaluation accuracy was 0.5905 and macro-F1 was 0.5912. Performance varied by category, so meeting classifications and generated minutes require human review.

The claim checker passed all nine supplied test cases. It distinguishes party assertions from established findings, detects conflicting document versions and prevents evidence from one client matter being used to support another client's claims. This result applies only to the supplied tests.

## 6. Privacy, Limitations and Future Work

Client documents and meeting records are filtered by matter identifiers. Matter-specific caching and evidence checks help prevent cross-client information leakage. The application runs locally and does not require paid APIs.

Limitations include small evaluation datasets, incomplete Hindi entity recognition, imperfect OCR generalisation, moderate meeting classification performance and the absence of a general-purpose legal reasoning model. The reranker did not improve the hybrid baseline. Search results depend on the supplied corpus, and users must verify original documents before relying on evidence.

Future work includes improving multilingual extraction, expanding independently checked relevance labels, improving meeting classification and evaluating retrieval on a larger legal corpus.

## 7. Libraries and AI Assistance

The project reuses Streamlit, PyMuPDF, Tesseract, spaCy, scikit-learn, NumPy, pandas and Matplotlib. AI assistance was used during development for code generation, debugging, explanation and documentation. The implementation and evaluation outputs were tested locally.

**Reproducibility:** Training scripts, evaluation outputs, prediction files, configuration comparisons and model checkpoints are included in the project. See the README for setup and execution instructions.
