# Member 1 — Knowledge Base and Hybrid Retrieval Engine

## 1. Objective

The objective of this module is to develop a reliable information retrieval component for a conversational laboratory test preparation assistant. The module identifies the requested laboratory test, retrieves relevant preparation instructions from a synthetic laboratory guide, and provides traceable source citations.

## 2. Knowledge Base

A structured JSON knowledge base was developed containing 12 laboratory tests. Each document includes:

- Unique test identifier
- Canonical test name
- Alternative names and abbreviations
- Test description
- Sample type
- Fasting requirements and duration
- Preparation instructions
- Precautions
- Source section identifier

The knowledge base uses synthetic information for academic demonstration and is not intended for actual medical use.

## 3. Retrieval Methodology

A hybrid information retrieval architecture was implemented using deterministic matching and statistical similarity techniques.

The retrieval pipeline consists of:

1. Input validation and text normalization.
2. Direct laboratory test ID lookup.
3. Exact canonical name and alias matching using word boundaries.
4. Generic-query detection and candidate generation.
5. Character-level TF-IDF vectorization.
6. Cosine similarity calculation.
7. Similarity threshold and ambiguity checks.
8. Structured document retrieval and source citation generation.

Character-level TF-IDF uses the `char_wb` analyzer with an n-gram range of 2–4. The minimum cosine similarity threshold is 0.35. Closely ranked candidates are treated as ambiguous when the applicable similarity-score difference is below 0.05.

Exact alias and direct ID matches do not require additional retrieval-level confirmation. Fuzzy matches require user confirmation before the retrieved test is accepted by the downstream conversational system.

## 4. Design Justification

Exact alias matching provides deterministic identification of known laboratory test names and abbreviations.

Character-level TF-IDF improves robustness against spelling mistakes and minor variations in test names.

Cosine similarity provides a computationally inexpensive mechanism for ranking candidate documents.

Generic-query detection prevents the system from selecting an arbitrary test when the user provides an underspecified request.

The hybrid architecture was selected because the knowledge base is small, structured and domain-specific. It offers explainability, low computational cost, reproducibility and independence from external LLM APIs.

## 5. Testing Methodology

Testing was performed using pytest, exploratory diagnostic queries and a separate synthetic evaluation dataset.

The testing strategy covered:

- Functional correctness
- Exact and fuzzy retrieval
- Ambiguous requests
- Unsupported queries
- Invalid inputs
- Knowledge base validation
- Boundary conditions
- Regression testing
- Citation consistency
- Retrieval latency

## 6. Unit and Regression Testing Results

| Testing stage | Passed | Total | Pass rate |
|---|---:|---:|---:|
| Initial unit testing | 15 | 15 | 100% |
| Extended baseline testing | 32 | 33 | 96.97% |
| First regression attempt | 40 | 42 | 95.24% |
| Final regression testing | 42 | 42 | 100% |

The test suite was expanded during development. Therefore, these results represent successive testing milestones rather than performance comparisons on identical test sets.

## 7. Defect Identification and Resolution

### DEF-R01: Generic Blood Test Query

The baseline retrieval engine incorrectly selected Complete Blood Count for the generic query "blood test", with a cosine similarity score of 0.4221.

Generic-query detection was introduced to return relevant candidate tests instead of selecting a single document.

Status: Resolved through regression testing.

### DEF-R02: Generic Glucose Test Query

The baseline engine selected Oral Glucose Tolerance Test for "glucose test", with a similarity score of 0.6019.

The generic-query detection mechanism was extended to return multiple relevant glucose-test candidates.

Status: Resolved through regression testing.

### DEF-R03: Generic Vitamin Test Query

The baseline engine selected Vitamin D Test for "vitamin test", with a similarity score of 0.8406.

Candidate-based clarification was implemented to distinguish Vitamin D and Vitamin B12 tests.

Status: Resolved through regression testing.

### DEF-R04: Fuzzy Confirmation Regression

Following modifications to the retrieval engine, two regression tests failed because fuzzy retrieval results incorrectly returned a confirmation flag of False.

The confirmation logic was corrected so that only exact alias and direct ID retrieval methods are exempt from additional retrieval-level confirmation.

Status: Resolved. All 42 regression tests subsequently passed.

The exact intermediate code responsible for the regression was not independently inspected.

### ENH-R01: Direct Test ID Retrieval

The baseline retrieval engine did not recognize laboratory test identifiers such as LAB001 as direct retrieval queries.

A deterministic, case-insensitive ID lookup mechanism was implemented.

Status: Implemented and verified through regression testing.

## 8. Quantitative Evaluation

A manually labelled synthetic evaluation dataset containing 50 queries was created.

The evaluation compared the expected retrieval status, laboratory test identifier and ambiguity candidate set against the actual system output.

### Category-wise Results

| Category | Correct | Total | Accuracy |
|---|---:|---:|---:|
| Canonical test names | 12 | 12 | 100% |
| Aliases and abbreviations | 8 | 8 | 100% |
| Natural-language queries | 8 | 8 | 100% |
| Misspelled queries | 8 | 8 | 100% |
| Ambiguous queries | 6 | 6 | 100% |
| Unsupported queries | 6 | 6 | 100% |
| Invalid inputs | 2 | 2 | 100% |
| Overall | 50 | 50 | 100% |

### Overall Performance Metrics

| Metric | Result |
|---|---:|
| Total evaluation queries | 50 |
| Correct queries | 50 |
| Incorrect queries | 0 |
| Overall evaluation accuracy | 100% |
| Conditional Precision@1 | 100% |
| Retrieval recall | 100% |
| Citation accuracy | 100% |
| Fuzzy confirmation accuracy | 100% |
| Average retrieval latency | 0.1202 ms |
| Minimum retrieval latency | 0.0005 ms |
| Maximum retrieval latency | 0.5278 ms |

The latest measurements were obtained on macOS (Darwin) using Python 3.14.0. Latency excludes interface, network and conversational processing overhead.

The reported latency represents retrieval execution after initialization and excludes interface, network and conversational processing overhead.

### Latest Local Verification

- Environment: macOS (Darwin), Python 3.14.0.
- Unit tests: 42 passed in 23.76 seconds.
- Evaluation cases: 50/50 passed.
- Retrieval accuracy: 100%.
- Citation accuracy: 100%.
- Average retrieval latency: 0.1202 ms.

## 9. Metric Definitions

**Overall evaluation accuracy:** Proportion of evaluation queries for which all applicable expected retrieval outcomes match the actual outcomes.

**Conditional Precision@1:** Proportion of returned single-test predictions for specific-test requests that identify the correct document.

**Retrieval recall:** Proportion of specific-test requests for which the correct document is successfully retrieved.

**Citation accuracy:** Proportion of successful retrieval results containing the expected source reference for the retrieved document.

**Fuzzy confirmation accuracy:** Proportion of successful fuzzy retrieval results that correctly require user confirmation.

**Average latency:** Arithmetic mean of retrieval execution times across evaluation queries.

## 10. Limitations

Despite achieving 100% accuracy on the selected evaluation dataset, the retrieval engine has the following limitations:

1. The knowledge base contains only 12 laboratory tests.
2. The preparation instructions are synthetic and are not clinically validated.
3. The evaluation dataset is small and developer-created.
4. Some evaluation queries exercise rules already introduced during development. The dataset is not a fully independent held-out benchmark.
5. The system primarily supports English-language queries.
6. Character-level TF-IDF measures lexical similarity rather than deep semantic understanding.
7. Cosine similarity scores are not calibrated probabilities of correctness.
8. Generic-query detection relies on predefined linguistic patterns and candidate mappings.
9. Complex negation and correction handling require downstream NLU and dialogue management. For example, the diagnostic query 'I do not want a CBC test' currently matches CBC, while 'Not CBC, I need lipid profile' remains ambiguous. Downstream NLU must interpret negation and corrections before accepting a retrieved test.
10. Multiple-test requests require clarification rather than simultaneous preparation planning.
11. The similarity threshold and ambiguity margin have not been systematically optimized.
12. Retrieval latency depends on the execution environment.
13. Citation accuracy measures source-reference consistency, not clinical correctness.

The reported results must not be interpreted as evidence of perfect real-world retrieval performance.

## 11. Future Improvements

- Expand the laboratory knowledge base.
- Evaluate using independently authored user queries.
- Improve semantic retrieval for complex paraphrases.
- Introduce more comprehensive negation and correction handling.
- Optimize retrieval thresholds using a validation dataset.
- Support multilingual requests.
- Integrate the retrieval engine with intent recognition, entity extraction and multi-turn dialogue management.

## 12. Reproducibility

Execute the following commands from the project root directory:

```bash
python -m pytest tests/test_retriever.py -v
python -m src.retrieval_diagnostics
python -m src.evaluate_retriever
