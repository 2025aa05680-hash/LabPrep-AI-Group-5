
# LabPrep AI — Laboratory Test Preparation Assistant

## Project Information

- **Institution:** BITS Pilani, WILP
- **Programme:** M.Tech. Artificial Intelligence and Machine Learning
- **Course:** Conversational AI (AIMLCZG521)
- **Assignment:** Assignment 1 — Phase I
- **Group:** 5

## 1. Project Overview

LabPrep AI is a conversational laboratory test preparation
assistant that collects and confirms laboratory test names,
appointment dates and times, and retrieves relevant preparation
instructions from a synthetic laboratory guide.

The system combines traditional information retrieval,
Large Language Model (LLM) based natural language understanding,
rule-based fallback, finite state machine dialogue management,
persistent conversation memory and grounded response generation.

The application is accessible through a Streamlit chat interface.

**Disclaimer:** All laboratory protocols are synthetic and intended
exclusively for academic demonstration. The application must not
be used for actual medical decisions or laboratory preparation.

## 2. Key Features

- Multi-turn conversational interaction
- Laboratory test identification using aliases
- TF-IDF and cosine similarity based retrieval
- Fuzzy matching for misspelled test names
- Gemini-based structured intent and entity extraction
- Pydantic schema validation
- Automatic rule-based fallback during API failures
- Appointment date and time validation
- Handling of missing, invalid and ambiguous inputs
- Appointment confirmation and correction
- Deterministic fasting start time calculation
- Contextual preparation-related follow-up questions
- SQLite-based persistent conversation memory
- Session resumption and isolation
- Knowledge-base-grounded responses with source citations
- Hybrid and offline execution modes

## 3. System Architecture

```mermaid
flowchart TD
    A[User] --> B[Streamlit Interface]
    B --> C[Chat Service]
    C --> D[Dialogue Manager]
    D --> E[Understanding Pipeline]
    E --> F[Hybrid NLU]
    F --> G[Gemini API]
    F --> H[Rule-Based Fallback]
    E --> I[Date and Time Validation]
    E --> J[TF-IDF Retrieval Engine]
    J --> K[Synthetic Laboratory Guide]
    E --> D
    D <--> L[(SQLite Database)]
    D --> M[Preparation Engine]
    M --> K
    D --> N[Grounded Response Generator]
    N --> B
```

### Architectural Design

The application follows a modular architecture with four
major components:

1. Knowledge base and information retrieval.
2. Hybrid natural language understanding and validation.
3. Dialogue management and persistent conversation memory.
4. Grounded response generation and user interface.

Gemini is used for structured language understanding and
relevant evidence selection. Appointment validation, fasting
calculations, source citations and final preparation instruction
rendering are deterministic.

The system remains functional in offline mode without access
to the Gemini API.

## 4. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core implementation |
| Streamlit | Conversational user interface |
| Google Gemini API | Structured NLU and evidence selection |
| Google GenAI SDK | LLM API integration |
| Pydantic | Structured output validation |
| Scikit-learn | TF-IDF and cosine similarity |
| NumPy | Numerical operations |
| Pandas | Evaluation and result analysis |
| Regular expressions | Rule-based entity extraction |
| Dateparser | Relative date interpretation |
| SQLite | Persistent conversation memory |
| Pytest | Automated testing |
| Python-dotenv | Environment configuration |
| ZoneInfo and tzdata | Timezone handling |

## 5. Repository Structure

```text
LabPrep_AI/
│
├── app.py
├── README.md
├── requirements.txt
├── .env.example
├── .gitignore
│
├── data/
│   ├── lab_guide.json
│   ├── retrieval_evaluation.json
│   └── nlu_evaluation.json
│
├── src/
│   ├── retriever.py
│   ├── retrieval_diagnostics.py
│   ├── evaluate_retriever.py
│   │
│   ├── llm_client.py
│   ├── llm_connectivity.py
│   ├── llm_resilience.py
│   ├── nlu_schema.py
│   ├── nlu_api_schema.py
│   ├── nlu_generation.py
│   ├── prompts.py
│   ├── rule_based_entities.py
│   ├── rule_based_intents.py
│   ├── rule_based_nlu.py
│   ├── entity_recovery.py
│   ├── nlu.py
│   ├── date_validator.py
│   ├── time_validator.py
│   ├── appointment_validator.py
│   ├── understanding_pipeline.py
│   ├── evaluate_nlu.py
│   │
│   ├── session_state.py
│   ├── database.py
│   ├── preparation.py
│   ├── dialogue_manager.py
│   ├── dialogue_demo.py
│   │
│   ├── response_generator.py
│   └── chat_service.py
│
├── tests/
│   └── Automated test modules
│
├── docs/
│   ├── member1_results.md
│   ├── member2_results.md
│   ├── member3_results.md
│   └── member4_results.md
│
└── evidence/
    └── Evaluation results, diagnostics, test logs
        and execution screenshots
```

Additional demonstration and diagnostic scripts are included
in the source directory.

## 6. Installation and Setup

### Prerequisites

- Python 3.10 or later, subject to dependency compatibility
- pip
- Internet access for dependency installation
- Gemini API key for hybrid execution
- Git for repository cloning

The exact Python version used for final verification should
be recorded in the technical report.

### Step 1: Clone the Repository

```bash
git clone <repository-url>
cd <repository-directory>
```

Replace the placeholders with the actual repository details.

### Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 3: Activate the Virtual Environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell restricts script execution:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Linux or macOS:

```bash
source .venv/bin/activate
```

### Step 4: Install Dependencies

```bash
python -m pip install -r requirements.txt
```

The requirements file contains dependency versions recorded
from the development environment.

## 7. Environment Configuration

Create a local `.env` file using `.env.example` as a template.

```env
GEMINI_API_KEY=your_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
LLM_ENABLED=true
LLM_TIMEOUT_SECONDS=30
LLM_MAX_RETRIES=0
LLM_RETRY_DELAY_SECONDS=1
```

The configured Gemini model was used during development.
Model availability may depend on the API account and provider.

Never commit the actual `.env` file or API credentials.

For offline execution, select Offline mode in the Streamlit
interface. A Gemini API key is not required for offline mode.

### Verify Gemini Connectivity

```bash
python -m src.llm_connectivity
```

## 8. Running the Application

Execute the following command from the project root:

```bash
python -m streamlit run app.py
```

Open the application in a web browser:

http://localhost:8501

### Execution Modes

**Hybrid Mode**

Uses Gemini for structured natural language understanding.
The system automatically switches to the rule-based engine
when the LLM request fails or its output cannot be validated.

**Offline Mode**

Uses deterministic rule-based intent classification and
entity extraction without external LLM requests.

Both modes use the same retrieval engine, appointment
validation, dialogue manager and SQLite persistence.

## 9. Supported Laboratory Tests

| Test ID | Laboratory Test |
|---|---|
| LAB001 | Complete Blood Count |
| LAB002 | Fasting Blood Glucose |
| LAB003 | Glycated Hemoglobin |
| LAB004 | Lipid Profile |
| LAB005 | Thyroid Function Test |
| LAB006 | Liver Function Test |
| LAB007 | Kidney Function Test |
| LAB008 | Vitamin D Test |
| LAB009 | Vitamin B12 Test |
| LAB010 | Urine Routine Examination |
| LAB011 | Serum Iron Test |
| LAB012 | Oral Glucose Tolerance Test |

The knowledge base contains test aliases, descriptions,
sample types, synthetic fasting requirements, preparation
instructions, precautions and section identifiers.

## 10. Primary Use Cases

### UC01 — Multi-Turn Appointment Collection

The assistant collects the laboratory test, appointment
date and appointment time across multiple conversation turns.

Example inputs:

- CBC
- Tomorrow
- 9 AM
- Yes

Expected outcome: Confirmed appointment details and
preparation instructions with a source citation.

### UC02 — Fasting Preparation

Example inputs:

- Lipid profile tomorrow at 10 AM
- Yes

Expected outcome: Retrieve the synthetic fasting duration
and calculate the fasting start time.

### UC03 — Appointment Correction

Example inputs:

- CBC tomorrow at 9 AM
- Actually change it to 11 AM
- Yes

Expected outcome: Update the appointment time, request
confirmation and provide revised preparation information.

### UC04 — Contextual Follow-Up

After confirming a lipid profile appointment:

- Can I drink water before the test?

Expected outcome: Retrieve relevant information from the
confirmed test's preparation instructions.

### UC05 — Persistent Conversation

Start a conversation, retain the session ID and resume
the conversation through the Streamlit sidebar.

Expected outcome: Restore previously stored conversation
history and appointment state from SQLite.

## 11. Negative and Edge Cases

| Input | Expected Behaviour |
|---|---|
| I need a blood test | Request a specific test |
| I need a lipd profle | Suggest Lipid Profile and request confirmation |
| CBC tomorrow at 29:00 | Reject invalid appointment time |
| CBC on 32 December | Reject invalid calendar date |
| 22nd dec 2026 | Recognize and normalize the date |
| Tell me a joke | Reject out-of-scope request |
| Start over | Reset dialogue state |

The explicit December 2026 date is a development example.
Use a future date when reproducing the application manually.

## 12. Dialogue Management

The finite state machine supports the following states:

- collect_test
- confirm_test
- collect_date
- collect_time
- confirm_appointment
- completed

Exact test matches can be included directly in the appointment
summary. Fuzzy matches require explicit test confirmation.

Preparation instructions are provided after appointment
confirmation.

Corrections invalidate the previous appointment confirmation
and require reconfirmation.

## 13. Database Design

SQLite provides persistent conversation storage.

The database contains three tables:

| Table | Purpose |
|---|---|
| sessions | Unique conversation session identifiers |
| messages | User and assistant conversation history |
| dialogue_state | Serialized appointment and FSM state |

The runtime database is automatically created at:

data/lab_assistant.db

The database file is excluded from version control.

## 14. Testing and Evaluation

### Complete Regression Test Suite

```bash
python -m pytest tests/ -v
```

For a concise summary:

```bash
python -m pytest tests/ -q
```

### Retrieval Evaluation

```bash
python -m pytest tests/test_retriever.py -v
python -m src.retrieval_diagnostics
python -m src.evaluate_retriever
```

### Hybrid NLU Evaluation

```bash
python -m src.hybrid_nlu_demo
python -m src.appointment_validation_demo
python -m src.evaluate_nlu --mode offline
python -m src.evaluate_nlu --mode hybrid
```

The hybrid evaluation requires Gemini API access and may
consume API quota. The offline evaluation does not require
external LLM requests.

### Dialogue Management Evaluation

```bash
python -m pytest tests/test_dialogue_manager.py -v
python -m src.dialogue_demo
```

### End-to-End Evaluation

```bash
python -m pytest tests/test_end_to_end.py -v
```

## 15. Evaluation Results

### Information Retrieval

| Metric | Observed Result |
|---|---:|
| Evaluation cases | 50 |
| Retrieval evaluation accuracy | 100% |
| Citation consistency | 100% |
| Average retrieval latency | 0.408 ms |

### Hybrid Natural Language Understanding

| Metric | Observed Result |
|---|---:|
| Evaluation cases | 30 |
| Execution success | 100% |
| Intent accuracy | 100% |
| Entity exact match | 96.67% |
| Overall exact match | 96.67% |
| Entity precision | 97.67% |
| Entity recall | 97.67% |
| Entity F1 score | 97.67% |
| Average latency | 1848.06 ms |
| Median latency | 1232.13 ms |
| Gemini executions | 18 |
| Offline fallback executions | 12 |
| Fallback rate | 40% |
| Reported token usage | 72428 |

### Appointment Validation

| Metric | Observed Result |
|---|---:|
| Demonstration scenarios | 15 |
| Passed scenarios | 15 |
| Status accuracy | 100% |

### Dialogue Management

| Metric | Observed Result |
|---|---:|
| Dialogue manager tests | 20 passed |
| Demonstration turns | 7 |
| Persisted conversation messages | 14 |
| SQLite persistence | Passed |
| Appointment correction | Passed |
| Fasting calculation | Passed |

### Automated Regression Testing

| Component | Test Count |
|---|---:|
| Member 1 — Retrieval | 42 |
| Member 2 — NLU and validation | 545 |
| Member 3 — Dialogue management | 20 |
| Member 4 — End-to-end integration | 13 |
| Expected total | 620 |

The final cumulative test result must be confirmed using
the latest regression execution log.

Evaluation datasets are small, synthetic and developer-created.
The reported results demonstrate functional performance on
these cases rather than generalization to real-world medical
conversations.

## 16. Individual Responsibilities

| Member | Technical Responsibility |
|---|---|
| Member 1 | Knowledge base, TF-IDF retrieval and evaluation |
| Member 2 | Hybrid NLU, LLM integration and appointment validation |
| Member 3 | FSM, SQLite persistence and preparation calculations |
| Member 4 | Grounded response generation, Streamlit and integration |

Individual contributions, student registration numbers,
commit references and video timestamps are documented in
the final technical report.

## 17. Limitations

- Only twelve synthetic laboratory tests are supported.
- One laboratory test is handled per appointment.
- The system does not book actual laboratory appointments.
- The offline NLU engine supports limited English patterns.
- Complex conversational corrections may require clarification.
- TF-IDF retrieval has limited semantic understanding.
- Gemini availability and latency depend on external services.
- Structured output validation does not guarantee semantic accuracy.
- Evidence selection may not always identify the most relevant text.
- Session-ID-based resumption is intended for local demonstration,
  not production authentication.
- Evaluation results are based on small synthetic datasets.
- The application is not intended for clinical use.

## 18. Proposed Phase II Enhancements

Potential extensions include:

- Semantic retrieval using text embeddings.
- Improved contextual intent and entity resolution.
- Support for multiple laboratory tests.
- Expanded synthetic knowledge base.
- More comprehensive conversational evaluation.
- Improved response relevance and grounding.
- Enhanced session management and security.

These are proposed extensions and are not claimed as
implemented Phase I functionality.

## 19. Security and Privacy

- API credentials are stored in a local environment file.
- Credentials and runtime databases are excluded from Git.
- Synthetic laboratory data is used for academic evaluation.
- Real patient records must not be entered into the application.
- Hybrid mode sends relevant user input to the Gemini API.
- Offline mode avoids external LLM requests.
- The application is not designed for production healthcare use.

## 20. AI Assistance Disclosure

Generative AI tools were used to assist with architecture
planning, code drafting, debugging, test design and
documentation preparation.

The technical report records the actual use of AI assistance,
human verification and individual member contributions.

## 21. Submission Information

- **Assignment phase:** Phase I
- **Group:** 5
- **Git release tag:** assignment-1
- **GitHub repository:** To be added
- **Microsoft Stream demonstration:** To be added
- **BITS Prayogshala execution evidence:** Refer to final report

## 22. References

- Python Documentation:
  https://docs.python.org/3/

- Scikit-learn Documentation:
  https://scikit-learn.org/stable/

- Google Gemini API Documentation:
  https://ai.google.dev/gemini-api/docs

- Pydantic Documentation:
  https://docs.pydantic.dev/

- Streamlit Documentation:
  https://docs.streamlit.io/

- SQLite Documentation:
  https://www.sqlite.org/docs.html

- Pytest Documentation:
  https://docs.pytest.org/

- Dateparser Documentation:
  https://dateparser.readthedocs.io/

---

Developed for the Conversational AI course at BITS Pilani
as an academic demonstration using synthetic laboratory data.
