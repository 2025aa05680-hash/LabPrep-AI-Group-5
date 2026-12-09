
# Grounded Response Generation and System Integration

## 1. Objective

Develop a user friendly conversational interface and integrate
the retrieval engine, hybrid NLU, dialogue manager and persistent
conversation memory into a complete working application.

Implement knowledge base grounded response generation to minimize
hallucination and ensure that preparation instructions are
supported by the synthetic laboratory guide.

## 2. Files and Responsibilities

| File | Purpose |
|---|---|
| src/response_generator.py | Grounded response generation |
| src/chat_service.py | Integration of system components |
| app.py | Streamlit conversational interface |
| tests/test_end_to_end.py | End-to-end functional testing |
| docs/member4_results.md | Technical documentation |

## 3. Technical Implementation

### 3.1 Grounded Response Generation

The response generator receives structured information from
the dialogue manager and preparation engine.

The generated response includes:

- Confirmed laboratory test name
- Appointment date and time
- Sample type
- Synthetic fasting requirements
- Calculated fasting start time
- Preparation instructions
- Precautions
- Source citation
- Academic use disclaimer

The final preparation response is rendered deterministically
using information retrieved from the knowledge base.

This prevents the LLM from independently inventing fasting
durations, appointment details or preparation instructions.

### 3.2 LLM-Based Evidence Selection

For topic specific follow up questions, Gemini selects relevant
instruction and precaution indices from the retrieved document.

The selected indices are validated before the corresponding
instruction text is displayed.

If Gemini is unavailable or returns invalid indices, the
system uses rule based evidence selection.

If relevant information is unavailable, the assistant explicitly
communicates that the mock laboratory guide does not contain
the requested information.

### 3.3 Chat Service

The ChatService class provides a unified interface between
the Streamlit application and backend components.

The service performs the following operations:

1. Receives the user message and session identifier.
2. Invokes the dialogue manager.
3. Processes the structured dialogue result.
4. Generates the final grounded response.
5. Updates the SQLite conversation history.
6. Returns the response, dialogue state and execution metadata.

Main entry point:

    ChatService.chat(session_id, message)

### 3.4 Streamlit User Interface

The application provides:

- Interactive multi-turn chat interface
- Hybrid and offline execution modes
- Appointment information panel
- Appointment confirmation status
- Current dialogue state
- NLU execution source
- Response generation source
- Offline fallback notification
- Understanding latency
- Structured dialogue state visualization
- New conversation functionality
- Existing session resumption
- Persistent conversation history

Streamlit was selected because it enables rapid development
of an interactive Python based application without requiring
a separate frontend framework.

## 4. End-to-End Testing

The end-to-end test suite contains 13 functional tests.

| ID | Test Scenario | Expected Result |
|---|---|---|
| E2E01 | Multi-turn appointment | Collect and confirm all appointment details |
| E2E02 | Fasting calculation | Calculate fasting start correctly |
| E2E03 | Appointment correction | Update time and reconfirm appointment |
| E2E04 | Contextual follow-up | Retrieve relevant preparation information |
| E2E05 | Session resumption | Restore saved conversation state |
| E2E06 | Invalid appointment time | Reject invalid time |
| E2E07 | Ambiguous test | Request clarification |
| E2E08 | Prompt injection | Reject tested out-of-scope instruction |
| E2E09 | Misspelled test | Suggest test and request confirmation |
| E2E10 | Source citation | Display correct knowledge base citation |
| E2E11 | Academic disclaimer | Display synthetic data disclaimer |
| E2E12 | Response persistence | Store final rendered response |
| E2E13 | Missing evidence | Communicate unavailable information |

The automated end to end tests use offline execution to
ensure deterministic and reproducible testing without
external API dependencies.

## 5. Evaluation Results

### 5.1 Automated Testing

| Metric | Result |
|---|---|
| End-to-end test cases | 13 |
| End-to-end tests passed | Update after final execution |
| End-to-end tests failed | Update after final execution |
| Expected cumulative regression tests | 620 |
| Final cumulative tests passed | Update after final execution |

### 5.2 Manual User Interface Verification

| Functionality | Observed Status |
|---|---|
| Streamlit application startup | Passed |
| Laboratory test identification | Passed |
| Appointment date collection | Passed |
| Appointment time collection | Passed |
| Appointment summary display | Passed |
| Preparation instruction display | Passed |
| Sample type display | Passed |
| Fasting requirement display | Passed |
| Precaution display | Passed |
| Source citation display | Passed |
| Academic disclaimer display | Passed |
| Live Gemini evidence selection | Final verification pending |
| Session resumption through UI | Final verification pending |
| Prayogshala execution | Pending |

### 5.3 Observed Application Output

A successful manual application demonstration produced
the following appointment information:

- Laboratory test: Complete Blood Count
- Appointment date: 25 December 2026
- Appointment time: 02:00 PM IST
- Sample type: Blood
- Fasting: Not required by the mock protocol
- Source: Mock Laboratory Preparation Guide v1.0,
  Section LAB001

The application displayed the corresponding preparation
instructions, precautions and academic-use disclaimer.

## 6. Defect Identification During Integration

### DEF-NLU-06 — Abbreviated Month Names

During manual Streamlit testing, date expressions such as
"22nd dec" and "22nd dec 2026" were not accepted.

Root cause:

- The date validator did not normalize abbreviated month names.
- The offline entity extractor did not recognize abbreviated
  month expressions.

The defect was resolved in the Member 2 component by adding
month abbreviation normalization, ordinal suffix handling
and additional date extraction patterns.

Component level verification confirmed:

- Correct intent: provide_date
- Correct date extraction: 22nd dec 2026
- Correct normalized date: 2026-12-22
- Correct detection of missing appointment time

Final regression verification should be recorded after
executing the complete test suite.

## 7. Technical Design Justification

### Deterministic Response Rendering

Free form LLM generation may introduce unsupported medical
information. Therefore, preparation instructions and citations
are rendered directly from retrieved knowledge base content.

### Structured Evidence Selection

The LLM selects existing evidence rather than generating
new preparation instructions. Index validation prevents
references to nonexistent document entries.

### Offline Fallback

Rule based evidence selection maintains functionality when
external LLM services are unavailable.

### Modular Integration

The ChatService separates the user interface from backend
implementation details, improving maintainability and testing.

## 8. Limitations

- The application supports only synthetic laboratory protocols.
- One laboratory test is handled per appointment.
- The application does not book real laboratory appointments.
- Evidence selection may not always identify the most relevant
  instruction.
- Rule-based evidence selection has limited semantic understanding.
- Automated end-to-end tests do not establish live LLM reliability.
- External API latency and availability may vary.
- Session ID based resumption is not production authentication.
- Concurrent updates to the same session are not guaranteed
  to be safe.
- The application is not intended for clinical use.

## 9. Reproduction Instructions

Install dependencies:

    python -m pip install -r requirements.txt

Run end-to-end tests:

    python -m pytest tests/test_end_to_end.py -v

Run complete regression tests:

    python -m pytest tests/ -q

Launch the application:

    python -m streamlit run app.py

Access the application at:

    http://localhost:8501

Select Offline mode for execution without Gemini API access.

Select Hybrid mode to enable Gemini integration and automatic
offline fallback.

## 10. Execution Evidence

- evidence/member4_end_to_end_tests.txt
- evidence/final_regression_tests.txt
- Streamlit application screenshots
- Working conversation transcripts
- BITS Prayogshala execution screenshots

The final technical report includes representative execution
screenshots and evaluation results.

## 11. Conclusion

The response generation and integration component combines
the knowledge base, hybrid NLU, dialogue management and
SQLite persistence into a functional conversational application.

The application demonstrates multi-turn interaction,
appointment confirmation, grounded preparation responses,
source citations and persistent conversation memory.

The combination of structured LLM evidence selection and
deterministic response rendering reduces the risk of
unsupported preparation instructions while maintaining
offline functionality.
