
# Dialogue Management and Persistence

## Objective

Implement multi-turn dialogue management, appointment
confirmation, conversation persistence and deterministic
preparation calculations.

## Implementation

- Finite State Machine (FSM)
- Multi-turn slot filling
- SQLite persistent conversation memory
- Appointment confirmation and correction
- Invalid and ambiguous input handling
- Session isolation
- Deterministic fasting start calculation
- Knowledge-base-grounded preparation retrieval

## Files

- src/session_state.py
- src/database.py
- src/preparation.py
- src/dialogue_manager.py
- src/dialogue_demo.py
- tests/test_dialogue_manager.py

## Demonstration Results

The seven-turn demonstration successfully verified:

- Collection of test, date and time
- Appointment time correction
- Explicit appointment confirmation
- Preparation instruction retrieval
- Fasting start calculation
- Contextual follow-up handling
- SQLite persistence after manager recreation
- Storage of all 14 conversation messages

## Database Architecture

Three SQLite tables are used:

1. sessions
2. messages
3. dialogue_state

## Handover

Entry point:

    DialogueManager.process(session_id, user_message)

The output contains the dialogue action, response
message, current state, preparation information
and underlying NLU results.

Member 4 will use this interface for response
generation and the Streamlit application.

## Limitations

- One laboratory test per appointment.
- No actual laboratory booking functionality.
- Limited handling of complex conversational corrections.
- No production authentication or concurrency guarantees.
- All preparation protocols are synthetic.
- Topic-specific response generation belongs to Member 4.

## Evidence

- evidence/member3_dialogue_demo.txt
- evidence/member3_dialogue_tests.txt
- evidence/member3_final_regression.txt
