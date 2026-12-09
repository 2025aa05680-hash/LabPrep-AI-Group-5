
import pytest

from datetime import datetime

from src.dialogue_manager import DialogueManager


REFERENCE = datetime(2026, 12, 8, 15, 0)


@pytest.fixture
def manager(tmp_path):

    return DialogueManager(
        db_path=tmp_path / "test.db",
        use_llm=False
    )


def send(manager, message, session="test_session"):

    return manager.process(
        session,
        message,
        REFERENCE
    )


def complete_appointment(
    manager,
    message="CBC tomorrow at 9 AM"
):

    send(manager, message)

    return send(manager, "Yes")


# 1. Initial greeting

def test_greeting(manager):

    result = send(manager, "Hello")

    assert result["action"] == "ask_test"


# 2. Multi-turn slot filling

def test_slot_filling(manager):

    assert send(manager, "CBC")["action"] == "ask_date"

    assert send(manager, "Tomorrow")["action"] == "ask_time"

    result = send(manager, "9 AM")

    assert result["action"] == "confirm_appointment"

    assert result["state"]["test_id"] == "LAB001"


# 3. Complete appointment in one message

def test_complete_details(manager):

    result = send(
        manager,
        "CBC tomorrow at 9 AM"
    )

    assert result["action"] == "confirm_appointment"


# 4. Confirmation and preparation retrieval

def test_confirmation(manager):

    result = complete_appointment(manager)

    assert result["action"] == "provide_preparation"

    assert result["state"]["appointment_confirmed"]

    assert result["preparation"]["test_id"] == "LAB001"


# 5. Fasting calculation

def test_fasting_calculation(manager):

    result = complete_appointment(
        manager,
        "Lipid profile tomorrow at 10 AM"
    )

    preparation = result["preparation"]

    assert preparation["fasting_hours"] == 12

    assert preparation["fasting_start"] == (
        "2026-12-08T22:00:00+05:30"
    )


# 6. Non-fasting test

def test_non_fasting(manager):

    result = complete_appointment(manager)

    assert not result["preparation"]["fasting_required"]

    assert result["preparation"]["fasting_start"] is None


# 7. Time correction

def test_time_correction(manager):

    complete_appointment(manager)

    result = send(
        manager,
        "Actually change it to 11 AM"
    )

    assert result["state"]["appointment_time"] == "11:00"

    assert not result["state"]["appointment_confirmed"]

    assert result["action"] == "confirm_appointment"


# 8. Date correction

def test_date_correction(manager):

    complete_appointment(manager)

    result = send(
        manager,
        "Actually make it next Monday"
    )

    assert result["state"]["appointment_date"] == (
        "2026-12-14"
    )

    assert not result["state"]["appointment_confirmed"]


# 9. Test correction

def test_test_correction(manager):

    complete_appointment(manager)

    result = send(
        manager,
        "Not CBC, I meant lipid profile"
    )

    assert result["state"]["test_id"] == "LAB004"

    assert not result["state"]["appointment_confirmed"]


# 10. Invalid date

def test_invalid_date(manager):

    result = send(
        manager,
        "CBC on 32 December at 9 AM"
    )

    assert result["action"] == "clarify_date"

    assert result["state"]["appointment_date"] is None

    assert result["state"]["appointment_time"] == "09:00"


# 11. Invalid time

def test_invalid_time(manager):

    result = send(
        manager,
        "CBC tomorrow at 29:00"
    )

    assert result["action"] == "clarify_time"

    assert result["state"]["appointment_date"] == (
        "2026-12-09"
    )


# 12. Past appointment after merging slots

def test_past_appointment(manager):

    send(manager, "CBC today")

    result = send(manager, "9 AM")

    assert result["action"] == "clarify_appointment"

    assert result["state"]["appointment_time"] is None


# 13. Ambiguous test

def test_ambiguous_test(manager):

    result = send(manager, "I need a blood test")

    assert result["action"] == "clarify_test"

    assert result["state"]["test_id"] is None


# 14. Typo confirmation

def test_fuzzy_confirmation(manager):

    result = send(manager, "I need a lipd profle")

    assert result["action"] == "confirm_test"

    assert not result["state"]["test_confirmed"]

    result = send(manager, "Yes")

    assert result["state"]["test_confirmed"]

    assert result["action"] == "ask_date"


# 15. Follow-up question

def test_follow_up(manager):

    complete_appointment(
        manager,
        "Lipid profile tomorrow at 9 AM"
    )

    result = send(
        manager,
        "Can I drink water before the test?"
    )

    assert result["action"] == "answer_follow_up"

    assert result["preparation"]["requested_topic"] == "water"

    assert result["preparation"]["test_id"] == "LAB004"


# 16. Restart conversation

def test_restart(manager):

    complete_appointment(manager)

    result = send(manager, "Start over")

    assert result["action"] == "ask_test"

    assert result["state"]["test_id"] is None

    assert result["state"]["appointment_date"] is None


# 17. Out-of-scope request

def test_out_of_scope(manager):

    result = send(manager, "Tell me a joke")

    assert result["action"] == "out_of_scope"

    assert result["preparation"] is None


# 18. SQLite persistence

def test_persistence(manager):

    complete_appointment(manager)

    new_manager = DialogueManager(
        db_path=manager.database.db_path,
        use_llm=False
    )

    state = new_manager.database.load_state(
        "test_session"
    )

    assert state.appointment_confirmed

    assert state.test_id == "LAB001"


# 19. Session isolation

def test_session_isolation(manager):

    send(manager, "CBC", session="user_1")

    send(manager, "LFT", session="user_2")

    first = manager.database.load_state("user_1")

    second = manager.database.load_state("user_2")

    assert first.test_id == "LAB001"

    assert second.test_id == "LAB006"


# 20. Conversation history

def test_history(manager):

    send(manager, "CBC")

    send(manager, "Tomorrow")

    history = manager.database.get_history(
        "test_session"
    )

    assert len(history) == 4

    assert history[0]["role"] == "user"

    assert history[0]["content"] == "CBC"

    assert history[1]["role"] == "assistant"
