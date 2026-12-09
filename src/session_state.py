
from dataclasses import dataclass, asdict
from typing import Optional
from enum import Enum


class DialogueState(str, Enum):

    COLLECT_TEST = "collect_test"
    CONFIRM_TEST = "confirm_test"
    COLLECT_DATE = "collect_date"
    COLLECT_TIME = "collect_time"
    CONFIRM_APPOINTMENT = "confirm_appointment"
    COMPLETED = "completed"


@dataclass
class SessionState:

    session_id: str

    state: str = DialogueState.COLLECT_TEST.value

    test_id: Optional[str] = None
    test_name: Optional[str] = None

    appointment_date: Optional[str] = None
    appointment_time: Optional[str] = None

    test_confirmed: bool = False
    appointment_confirmed: bool = False

    def to_dict(self):

        return asdict(self)

    @classmethod
    def from_dict(cls, data):

        return cls(**data)

    def reset(self):

        self.state = DialogueState.COLLECT_TEST.value

        self.test_id = None
        self.test_name = None

        self.appointment_date = None
        self.appointment_time = None

        self.test_confirmed = False
        self.appointment_confirmed = False
