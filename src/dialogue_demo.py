
import json

from datetime import datetime
from tempfile import TemporaryDirectory
from pathlib import Path

from src.dialogue_manager import DialogueManager


def main():

    reference = datetime(2026, 12, 8, 15, 0)

    with TemporaryDirectory() as directory:

        db_path = Path(directory) / "demo.db"

        manager = DialogueManager(
            db_path=db_path,
            use_llm=False
        )

        session_id = "demo_session"

        messages = [
            "Hello",
            "Lipid profile",
            "Tomorrow",
            "9 AM",
            "Actually change it to 10 AM",
            "Yes",
            "Can I drink water before the test?"
        ]

        for message in messages:

            result = manager.process(
                session_id,
                message,
                reference
            )

            print("\nUSER:", message)

            print("ASSISTANT:", result["message"])

            print("ACTION:", result["action"])

            if result["preparation"]:

                print(
                    json.dumps(
                        result["preparation"],
                        indent=4
                    )
                )

        # Recreate manager to verify SQLite persistence.

        new_manager = DialogueManager(
            db_path=db_path,
            use_llm=False
        )

        saved_state = new_manager.database.load_state(
            session_id
        )

        print("\nPERSISTED STATE:")

        print(
            json.dumps(
                saved_state.to_dict(),
                indent=4
            )
        )

        history = new_manager.database.get_history(
            session_id
        )

        print("\nStored messages:", len(history))

        assert saved_state.appointment_confirmed

        assert saved_state.test_id == "LAB004"

        assert saved_state.appointment_time == "10:00"

        assert len(history) == 14

        print("\nDIALOGUE AND PERSISTENCE CHECK PASSED")


if __name__ == "__main__":

    main()
