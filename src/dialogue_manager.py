
from src.database import ConversationDatabase

from src.session_state import DialogueState

from src.understanding_pipeline import UnderstandingPipeline

from src.appointment_validator import AppointmentValidator

from src.preparation import PreparationEngine


class DialogueManager:

    def __init__(
        self,
        db_path=None,
        use_llm=True,
        pipeline=None
    ):

        self.database = ConversationDatabase(db_path)

        self.pipeline = (
            pipeline if pipeline is not None
            else UnderstandingPipeline(use_llm=use_llm)
        )

        self.validator = AppointmentValidator()

        self.preparation = PreparationEngine(
            retriever=self.pipeline.retriever
        )


    def respond(
        self,
        state,
        message,
        action,
        preparation=None,
        understanding=None
    ):

        self.database.save_state(state)

        self.database.add_message(
            state.session_id,
            "assistant",
            message
        )

        return {
            "message": message,
            "action": action,
            "state": state.to_dict(),
            "preparation": preparation,
            "understanding": understanding
        }


    def next_step(
        self,
        state,
        understanding=None,
        reference_datetime=None
    ):

        if not state.test_id:

            state.state = DialogueState.COLLECT_TEST.value

            return self.respond(
                state,
                "Which laboratory test are you preparing for?",
                "ask_test",
                understanding=understanding
            )

        if not state.test_confirmed:

            state.state = DialogueState.CONFIRM_TEST.value

            return self.respond(
                state,
                f"Did you mean {state.test_name}?",
                "confirm_test",
                understanding=understanding
            )

        if not state.appointment_date:

            state.state = DialogueState.COLLECT_DATE.value

            return self.respond(
                state,
                "What is your appointment date?",
                "ask_date",
                understanding=understanding
            )

        if not state.appointment_time:

            state.state = DialogueState.COLLECT_TIME.value

            return self.respond(
                state,
                "What is your appointment time?",
                "ask_time",
                understanding=understanding
            )

        # Revalidate merged conversation slots.
        validation = self.validator.validate(
            state.appointment_date,
            state.appointment_time,
            reference_datetime
        )

        if validation["status"] != "valid":

            state.appointment_confirmed = False

            if "date" in validation["invalid_fields"]:

                state.appointment_date = None
                state.state = DialogueState.COLLECT_DATE.value

            else:

                state.appointment_time = None
                state.state = DialogueState.COLLECT_TIME.value

            return self.respond(
                state,
                "The appointment is no longer valid. "
                "Please provide a corrected date or time.",
                "clarify_appointment",
                understanding=understanding
            )

        if not state.appointment_confirmed:

            state.state = (
                DialogueState.CONFIRM_APPOINTMENT.value
            )

            message = (
                f"Please confirm your appointment: "
                f"{state.test_name} on "
                f"{state.appointment_date} at "
                f"{state.appointment_time} IST. "
                f"Is this correct?"
            )

            return self.respond(
                state,
                message,
                "confirm_appointment",
                understanding=understanding
            )

        state.state = DialogueState.COMPLETED.value

        preparation = self.preparation.generate(
            state.test_id,
            state.appointment_date,
            state.appointment_time
        )

        return self.respond(
            state,
            "Appointment confirmed. "
            "Your mock laboratory preparation "
            "instructions are ready.",
            "provide_preparation",
            preparation=preparation,
            understanding=understanding
        )


    def process(
        self,
        session_id,
        user_message,
        reference_datetime=None
    ):

        state = self.database.load_state(session_id)

        if not isinstance(user_message, str):

            return self.respond(
                state,
                "Please enter a valid text message.",
                "clarify"
            )

        self.database.add_message(
            session_id,
            "user",
            user_message
        )

        result = self.pipeline.understand(
            user_message,
            reference_datetime
        )

        if result["status"] != "success":

            return self.respond(
                state,
                "I could not understand that information. "
                "Please clarify your request.",
                "clarify",
                understanding=result
            )

        extraction = result["nlu"]["data"]

        intent = extraction["intent"]

        # ----------------------------------
        # Restart and out-of-scope handling
        # ----------------------------------

        if intent == "restart":

            state.reset()

            return self.next_step(
                state, result, reference_datetime
            )

        if intent == "out_of_scope":

            return self.respond(
                state,
                "I can only help with mock laboratory "
                "test preparation and appointment details.",
                "out_of_scope",
                understanding=result
            )

        if intent == "unknown":

            return self.respond(
                state,
                "Please clarify your laboratory test "
                "or appointment information.",
                "clarify",
                understanding=result
            )

        if intent == "greeting":

            return self.next_step(
                state, result, reference_datetime
            )

        # ----------------------------------
        # Confirmation and rejection
        # ----------------------------------

        if intent == "confirm":

            if state.state == DialogueState.CONFIRM_TEST.value:

                state.test_confirmed = True

            elif state.state == (
                DialogueState.CONFIRM_APPOINTMENT.value
            ):

                state.appointment_confirmed = True

            return self.next_step(
                state, result, reference_datetime
            )

        if intent == "deny":

            if state.state == DialogueState.CONFIRM_TEST.value:

                state.test_id = None
                state.test_name = None
                state.test_confirmed = False
                state.appointment_confirmed = False

                return self.next_step(
                    state, result, reference_datetime
                )

            state.appointment_confirmed = False

            return self.respond(
                state,
                "Which detail would you like to correct: "
                "the test, date or time?",
                "ask_correction",
                understanding=result
            )

        # ----------------------------------
        # Resolve and update test information
        # ----------------------------------

        resolution = result.get("test_resolution") or {}

        resolution_status = resolution.get("status")

        test_problem = None

        if resolution_status == "resolved":

            selected = resolution["selected_test"]

            if state.test_id != selected["test_id"]:

                state.appointment_confirmed = False

            state.test_id = selected["test_id"]
            state.test_name = selected["test_name"]

            state.test_confirmed = not resolution[
                "requires_confirmation"
            ]

            if not state.test_confirmed:

                state.appointment_confirmed = False

        elif resolution_status == "ambiguous":

            state.test_id = None
            state.test_name = None
            state.test_confirmed = False
            state.appointment_confirmed = False

            names = [
                item["test_name"]
                for item in resolution["candidates"]
            ]

            test_problem = (
                "Please choose one laboratory test: "
                + ", ".join(names)
                if names else
                "Please specify one laboratory test."
            )

        elif resolution_status in {
            "not_found", "invalid_input"
        }:

            state.test_id = None
            state.test_name = None
            state.test_confirmed = False
            state.appointment_confirmed = False

            test_problem = (
                "That test is not supported by "
                "the mock laboratory guide. "
                "Please provide another test name."
            )

        # ----------------------------------
        # Update appointment slots
        # ----------------------------------

        appointment = (
            result.get("appointment_validation") or {}
        )

        if extraction["date_expression"] is not None:

            state.appointment_date = (
                appointment.get("normalized_date")
            )

            state.appointment_confirmed = False

        if extraction["time_expression"] is not None:

            state.appointment_time = (
                appointment.get("normalized_time")
            )

            state.appointment_confirmed = False

        if test_problem:

            state.state = DialogueState.COLLECT_TEST.value

            return self.respond(
                state,
                test_problem,
                "clarify_test",
                understanding=result
            )

        # ----------------------------------
        # Invalid or ambiguous appointments
        # ----------------------------------

        invalid = appointment.get("invalid_fields", [])

        ambiguous = appointment.get("ambiguous_fields", [])

        problem_fields = invalid + ambiguous

        if "date" in problem_fields:

            state.appointment_date = None
            state.state = DialogueState.COLLECT_DATE.value

            return self.respond(
                state,
                "Please provide a valid, exact appointment date.",
                "clarify_date",
                understanding=result
            )

        if "time" in problem_fields:

            state.appointment_time = None
            state.state = DialogueState.COLLECT_TIME.value

            return self.respond(
                state,
                "Please provide a valid appointment time "
                "with AM/PM or in 24-hour format.",
                "clarify_time",
                understanding=result
            )

        # ----------------------------------
        # Preparation follow-up questions
        # ----------------------------------

        if (
            intent == "follow_up"
            and state.appointment_confirmed
            and state.test_confirmed
            and state.test_id
            and state.appointment_date
            and state.appointment_time
        ):

            preparation = self.preparation.generate(
                state.test_id,
                state.appointment_date,
                state.appointment_time
            )

            preparation["requested_topic"] = (
                extraction["preparation_topic"]
            )

            return self.respond(
                state,
                "Here is the relevant preparation information "
                "from the mock laboratory guide.",
                "answer_follow_up",
                preparation=preparation,
                understanding=result
            )

        # Continue slot filling or confirmation.

        return self.next_step(
            state, result, reference_datetime
        )
