
from src.dialogue_manager import DialogueManager

from src.response_generator import ResponseGenerator


class ChatService:

    def __init__(self, db_path=None, use_llm=True):

        self.manager = DialogueManager(
            db_path=db_path,
            use_llm=use_llm
        )

        self.generator = ResponseGenerator(
            use_llm=use_llm
        )


    def chat(
        self,
        session_id,
        message,
        reference_datetime=None
    ):

        dialogue_result = self.manager.process(
            session_id,
            message,
            reference_datetime
        )

        response = self.generator.generate(
            dialogue_result
        )

        # Replace the internal dialogue response with
        # the final rendered response in the database.

        with self.manager.database.connect() as conn:

            conn.execute(
                """
                UPDATE messages
                SET content = ?
                WHERE message_id = (
                    SELECT MAX(message_id)
                    FROM messages
                    WHERE session_id = ?
                    AND role = 'assistant'
                )
                """,
                (
                    response["text"],
                    session_id
                )
            )

        understanding = (
            dialogue_result.get("understanding") or {}
        )

        nlu = understanding.get("nlu") or {}

        return {
            "response": response["text"],
            "response_source": response["source"],
            "citation": response["citation"],
            "action": dialogue_result["action"],
            "state": dialogue_result["state"],
            "preparation": dialogue_result["preparation"],
            "nlu_source": nlu.get("source"),
            "fallback_used": nlu.get(
                "fallback_used", False
            ),
            "latency_ms": understanding.get("latency_ms")
        }


    def get_history(self, session_id):

        return self.manager.database.get_history(
            session_id
        )


    def get_state(self, session_id):

        return self.manager.database.load_state(
            session_id
        ).to_dict()
